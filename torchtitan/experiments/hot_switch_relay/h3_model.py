# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone MiniMax H3 (H3-Omni-Transformer) model for Hot-Switch + Layer Relay.

Implements the released MiniMax-H3 (33B trunk) architecture in pure PyTorch with
zero internal repository dependencies, ready for portable cross-platform training,
FSDP2 sharding, Activation Checkpointing, Hot-Switch dynamic Ulysses SP, and
Cross-Group Layer Relay (``static`` / ``split`` / ``relay`` / ``relaym`` /
``notransfer``):

* 50 single-stream transformer blocks (configurable depth/width via ``H3ArchConfig``)
* Residual width ``hidden_size = 5376``; attention ``56 heads x 128 = 7168 != 5376``
  (``q/k/v: 5376 -> 7168``, ``out: 7168 -> 5376``), per-head Q/K RMSNorm, RoPE
* Shared attention & SwiGLU FFN (``5376 -> 2 x 14336 -> 5376``, no bias) across
  video / text / audio tokens
* Per-block AdaLN ``Linear(2688 -> 3 modalities x 6 x 5376)`` (~40% of trunk weights)
  producing ``(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)``
  per ``(timestep, modality)``, initialized with ``shift=0, scale=0, gate=1`` so
  from-scratch training produces non-zero gradients from step 0
* Single-stream residual layout (``attnres_block_size = 0``)
"""

from __future__ import annotations

import math
import types
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as pt_checkpoint

from . import engine as _engine
from .comm import (
    COMM,
    RUNTIME,
    TRACE,
    V6,
    _arm_hang_dump,
    _batch,
    _flush_early,
    _mark_unit_io,
    _trace,
    _v6_flush,
    drain_backward_sends,
    flat_nbytes,
    make_relay_groups,
    pack_flat,
    setup_diagnostics,
    unpack_flat,
)
from .config import RelayConfig
from .decoder_adapter import (
    _actual_seq_route,
    _reassemble_seq_outputs,
    _slice_packed_tensor,
    apply_fsdp_to_relay_model,
    regroup_layers_for_relay,
)
from .engine import (
    StepState,
    iter_inner_blocks,
    iter_relay_units,
    no_block_caches,
)
from .planner import (
    S0,
    build_rank_schedule,
    choose_plan,
    make_plan,
    owner_table,
    plan_stats,
    sel_config,
)
from .sp_groups import active_sp_context
from .ulysses_sp import (
    HotSwitchUlyssesVarlenAttention,
    _build_ulysses_sample_permutations,
)

# H3 modality token tags: 0 = video, 1 = text, 2 = audio
MOD_VID, MOD_TXT, MOD_AUD = 0, 1, 2
SHIFT_MSA, SCALE_MSA, GATE_MSA, SHIFT_MLP, SCALE_MLP, GATE_MLP = range(6)


# =============================================================================
# MiniMax H3 Architecture Configuration & FLOPs / Cost Model
# =============================================================================
@dataclass
class H3ArchConfig:
    """Trunk + I/O hyper-parameters of MiniMax H3 (default: released 33B trunk)."""

    num_layers: int = 50
    hidden_size: int = 5376
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_hidden_size: int = 14336
    time_embed_dim: int = 2688
    modality_num: int = 3
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    # Patch / latent I/O dimension for standalone Flow-Matching / diffusion training
    in_channels: int = 64
    out_channels: int = 64
    is_causal: bool = False

    def __post_init__(self) -> None:
        assert self.num_layers >= 1
        assert self.hidden_size >= 16
        assert self.num_attention_heads >= 1
        assert self.attention_head_dim >= 2 and self.attention_head_dim % 2 == 0
        assert self.modality_num >= 1

    @property
    def attn_inner(self) -> int:
        return self.num_attention_heads * self.attention_head_dim

    @property
    def adaln_out_features(self) -> int:
        return self.modality_num * 6 * self.hidden_size

    def block_params(self) -> int:
        h, a, f, t = (
            self.hidden_size,
            self.attn_inner,
            self.ffn_hidden_size,
            self.time_embed_dim,
        )
        return (
            3 * h * a
            + a * h  # q, k, v, out
            + 2 * self.attention_head_dim  # per-head q / k RMSNorm
            + 3 * h * f  # SwiGLU gate, up, down
            + 2 * h  # norm1, norm2
            + t * self.adaln_out_features
            + self.adaln_out_features  # AdaLN weight + bias
        )

    def trunk_params(self) -> int:
        return self.num_layers * self.block_params()


def h3_step_flops_breakdown(
    arch: H3ArchConfig, n_layers: int, s_total: int, s2: int
) -> tuple[float, float]:
    """Return ``(gemm_fwd_flops, attn_fwd_flops)`` for the H3 trunk."""
    h, a, f = arch.hidden_size, arch.attn_inner, arch.ffn_hidden_size
    proj = 2 * (3 * h * a + a * h) * s_total  # q, k, v, out
    ffn = 2 * 3 * h * f * s_total  # SwiGLU gate, up, down
    score = 4 * a * s2  # QK^T and weighted sum over V
    return float(n_layers * (proj + ffn)), float(n_layers * score)


def h3_step_flops(arch: H3ArchConfig, n_layers: int, s_total: int, s2: int) -> float:
    """Exact forward FLOPs of the H3 trunk for packed tokens ``s_total`` and ``sum(L_i^2) = s2``."""
    gemm, attn = h3_step_flops_breakdown(arch, n_layers, s_total, s2)
    return gemm + attn


def h3_cost_ql(arch: H3ArchConfig) -> tuple[float, float]:
    """Normalized ``(q, l)`` FLOPs coefficients ``q * L^2 + l * L`` for Hot-Switch & Relay."""
    h, a, f = arch.hidden_size, arch.attn_inner, arch.ffn_hidden_size
    l_flops = float(2 * (4 * h * a + 3 * h * f))
    q_flops = float(4 * a)
    return q_flops / max(l_flops, 1.0), 1.0


# =============================================================================
# Core MiniMax H3 Layers
# =============================================================================
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over last dim; uses fused ``F.rms_norm`` when available."""
    if hasattr(F, "rms_norm"):
        return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps)
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return (xf * weight.float()).to(x.dtype)


class H3RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms_norm(x, self.weight, self.eps)

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)


def _precompute_rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute ``(cos, sin)`` of shape ``[T, 1, head_dim // 2]`` once per step."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=positions.device, dtype=torch.float32) / half)
    )
    freqs = torch.outer(positions.float(), inv_freq)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def _apply_rope_thd(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    theta: float = 10000.0,
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    D = q.shape[-1]
    half = D // 2
    if rope_cos_sin is not None:
        cos, sin = rope_cos_sin
    else:
        cos, sin = _precompute_rope_cos_sin(positions, D, theta)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)

    return _rot(q), _rot(k)


def _selective_attn_ac_context_fn():
    """Standard PyTorch selective AC context: save Attention/SDPA outputs, recompute rest."""
    from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts

    def _policy(ctx, op, *args, **kwargs):
        del ctx, args, kwargs
        name = str(op)
        if (
            "scaled_dot_product" in name
            or "flash_attn" in name
            or "varlen_attn" in name
            or "cudnn_attention" in name
            or "efficient_attention" in name
        ):
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    return create_selective_checkpoint_contexts(_policy)


def _fill_bias_gate_one(bias: torch.Tensor, hidden: int) -> None:
    """Initialize AdaLN bias to shift=0, scale=0, gate=1 (DTensor / FSDP2 safe)."""
    data = bias.data
    start = 0
    local = data
    if hasattr(data, "to_local"):
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

        _, offset = compute_local_shape_and_global_offset(
            data.shape, data.device_mesh, data.placements
        )
        start = int(offset[0])
        local = data.to_local()
    idx = torch.arange(start, start + local.shape[0], device=local.device)
    slot = (idx // hidden) % 6
    local.copy_(((slot == GATE_MSA) | (slot == GATE_MLP)).to(local.dtype))


class H3TimestepEmbedder(nn.Module):
    """Sinusoidal timestep embedding -> 2-layer SiLU MLP of width ``time_embed_dim``."""

    def __init__(self, time_embed_dim: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = min(freq_dim, time_embed_dim)
        if self.freq_dim % 2 != 0:
            self.freq_dim -= 1
        self.mlp = nn.Sequential(
            nn.Linear(self.freq_dim, time_embed_dim, bias=True),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim, bias=True),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=timesteps.device, dtype=torch.float32)
            / max(1, half)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class H3AdaLNProj(nn.Module):
    """Per-block AdaLN: ``Linear(time_embed_dim -> modality_num * 6 * hidden_size)``."""

    def __init__(self, arch: H3ArchConfig) -> None:
        super().__init__()
        self.hidden = arch.hidden_size
        self.t_dim = arch.time_embed_dim
        self.modality_num = arch.modality_num
        self.linear = nn.Linear(arch.time_embed_dim, arch.adaln_out_features, bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.01)
        with torch.no_grad():
            try:
                _fill_bias_gate_one(self.linear.bias, self.hidden)
            except Exception:
                nn.init.ones_(self.linear.bias)

    def forward_per_token(
        self,
        t_emb: torch.Tensor,
        modality_ids: torch.Tensor,
        sample_idx_per_token: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-token ``(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)``.

        Args:
            t_emb: ``[S_seg, t_dim]`` per-sample timestep embeddings in this segment.
            modality_ids: ``[T]`` integer tags in ``[0, modality_num)``.
            sample_idx_per_token: ``[T]`` sample index ``[0, S_seg)`` for each token.
        """
        S = t_emb.shape[0]
        h = self.hidden
        M = self.modality_num
        # Project all S unique sample timesteps in one GEMM: [S, M, 6, H]
        # Text tokens (modality == MOD_TXT) carry no timestep in H3 -> use bias row
        x_t = F.silu(t_emb.float()).to(self.linear.weight.dtype)
        proj = self.linear(x_t).view(S, M, 6, h)
        if M > MOD_TXT:
            # Replace text modality rows with pure bias (+ 0*weight to keep grad intact)
            bias_txt = (
                self.linear.bias[MOD_TXT * 6 * h : (MOD_TXT + 1) * 6 * h]
                + self.linear.weight[0, 0] * 0
            ).view(1, 6, h)
            proj = torch.cat(
                [
                    proj[:, :MOD_TXT],
                    bias_txt.expand(S, -1, -1).unsqueeze(1),
                    proj[:, MOD_TXT + 1 :],
                ],
                dim=1,
            )
        # Flatten (sample, modality) -> [S * M, 6, H] and gather per token
        flat_idx = sample_idx_per_token * M + modality_ids
        flat_tab = proj.reshape(S * M, 6, h)
        # Index each of the 6 slots independently (width H, matching H3's _Rows optimization)
        return tuple(flat_tab[:, i, :].index_select(0, flat_idx) for i in range(6))


class H3SwiGLU(nn.Module):
    """Bias-free SwiGLU FFN: ``hidden -> 2 * ffn_hidden -> hidden``."""

    def __init__(self, hidden: int, ffn_hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(hidden, ffn_hidden, bias=False)
        self.w_up = nn.Linear(hidden, ffn_hidden, bias=False)
        self.w_down = nn.Linear(ffn_hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class H3JointAttention(nn.Module):
    """MiniMax H3 single-stream joint attention with ``attn_inner != hidden_size`` & Q/K RMSNorm."""

    def __init__(self, arch: H3ArchConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.hidden = arch.hidden_size
        self.num_heads = arch.num_attention_heads
        self.head_dim = arch.attention_head_dim
        self.attn_inner = arch.attn_inner
        self.rope_theta = arch.rope_theta

        self.q = nn.Linear(self.hidden, self.attn_inner, bias=False)
        self.k = nn.Linear(self.hidden, self.attn_inner, bias=False)
        self.v = nn.Linear(self.hidden, self.attn_inner, bias=False)
        self.out = nn.Linear(self.attn_inner, self.hidden, bias=False)
        self.q_norm = H3RMSNorm(self.head_dim, arch.qk_norm_eps)
        self.k_norm = H3RMSNorm(self.head_dim, arch.qk_norm_eps)
        self.inner_attention = HotSwitchUlyssesVarlenAttention(
            is_causal=arch.is_causal,
            scale=self.head_dim**-0.5,
        )

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int],
        sp_size: int = 1,
        perm: torch.Tensor | None = None,
        inv_perm: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        T = x.shape[0]
        q = self.q_norm(self.q(x).view(T, self.num_heads, self.head_dim))
        k = self.k_norm(self.k(x).view(T, self.num_heads, self.head_dim))
        v = self.v(x).view(T, self.num_heads, self.head_dim)
        q, k = _apply_rope_thd(q, k, positions, self.rope_theta, rope_cos_sin=rope_cos_sin)
        a = self.inner_attention(
            q,
            k,
            v,
            sample_lengths=sample_lengths,
            padded_lengths=padded_lengths,
            sp_size=sp_size,
            perm=perm,
            inv_perm=inv_perm,
        )
        return self.out(a.reshape(T, self.attn_inner))


class H3Block(nn.Module):
    """Single-stream MiniMax H3 block with AdaLN modulation, Q/K norm, and SwiGLU."""

    def __init__(self, arch: H3ArchConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.norm1 = H3RMSNorm(arch.hidden_size, arch.norm_eps)
        self.norm2 = H3RMSNorm(arch.hidden_size, arch.norm_eps)
        self.joint_attn = H3JointAttention(arch, layer_id)
        self.mlp = H3SwiGLU(arch.hidden_size, arch.ffn_hidden_size)
        self.adaln_proj = H3AdaLNProj(arch)
        self.use_ac = False
        self.ac_mode: str = "none"  # "none" | "full" | "selective"

    def _forward_impl(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        positions: torch.Tensor,
        modality_ids: torch.Tensor,
        sample_idx_per_token: torch.Tensor,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int],
        sp_size: int,
        perm: torch.Tensor | None,
        inv_perm: torch.Tensor | None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaln_proj.forward_per_token(t_emb, modality_ids, sample_idx_per_token)
        )
        h1 = torch.addcmul(shift_msa, self.norm1(x), 1.0 + scale_msa)
        attn_out = self.joint_attn(
            h1,
            positions,
            sample_lengths,
            padded_lengths,
            sp_size=sp_size,
            perm=perm,
            inv_perm=inv_perm,
            rope_cos_sin=rope_cos_sin,
        )
        x = torch.addcmul(x, gate_msa, attn_out)
        h2 = torch.addcmul(shift_mlp, self.norm2(x), 1.0 + scale_mlp)
        x = torch.addcmul(x, gate_mlp, self.mlp(h2))
        return x

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        positions: torch.Tensor,
        modality_ids: torch.Tensor,
        sample_idx_per_token: torch.Tensor,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int],
        sp_size: int = 1,
        perm: torch.Tensor | None = None,
        inv_perm: torch.Tensor | None = None,
        rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        eff_ac = self.ac_mode if self.ac_mode != "none" else ("full" if self.use_ac else "none")
        if eff_ac != "none" and torch.is_grad_enabled():
            def _recompute(x_in, t_in):
                with active_sp_context(sp_size):
                    return self._forward_impl(
                        x_in,
                        t_in,
                        positions,
                        modality_ids,
                        sample_idx_per_token,
                        sample_lengths,
                        padded_lengths,
                        sp_size,
                        perm,
                        inv_perm,
                        rope_cos_sin=rope_cos_sin,
                    )

            if eff_ac == "selective":
                return pt_checkpoint(
                    _recompute,
                    x,
                    t_emb,
                    use_reentrant=False,
                    context_fn=_selective_attn_ac_context_fn,
                )
            return pt_checkpoint(_recompute, x, t_emb, use_reentrant=False)
        return self._forward_impl(
            x,
            t_emb,
            positions,
            modality_ids,
            sample_idx_per_token,
            sample_lengths,
            padded_lengths,
            sp_size,
            perm,
            inv_perm,
            rope_cos_sin=rope_cos_sin,
        )


def _sample_idx_per_token(
    padded_lengths: Sequence[int], sp_size: int, device: torch.device
) -> torch.Tensor:
    counts = torch.tensor(
        [int(p) // sp_size for p in padded_lengths], dtype=torch.long, device=device
    )
    return torch.repeat_interleave(
        torch.arange(len(padded_lengths), dtype=torch.long, device=device), counts
    )


class H3OmniModel(nn.Module):
    """Portable standalone MiniMax H3 (H3-Omni-Transformer) model.

    Uses continuous packed multi-modal token latents ``[T_local, in_channels]``,
    per-token ``positions`` & ``modality_ids`` (``0=vid, 1=txt, 2=aud``), and
    per-sample ``timesteps`` (``[num_local_samples]``).
    """

    def __init__(self, arch: H3ArchConfig) -> None:
        super().__init__()
        self.arch = arch
        self.config = arch
        self.in_proj = nn.Linear(arch.in_channels, arch.hidden_size, bias=False)
        self.time_embedder = H3TimestepEmbedder(arch.time_embed_dim)
        self.layers = nn.ModuleDict(
            {str(i): H3Block(arch, i) for i in range(arch.num_layers)}
        )
        self.final_norm = H3RMSNorm(arch.hidden_size, arch.norm_eps)
        self.out_proj = nn.Linear(arch.hidden_size, arch.out_channels, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        scale = 0.02 / math.sqrt(max(1, self.arch.num_layers))
        nn.init.normal_(self.in_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        for b in iter_inner_blocks(self):
            for name, m in b.named_modules():
                if isinstance(m, nn.Linear) and "adaln_proj" not in name:
                    nn.init.normal_(m.weight, mean=0.0, std=scale)
            b.adaln_proj.reset_parameters()

    def enable_activation_checkpointing(
        self,
        enabled: bool = True,
        *,
        mode: str = "full",
        selective_stride: int = 1,
    ) -> None:
        """Configure AC across all blocks: ``none`` | ``full`` | ``selective`` (save Attention)."""
        stride = max(1, int(selective_stride))
        for idx, b in enumerate(iter_inner_blocks(self)):
            if not hasattr(b, "use_ac"):
                continue
            if not enabled or mode == "none":
                b.use_ac = False
                b.ac_mode = "none"
            elif mode == "selective":
                b.use_ac = True
                b.ac_mode = "selective" if (idx % stride == 0) else "full"
            else:
                b.use_ac = True
                b.ac_mode = "full"

    def set_attention_backend(self, backend: str = "auto") -> None:
        for b in iter_inner_blocks(self):
            if hasattr(b, "joint_attn") and hasattr(b.joint_attn, "inner_attention"):
                b.joint_attn.inner_attention.attn_backend = backend

    def forward(
        self,
        latents: torch.Tensor,
        positions: torch.Tensor,
        modality_ids: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int] | None = None,
        sp_size: int = 1,
        relay_route: dict | None = None,
    ) -> torch.Tensor:
        del relay_route
        if padded_lengths is None:
            padded_lengths = list(sample_lengths)
        device = latents.device
        perm, inv_perm = _build_ulysses_sample_permutations(
            padded_lengths, sp_size, device
        )
        s_idx = _sample_idx_per_token(padded_lengths, sp_size, device)
        rope_cos_sin = _precompute_rope_cos_sin(
            positions, self.arch.attention_head_dim, self.arch.rope_theta
        )
        h = self.in_proj(latents)
        t_emb = self.time_embedder(timesteps)
        with active_sp_context(sp_size):
            for layer in self.layers.values():
                h = layer(
                    h,
                    t_emb,
                    positions,
                    modality_ids,
                    s_idx,
                    sample_lengths,
                    padded_lengths,
                    sp_size=sp_size,
                    perm=perm,
                    inv_perm=inv_perm,
                    rope_cos_sin=rope_cos_sin,
                )
        return self.out_proj(self.final_norm(h))


# =============================================================================
# Layer Relay Adapter & FSDP2 Application for MiniMax H3
# =============================================================================
@dataclass
class _H3SegCtx:
    positions: torch.Tensor
    modality_ids: torch.Tensor
    t_emb: torch.Tensor
    sample_idx_per_token: torch.Tensor
    sample_lengths: list[int]
    padded_lengths: list[int]
    local_len: int
    sp_size: int
    hidden: int
    hist_dtype: torch.dtype
    perm: torch.Tensor | None
    inv_perm: torch.Tensor | None
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor]


def _exchange_h3_raw_meta(
    positions: torch.Tensor,
    modality_ids: torch.Tensor,
    t_emb_all: torch.Tensor,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int],
    sp_size: int,
    pos_of: dict[int, int],
    sched,
    groups,
    owner,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]]:
    """Exchange moving samples' ``(positions, modality_ids, t_emb_detached, lengths)``."""
    L = len(owner)
    home = {sid: g for g, (_, _, sids) in enumerate(groups) for sid in sids}
    lane = sched.lane
    dests: dict[int, list[int]] = {}
    for sid in sched.moving_home:
        gs = sorted({owner[l][sid] for l in range(L)} - {sched.gi})
        if gs:
            dests[sid] = [groups[g][0] + lane for g in gs]
    srcs = {sid: groups[home[sid]][0] + lane for sid in sched.incoming}
    if not dests and not srcs:
        return {}

    own_meta = {}
    for sid in dests:
        idx = pos_of[sid]
        p_seg = _slice_packed_tensor(positions, padded_lengths, sp_size, [idx]).clone()
        m_seg = _slice_packed_tensor(modality_ids, padded_lengths, sp_size, [idx]).clone()
        # Timestep embedding of this single sample [1, t_dim]
        t_seg = t_emb_all[idx : idx + 1].detach().clone()
        own_meta[sid] = (p_seg, m_seg, t_seg, int(sample_lengths[idx]), int(padded_lengths[idx]))

    # Round 1: header [orig_len, pad_len, local_len, t_dim]
    t_dim = int(t_emb_all.shape[-1])
    hdr_out = {
        sid: torch.tensor(
            [m[3], m[4], int(m[0].numel()), t_dim], dtype=torch.int64, device=device
        )
        for sid, m in own_meta.items()
    }
    hdr_in = {sid: torch.empty(4, dtype=torch.int64, device=device) for sid in srcs}
    ops = []
    for sid in sorted(dests):
        for dst in dests[sid]:
            ops.append(dist.P2POp(dist.isend, hdr_out[sid], dst, group=COMM.group))
    for sid in sorted(srcs):
        ops.append(dist.P2POp(dist.irecv, hdr_in[sid], srcs[sid], group=COMM.group))
    for w in _batch(ops, ("h3_rawx_hdr", -1)):
        w.wait()

    # Round 2: packed [positions, modality_ids, t_emb]
    ops, bufs, keep = [], {}, []
    for sid in sorted(dests):
        p_seg, m_seg, t_seg, _, _ = own_meta[sid]
        buf = pack_flat([p_seg, m_seg, t_seg])
        assert buf is not None
        keep.append(buf)
        for dst in dests[sid]:
            ops.append(dist.P2POp(dist.isend, buf, dst, group=COMM.group))

    meta_in = {}
    for sid in sorted(srcs):
        orig_l, pad_l, local_l, td = [int(x) for x in hdr_in[sid].tolist()]
        specs = [
            ((local_l,), positions.dtype),
            ((local_l,), modality_ids.dtype),
            ((1, td), t_emb_all.dtype),
        ]
        meta_in[sid] = (orig_l, pad_l, specs)
        bufs[sid] = torch.empty(flat_nbytes(specs), dtype=torch.uint8, device=device)
        ops.append(dist.P2POp(dist.irecv, bufs[sid], srcs[sid], group=COMM.group))
    for w in _batch(ops, ("h3_rawx_data", -1)):
        w.wait()

    out = {}
    for sid in srcs:
        orig_l, pad_l, specs = meta_in[sid]
        p_seg, m_seg, t_seg = unpack_flat(bufs[sid], specs)
        out[sid] = (p_seg, m_seg, t_seg, [orig_l], [pad_l])
    return out


def _h3_relay_forward(
    self: H3OmniModel,
    latents: torch.Tensor,
    positions: torch.Tensor,
    modality_ids: torch.Tensor,
    timesteps: torch.Tensor,
    *,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int] | None = None,
    sp_size: int = 1,
    relay_route: dict | None = None,
) -> torch.Tensor:
    """Bound forward replacement for ``H3OmniModel`` installed by :func:`install_h3_relay`."""
    rt = RUNTIME
    drain_backward_sends()
    COMM.p2p_step += 1
    _arm_hang_dump()

    if relay_route is not None:
        rt.route = relay_route
        if rt.mode_lock is not None:
            rt.mode = rt.mode_lock

    if padded_lengths is None:
        padded_lengths = list(sample_lengths)

    if rt.route is None or rt.mode == "static":
        COMM.bytes_sent = 0
        COMM.block_calls = self.arch.num_layers
        return self._relay_orig_forward(
            latents,
            positions,
            modality_ids,
            timesteps,
            sample_lengths=sample_lengths,
            padded_lengths=padded_lengths,
            sp_size=sp_size,
        )

    device = latents.device
    rt.use_cuda_events = device.type == "cuda"
    rank = dist.get_rank()
    n_layers = self._relay_n_layers
    total = self._relay_num_layers
    n_plan = rt.plan_n or n_layers
    hidden = self.arch.hidden_size

    groups, cost, local_order, tok_counts = _actual_seq_route(
        rt.route, sample_lengths, padded_lengths, rank, device
    )
    sel = rt.sel and rt.mode in ("relaym", "notransfer")
    cfg_sel = sel_config(rt.sel_cfg) if sel else None
    if (
        cfg_sel is not None
        and rt.auto_s_per_unit is not None
        and "s_per_unit=" not in (rt.sel_cfg or "")
    ):
        cfg_sel["s_per_unit"] = float(rt.auto_s_per_unit)
        cfg_sel["s0"] = 0.0
    key = (
        rt.route["key"],
        rt.mode,
        rt.policy,
        n_plan,
        total,
        rt.topo,
        rt.intra_node_only,
        rt.shard_size,
        rt.no_swap,
        tuple(sorted(cfg_sel.items())) if cfg_sel is not None else None,
        tuple(map(tuple, (g[2] for g in groups))),
    )
    if key not in rt.plan_cache:
        choice, win = "", None
        if sel and cfg_sel is not None:
            win, cuts, scores = choose_plan(
                groups,
                cost,
                tok_counts,
                total,
                0,
                hidden,
                cfg_sel,
                topo=rt.topo,
                allow_swap=not rt.no_swap,
                ranks_per_node=rt.ranks_per_node,
                intra_node_only=rt.intra_node_only,
                shard_size=rt.shard_size,
            )
            n_plan = win or n_plan
            owner, split = owner_table(cuts, groups, n_plan, total, rt.mode), ()
            crit_s_step = total * max(
                (sum(cost[s] for s in sids) / sp for _, sp, sids in groups),
                default=0.0,
            )
            est_s = cfg_sel["s0"] + cfg_sel["s_per_unit"] * crit_s_step
            choice = (
                f" sel={'w%d' % win if win else 'static'} est={est_s:.1f}s "
                + " ".join(
                    f"w{n}:{s:+.4f}/th{th:+.4f}/gb{gb:.4f}"
                    for n, (s, th, gb) in sorted(scores.items())
                )
            )
        else:
            cuts, owner, split = make_plan(
                groups,
                cost,
                n_plan,
                total,
                rt.mode,
                topo=rt.topo,
                allow_swap=not rt.no_swap,
                ranks_per_node=rt.ranks_per_node,
                intra_node_only=rt.intra_node_only,
                shard_size=rt.shard_size,
            )
        sched = (
            build_rank_schedule(groups, owner, rank, n_plan, rt.policy, split)
            if win != 0
            else None
        )
        rt.plan_cache = {key: (cuts, owner, sched)}
        if rank == 0 and rt.log_plan:
            st_plan = plan_stats(groups, cost, owner, ranks_per_node=rt.ranks_per_node)
            print(
                f"[relay-h3] key={rt.route['key']} mode={rt.mode} policy={rt.policy} "
                f"bwd={rt.bwd} xfer={rt.xfer} pack={int(rt.pack_coresident)} N={n_plan} "
                f"groups={len(groups)} moving={st_plan['moving']} "
                f"handoffs={st_plan['handoffs_total']} xnode={st_plan['cross_node_frac']*100:.1f}% "
                f"offhome={st_plan['offhome_frac']:.4f} "
                f"pred_delta={st_plan['delta_before']:.4f}->{st_plan['delta_after']:.4f} "
                f"layer_delta={st_plan['per_layer_delta_after']:.4f}"
                + choice,
                flush=True,
            )

    cuts, owner, sched = rt.plan_cache[key]
    if sched is None:
        COMM.bytes_sent = 0
        COMM.block_calls = self.arch.num_layers
        return self._relay_orig_forward(
            latents,
            positions,
            modality_ids,
            timesteps,
            sample_lengths=sample_lengths,
            padded_lengths=padded_lengths,
            sp_size=sp_size,
        )

    COMM.no_transfer = rt.mode == "notransfer"
    COMM.xfer_dtype = rt.xfer
    if COMM.group is None:
        raise RuntimeError("relay: P2P group not initialized (call install_h3_relay first)")

    # Single-call input & time projection across all local samples (FSDP2-safe).
    h_all_in = self.in_proj(latents)
    t_emb_all = self.time_embedder(timesteps)
    emb_dtype = h_all_in.dtype

    pos_of = {sid: i for i, sid in enumerate(local_order)}
    seg_samples: dict[int, list[int]] = {}
    if sched.stationary:
        seg_samples[S0] = sched.stationary
    for sid in sched.moving_home:
        seg_samples[sid] = [sid]
    home_segs = list(seg_samples)

    # Carry each moving sample's timestep embedding [1, t_dim] inside the relayed
    # flat state [h, t_emb, tag] so gradients flow back to home's time_embedder
    # identically to static mode!
    raw_in = _exchange_h3_raw_meta(
        positions,
        modality_ids,
        t_emb_all,
        sample_lengths,
        padded_lengths,
        sp_size,
        pos_of,
        sched,
        groups,
        owner,
        device,
    )

    ctxs: dict[int, _H3SegCtx] = {}
    init: dict[int, list[torch.Tensor]] = {}
    seg_order = (
        list(sched.incoming)
        + list(sched.moving_home)
        + ([S0] if sched.stationary else [])
    )
    for segid in seg_order:
        if segid in home_segs:
            idxs = [pos_of[s] for s in seg_samples[segid]]
            p_seg = _slice_packed_tensor(positions, padded_lengths, sp_size, idxs)
            m_seg = _slice_packed_tensor(modality_ids, padded_lengths, sp_size, idxs)
            h0 = _slice_packed_tensor(h_all_in, padded_lengths, sp_size, idxs)
            t0 = t_emb_all[idxs]
            seg_orig = [int(sample_lengths[i]) for i in idxs]
            seg_pad = [int(padded_lengths[i]) for i in idxs]
            tag0 = torch.full(
                (), float((segid + 1) * 1000), dtype=torch.float64, device=device
            )
            init[segid] = [h0, t0, tag0]
        else:
            p_seg, m_seg, t0, seg_orig, seg_pad = raw_in[segid]

        perm, inv_perm = _build_ulysses_sample_permutations(seg_pad, sp_size, device)
        s_idx = _sample_idx_per_token(seg_pad, sp_size, device)
        rope_cs = _precompute_rope_cos_sin(
            p_seg, self.arch.attention_head_dim, self.arch.rope_theta
        )
        ctxs[segid] = _H3SegCtx(
            positions=p_seg,
            modality_ids=m_seg,
            t_emb=t0,
            sample_idx_per_token=s_idx,
            sample_lengths=seg_orig,
            padded_lengths=seg_pad,
            local_len=int(p_seg.numel()),
            sp_size=sp_size,
            hidden=hidden,
            hist_dtype=emb_dtype,
            perm=perm,
            inv_perm=inv_perm,
            rope_cos_sin=rope_cs,
        )

    t_dim = self.arch.time_embed_dim

    def compute_fn(l: int, segid: int, flat: list[torch.Tensor], ctx: _H3SegCtx, block):
        del l
        h, t_seg, tag = flat[0], flat[1], flat[2]
        if segid == S0:
            h_out = block(
                h,
                t_seg,
                ctx.positions,
                ctx.modality_ids,
                ctx.sample_idx_per_token,
                ctx.sample_lengths,
                ctx.padded_lengths,
                sp_size=ctx.sp_size,
                perm=ctx.perm,
                inv_perm=ctx.inv_perm,
                rope_cos_sin=ctx.rope_cos_sin,
            )
        else:
            with no_block_caches():
                h_out = block(
                    h,
                    t_seg,
                    ctx.positions,
                    ctx.modality_ids,
                    ctx.sample_idx_per_token,
                    ctx.sample_lengths,
                    ctx.padded_lengths,
                    sp_size=ctx.sp_size,
                    perm=ctx.perm,
                    inv_perm=ctx.inv_perm,
                    rope_cos_sin=ctx.rope_cos_sin,
                )
        return [h_out, t_seg, tag + 1]

    merged_ctx_cache: dict[tuple[int, ...], tuple] = {}

    def _get_merged_ctx(segids: list[int], ctx_map: dict[int, _H3SegCtx]):
        mkey = tuple(segids)
        cached = merged_ctx_cache.get(mkey)
        if cached is not None:
            return cached
        c_list = [ctx_map[s] for s in segids]
        pos_cat = torch.cat([c.positions for c in c_list], dim=0)
        mod_cat = torch.cat([c.modality_ids for c in c_list], dim=0)
        orig_cat = [L for c in c_list for L in c.sample_lengths]
        pad_cat = [P for c in c_list for P in c.padded_lengths]
        s_idx_cat = _sample_idx_per_token(pad_cat, sp_size, device)
        perm_cat, inv_perm_cat = _build_ulysses_sample_permutations(pad_cat, sp_size, device)
        rope_cat = (
            torch.cat([c.rope_cos_sin[0] for c in c_list], dim=0),
            torch.cat([c.rope_cos_sin[1] for c in c_list], dim=0),
        )
        tok_splits = [c.local_len for c in c_list]
        val = (pos_cat, mod_cat, s_idx_cat, orig_cat, pad_cat, perm_cat, inv_perm_cat, rope_cat, tok_splits)
        merged_ctx_cache[mkey] = val
        return val

    def compute_packed_fn(
        l: int,
        segids: list[int],
        flats: list[list[torch.Tensor]],
        ctx_map: dict[int, _H3SegCtx],
        block,
    ) -> list[list[torch.Tensor]]:
        del l
        (
            pos_cat,
            mod_cat,
            s_idx_cat,
            orig_cat,
            pad_cat,
            perm_cat,
            inv_perm_cat,
            rope_cat,
            tok_splits,
        ) = _get_merged_ctx(segids, ctx_map)
        h_cat = torch.cat([f[0] for f in flats], dim=0)
        t_cat = torch.cat([f[1] for f in flats], dim=0)
        with no_block_caches():
            h_out_cat = block(
                h_cat,
                t_cat,
                pos_cat,
                mod_cat,
                s_idx_cat,
                orig_cat,
                pad_cat,
                sp_size=sp_size,
                perm=perm_cat,
                inv_perm=inv_perm_cat,
                rope_cos_sin=rope_cat,
            )
        h_outs = torch.split(h_out_cat, tok_splits, dim=0)
        return [[h_outs[i], flats[i][1], flats[i][2] + 1] for i in range(len(segids))]

    def spec_fn(segid: int, layer_done: int):
        del layer_done
        ctx = ctxs[segid]
        n_s = len(ctx.sample_lengths)
        return [
            ((ctx.local_len, ctx.hidden), ctx.hist_dtype),
            ((n_s, t_dim), ctx.hist_dtype),
            ((), torch.float64),
        ]

    def anchor_index_fn(flat: list[torch.Tensor]) -> int:
        del flat
        return 0

    _engine.STEP = StepState(
        sched=sched,
        compute_fn=compute_fn,
        compute_packed_fn=compute_packed_fn,
        spec_fn=spec_fn,
        anchor_index_fn=anchor_index_fn,
        ctxs=ctxs,
        policy=rt.policy,
        device=device,
        timing=rt.timing,
        owner=owner,
        hist_fn=None,
    )
    COMM.bytes_sent = 0
    COMM.block_calls = 0
    COMM.stall_events = []
    token = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
    held = dict(init)

    if rt.trace:
        TRACE.clear()
        _trace("fwd_start", -1)

    with active_sp_context(sp_size):
        for unit in iter_relay_units(self):
            if rt.trace:
                held, token = _mark_unit_io(
                    held, token, ("unit_in_done", unit.unit_index), inputs=True
                )
            held, token = unit(_relay_held=held, _relay_token=token)
            if rt.trace:
                _mark_unit_io(
                    held, token, ("unit_out_grad", unit.unit_index), inputs=False
                )

    if token.requires_grad and (COMM.pre or COMM.early):
        token.register_hook(lambda g: (_flush_early(), g)[1])
    if token.requires_grad and V6.order:
        token.register_hook(lambda g: (_v6_flush(), g)[1])

    # Reassemble home hidden states before single-call final_norm + out_proj (FSDP2-safe).
    h_segs: dict[int, torch.Tensor] = {}
    tags: dict[int, torch.Tensor] = {}
    t_zero = torch.zeros((), device=device, dtype=emb_dtype)
    for segid in home_segs:
        h_segs[segid] = held[segid][0]
        t_zero = t_zero + held[segid][1].sum() * 0
        tags[segid] = held[segid][2]

    h_final_all = _reassemble_seq_outputs(
        h_segs, seg_samples, local_order, padded_lengths, sp_size
    )
    h_final_all = h_final_all + token.to(h_final_all.dtype) * 0 + t_zero
    pred_all = self.out_proj(self.final_norm(h_final_all))

    rt.last = {
        "tags": tags,
        "trace": _engine.STEP.trace,
        "stalls": list(COMM.stall_events),
        "bytes_sent": COMM.bytes_sent,
        "sched": sched,
        "cuts": cuts,
        "home_segs": home_segs,
        "seg_samples": seg_samples,
    }
    return pred_all


def install_h3_relay(
    model: H3OmniModel,
    n_layers: int | None = None,
    config: RelayConfig | None = None,
) -> H3OmniModel:
    """Install Layer Relay onto ``H3OmniModel``."""
    cfg = config or RelayConfig()
    unit_layers = int(n_layers if n_layers is not None else cfg.n_layers)
    RUNTIME.apply_config(cfg)

    if not hasattr(model, "_relay_n_layers"):
        regroup_layers_for_relay(model, unit_layers)
        model._relay_orig_forward = model.forward
        model.forward = types.MethodType(_h3_relay_forward, model)

    setup_diagnostics(cfg)
    make_relay_groups(nccl_ctas=cfg.nccl_ctas)
    return model


def apply_fsdp_to_h3_model(
    model: H3OmniModel,
    dp_mesh=None,
    *,
    param_dtype: torch.dtype | None = None,
    reduce_dtype: torch.dtype | None = None,
    reshard_after_forward: bool = True,
    prefetch_depth: int = 0,
    zero_missing_grads: bool = False,
    rs_debug_level: int = 0,
) -> H3OmniModel:
    """Apply FSDP2 ``fully_shard`` to ``H3OmniModel`` (input, each ``RelayUnit``, output, root)."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    fsdp_kwargs: dict[str, Any] = {"reshard_after_forward": reshard_after_forward}
    if dp_mesh is not None:
        fsdp_kwargs["mesh"] = dp_mesh
    if param_dtype is not None or reduce_dtype is not None:
        fsdp_kwargs["mp_policy"] = MixedPrecisionPolicy(
            param_dtype=param_dtype,
            reduce_dtype=reduce_dtype,
            cast_forward_inputs=False,
        )

    fully_shard([model.in_proj, model.time_embedder], **fsdp_kwargs)
    units = list(iter_relay_units(model))
    for i, unit in enumerate(units):
        # Keep the last unit unsharded across the fwd->bwd boundary to save an AllGather.
        unit_kwargs = (
            {**fsdp_kwargs, "reshard_after_forward": False}
            if i == len(units) - 1
            else fsdp_kwargs
        )
        fully_shard(unit, **unit_kwargs)
    fully_shard([model.final_norm, model.out_proj], **fsdp_kwargs)
    fully_shard(model, **{**fsdp_kwargs, "reshard_after_forward": False})

    if prefetch_depth > 0:
        from .engine import set_fsdp_prefetch_depth

        set_fsdp_prefetch_depth(model, prefetch_depth)
    if zero_missing_grads or rs_debug_level > 0:
        from .engine import install_fsdp_zero_missing_grads_guard

        install_fsdp_zero_missing_grads_guard(
            zero_fill=zero_missing_grads, debug_level=rs_debug_level
        )
    return model


def compile_h3_model(model: H3OmniModel) -> H3OmniModel:
    """Compile dynamic-length SwiGLU & AdaLN sub-modules with ``torch.compile(dynamic=True)``.

    Compiling leaf MLP/AdaLN modules rather than the whole ``RelayUnit`` avoids
    graph breaks on Ulysses All-to-All, FlashAttention varlen, and Layer Relay
    P2P autograd hooks while still fusing SwiGLU silu*mul and AdaLN index/mod ops
    across variable sequence lengths ``T`` without recompilation.
    """
    for b in iter_inner_blocks(model):
        if hasattr(b, "mlp"):
            b.mlp = torch.compile(b.mlp, dynamic=True)
        if hasattr(b, "adaln_proj"):
            b.adaln_proj.forward_per_token = torch.compile(
                b.adaln_proj.forward_per_token, dynamic=True
            )
    return model


# =============================================================================
# Synthetic Multi-Modal Packed Batch & Exact Flow-Matching MSE Loss
# =============================================================================
@dataclass
class H3PackedLocalBatch:
    """Rank-local packed multi-modal H3 batch for one Hot-Switch SP group."""

    latents: torch.Tensor  # [T_local, in_channels]
    targets: torch.Tensor  # [T_local, out_channels]
    valid_mask: torch.Tensor  # [T_local] bool (False on SP padding tokens)
    positions: torch.Tensor  # [T_local] int64
    modality_ids: torch.Tensor  # [T_local] int64 in {0=vid, 1=txt, 2=aud}
    timesteps: torch.Tensor  # [num_local_samples] float32
    sample_lengths: list[int]
    padded_lengths: list[int]
    sp_size: int


def generate_h3_multimodal_microbatch(
    *,
    num_samples: int,
    in_channels: int,
    out_channels: int,
    min_len: int = 128,
    max_len: int = 4096,
    distribution: str = "lognormal",
    explicit_lengths: Sequence[int] | None = None,
    seed: int = 42,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    align_multiple: int = 8,
    modality_num: int = 3,
) -> tuple[
    list[torch.Tensor],
    list[torch.Tensor],
    list[torch.Tensor],
    list[float],
]:
    """Generate deterministic multi-modal (video/text/audio) packed micro-batch.

    Returns ``(latents_list, targets_list, modality_ids_list, timesteps_list)``
    identical across all ranks given the same ``seed``.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    if explicit_lengths is not None:
        lengths = [max(align_multiple, int(L)) for L in explicit_lengths]
    else:
        lengths = []
        for i in range(num_samples):
            if distribution == "uniform":
                L = int(torch.randint(min_len, max_len + 1, (1,), generator=gen).item())
            elif distribution == "bimodal":
                if i % 4 == 0:
                    L = int(
                        torch.randint(
                            max(min_len, max_len // 2), max_len + 1, (1,), generator=gen
                        ).item()
                    )
                else:
                    L = int(
                        torch.randint(
                            min_len, max(min_len + 1, max_len // 4), (1,), generator=gen
                        ).item()
                    )
            else:
                z = float(torch.randn(1, generator=gen).item())
                frac = math.exp(0.75 * z) / (1.0 + math.exp(0.75 * z))
                L = int(min_len + (max_len - min_len) * (frac**1.8))
            L = max(align_multiple, (L // align_multiple) * align_multiple)
            lengths.append(L)

    latents_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    mod_list: list[torch.Tensor] = []
    ts_list: list[float] = []
    for L in lengths:
        x = torch.randn(L, in_channels, generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        y = torch.randn(L, out_channels, generator=gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        # Layout per sample: ~75% video (0), ~10% text (1), ~15% audio (2)
        if modality_num >= 3:
            n_vid = max(1, int(L * 0.75))
            n_txt = max(0, int(L * 0.10))
            n_aud = max(0, L - n_vid - n_txt)
            mods = torch.cat(
                [
                    torch.full((n_vid,), MOD_VID, dtype=torch.long),
                    torch.full((n_txt,), MOD_TXT, dtype=torch.long),
                    torch.full((n_aud,), MOD_AUD, dtype=torch.long),
                ]
            )[:L].to(device=device)
        else:
            mods = torch.zeros(L, dtype=torch.long, device=device)
        t_val = float(torch.rand(1, generator=gen).item())
        latents_list.append(x)
        targets_list.append(y)
        mod_list.append(mods)
        ts_list.append(t_val)
    return latents_list, targets_list, mod_list, ts_list


def shard_h3_local_batch(
    latents_list: Sequence[torch.Tensor],
    targets_list: Sequence[torch.Tensor],
    mod_list: Sequence[torch.Tensor],
    ts_list: Sequence[float],
    *,
    local_indices: Sequence[int],
    sp_size: int,
    sp_local_rank: int,
) -> H3PackedLocalBatch:
    """Shard a Hot-Switch group's H3 multi-modal samples onto ``sp_local_rank``."""
    lat_chunks, tgt_chunks, mask_chunks, pos_chunks, mod_chunks = [], [], [], [], []
    orig_lens, pad_lens, local_ts = [], [], []
    device = latents_list[0].device
    dtype = latents_list[0].dtype

    for idx in local_indices:
        x = latents_list[idx]
        y = targets_list[idx]
        m = mod_list[idx]
        L = int(x.shape[0])
        pad_L = ((L + sp_size - 1) // sp_size) * sp_size
        chunk = pad_L // sp_size

        pos = torch.arange(pad_L, dtype=torch.long, device=device)
        valid = torch.arange(pad_L, device=device) < L
        if pad_L > L:
            pad_n = pad_L - L
            x = torch.cat([x, torch.zeros(pad_n, x.shape[1], device=device, dtype=dtype)], dim=0)
            y = torch.cat([y, torch.zeros(pad_n, y.shape[1], device=device, dtype=dtype)], dim=0)
            m = torch.cat([m, torch.zeros(pad_n, device=device, dtype=torch.long)], dim=0)

        s0 = sp_local_rank * chunk
        s1 = s0 + chunk
        lat_chunks.append(x[s0:s1])
        tgt_chunks.append(y[s0:s1])
        mask_chunks.append(valid[s0:s1])
        pos_chunks.append(pos[s0:s1])
        mod_chunks.append(m[s0:s1])
        orig_lens.append(L)
        pad_lens.append(pad_L)
        local_ts.append(float(ts_list[idx]))

    return H3PackedLocalBatch(
        latents=torch.cat(lat_chunks, dim=0),
        targets=torch.cat(tgt_chunks, dim=0),
        valid_mask=torch.cat(mask_chunks, dim=0),
        positions=torch.cat(pos_chunks, dim=0),
        modality_ids=torch.cat(mod_chunks, dim=0),
        timesteps=torch.tensor(local_ts, dtype=torch.float32, device=device),
        sample_lengths=orig_lens,
        padded_lengths=pad_lens,
        sp_size=sp_size,
    )


def compute_hot_switch_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    fsdp_averages_grads: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-averaged Flow-Matching MSE loss invariant to dynamic SP sizes."""
    diff_sq = (preds.float() - targets.float()).pow(2).mean(dim=-1)  # [T_local]
    valid_f = valid_mask.to(torch.float32)
    local_sum = (diff_sq * valid_f).sum()
    local_valid = valid_mask.sum().to(torch.float64)

    if dist.is_initialized():
        global_valid = local_valid.clone()
        dist.all_reduce(global_valid, op=dist.ReduceOp.SUM)
        global_sum = local_sum.detach().to(torch.float64)
        dist.all_reduce(global_sum, op=dist.ReduceOp.SUM)
        world = dist.get_world_size()
    else:
        global_valid = local_valid
        global_sum = local_sum.detach().to(torch.float64)
        world = 1

    denom = global_valid.clamp_min(1.0)
    scale = (float(world) / denom) if fsdp_averages_grads else (1.0 / denom)
    backward_loss = local_sum * scale.to(local_sum.dtype)
    global_mean_loss = (global_sum / denom).to(torch.float32)
    return backward_loss, global_mean_loss
