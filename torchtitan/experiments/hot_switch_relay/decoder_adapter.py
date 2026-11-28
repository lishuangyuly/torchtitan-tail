# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Decoder adapter & standalone Llama3-style RelayTransformer for Layer Relay.

Supports two usage modes without depending on any internal TorchTitan code:

1. **Official TorchTitan ``Decoder`` models** (e.g. ``Llama3Model``,
   ``Qwen3Model``): ``install_relay_on_decoder(model, n_layers, config)``
   regroups ``model.layers`` (``ModuleDict``) into ``RelayUnit`` FSDP units
   and routes ``forward`` through ``relay_decoder_forward``.
2. **Standalone ``RelayTransformer``**: a clean, pure-PyTorch Llama3-style
   decoder (RMSNorm + RoPE + GQA + ``HotSwitchUlyssesVarlenAttention`` +
   SwiGLU, plus optional Block AttnRes multi-history residual stream for
   testing ``inc_hist`` and ``bf16``/``fp8`` wire formats) that runs end-to-end
   with FSDP2 + Activation Checkpointing + Hot-Switch + Layer Relay in any
   standard PyTorch environment (CPU/Gloo or CUDA/NCCL).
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

from .comm import (
    COMM,
    RUNTIME,
    TRACE,
    V6,
    _arm_hang_dump,
    _batch,
    _mark_unit_io,
    _trace,
    _v6_flush,
    _flush_early,
    drain_backward_sends,
    flat_nbytes,
    make_relay_groups,
    pack_flat,
    setup_diagnostics,
    unpack_flat,
)
from .config import RelayConfig
from .engine import (
    RelayUnit,
    StepState,
    install_fsdp_zero_missing_grads_guard,
    iter_inner_blocks,
    iter_relay_units,
    no_block_caches,
    set_fsdp_prefetch_depth,
)
from . import engine as _engine
from .hot_switch_solver import compute_per_sample_weight
from .planner import (
    S0,
    attnres_layout_after,
    build_rank_schedule,
    choose_plan,
    make_plan,
    owner_table,
    parse_cost_ql,
    plan_stats,
    sel_config,
)
from .sp_groups import HotSwitchSPManager, active_sp_context
from .ulysses_sp import (
    HotSwitchUlyssesVarlenAttention,
    PackedSPBatch,
    _build_ulysses_sample_permutations,
)


# =============================================================================
# Standalone Llama3-style RelayTransformer (zero external package deps)
# =============================================================================
@dataclass
class RelayTransformerConfig:
    """Hyperparameters for the standalone Llama3-style RelayTransformer."""

    vocab_size: int = 1024
    dim: int = 256
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int | None = None
    ffn_hidden_dim: int | None = None
    max_seq_len: int = 4096
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    # 0 = standard single residual stream (Llama3/Qwen3/H3).
    # >0 = Block AttnRes with multi-entry history + fp32 partial (exercises inc_hist).
    attnres_block_size: int = 0
    is_causal: bool = True

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.ffn_hidden_dim is None:
            # Standard SwiGLU multiple (~8/3 * dim, rounded to 64).
            raw = int(2 * (4 * self.dim) / 3)
            self.ffn_hidden_dim = max(64, ((raw + 63) // 64) * 64)
        assert self.dim % self.n_heads == 0
        assert self.n_heads % self.n_kv_heads == 0


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype) * self.weight


def _apply_rope(
    q_THD: torch.Tensor,
    k_THD: torch.Tensor,
    positions: torch.Tensor,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard NeoX/Llama-style rotary positional embedding on ``[T, H, D]``."""
    D = q_THD.shape[-1]
    half = D // 2
    device = q_THD.device
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    freqs = torch.outer(positions.float(), inv_freq)  # [T, D/2]
    cos = freqs.cos().unsqueeze(1)  # [T, 1, D/2]
    sin = freqs.sin().unsqueeze(1)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x1, x2 = xf[..., :half], xf[..., half:]
        out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return out.to(x.dtype)

    return _rot(q_THD), _rot(k_THD)


class _BlockAttnResMix(nn.Module):
    """Lightweight block AttnRes state mixer over ``(history, partial)``."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = _RMSNorm(dim, eps=eps)
        self.query = nn.Parameter(torch.zeros(dim))

    def forward(
        self, hist: tuple[torch.Tensor, ...], partial: torch.Tensor | None
    ) -> torch.Tensor:
        entries = list(hist) + ([partial.to(hist[0].dtype)] if partial is not None else [])
        if len(entries) == 1:
            return entries[0]
        stack = torch.stack(entries, dim=0)  # [K, T, D]
        normed = self.norm(stack)
        logits = torch.einsum("ktd,d->kt", normed.float(), self.query.float())
        weights = F.softmax(logits, dim=0).unsqueeze(-1).to(stack.dtype)
        return (stack * weights).sum(dim=0)


class RelayTransformerBlock(nn.Module):
    """Llama3-style Transformer block supporting Hot-Switch Ulysses SP & optional Block AttnRes."""

    def __init__(self, cfg: RelayTransformerConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.dim = cfg.dim
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads or cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.rope_theta = cfg.rope_theta
        self.attnres_block_size = cfg.attnres_block_size

        self.attention_norm = _RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.inner_attention = HotSwitchUlyssesVarlenAttention(
            is_causal=cfg.is_causal,
            scale=self.head_dim**-0.5,
        )

        self.ffn_norm = _RMSNorm(cfg.dim, eps=cfg.norm_eps)
        assert cfg.ffn_hidden_dim is not None
        self.w1 = nn.Linear(cfg.dim, cfg.ffn_hidden_dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.ffn_hidden_dim, bias=False)
        self.w2 = nn.Linear(cfg.ffn_hidden_dim, cfg.dim, bias=False)

        if self.attnres_block_size > 0:
            self.attnres_attn = (
                _BlockAttnResMix(cfg.dim, eps=cfg.norm_eps) if layer_id > 0 else None
            )
            self.attnres_mlp = _BlockAttnResMix(cfg.dim, eps=cfg.norm_eps)
        else:
            self.attnres_attn = None
            self.attnres_mlp = None

        self.use_ac = False

    def _run_attn(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int],
        sp_size: int,
        perm: torch.Tensor | None,
        inv_perm: torch.Tensor | None,
    ) -> torch.Tensor:
        h = self.attention_norm(x)
        T = h.shape[0]
        q = self.wq(h).view(T, self.n_heads, self.head_dim)
        k = self.wk(h).view(T, self.n_kv_heads, self.head_dim)
        v = self.wv(h).view(T, self.n_kv_heads, self.head_dim)
        q, k = _apply_rope(q, k, positions, self.rope_theta)
        out = self.inner_attention(
            q,
            k,
            v,
            sample_lengths=sample_lengths,
            padded_lengths=padded_lengths,
            sp_size=sp_size,
            perm=perm,
            inv_perm=inv_perm,
        )
        return self.wo(out.reshape(T, -1))

    def _run_ffn(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ffn_norm(x)
        return self.w2(F.silu(self.w1(h)) * self.w3(h))

    def _forward_plain(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int],
        sp_size: int,
        perm: torch.Tensor | None,
        inv_perm: torch.Tensor | None,
    ) -> torch.Tensor:
        h = x + self._run_attn(
            x, positions, sample_lengths, padded_lengths, sp_size, perm, inv_perm
        )
        return h + self._run_ffn(h)

    def _forward_attnres(
        self,
        hist: tuple[torch.Tensor, ...],
        partial: torch.Tensor | None,
        positions: torch.Tensor,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int],
        sp_size: int,
        perm: torch.Tensor | None,
        inv_perm: torch.Tensor | None,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor | None]:
        assert self.attnres_mlp is not None
        bs = self.attnres_block_size
        base_dtype = hist[0].dtype

        # Sub-layer 1: Attention (layer 0 has single embedding input, no mixer needed)
        x_in = (
            self.attnres_attn(hist, partial)
            if self.attnres_attn is not None
            else hist[0]
        )
        delta_attn = self._run_attn(
            x_in, positions, sample_lengths, padded_lengths, sp_size, perm, inv_perm
        )
        p = delta_attn.float() if partial is None else (partial + delta_attn.float())
        r1 = 2 * self.layer_id + 1
        if r1 % bs == 0:
            hist = hist + (p.to(base_dtype),)
            p = None

        # Sub-layer 2: FFN
        x_in2 = self.attnres_mlp(hist, p)
        delta_mlp = self._run_ffn(x_in2)
        p = delta_mlp.float() if p is None else (p + delta_mlp.float())
        r2 = 2 * self.layer_id + 2
        if r2 % bs == 0:
            hist = hist + (p.to(base_dtype),)
            p = None
        return hist, p

    def forward(
        self,
        state,
        positions: torch.Tensor,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int],
        sp_size: int = 1,
        perm: torch.Tensor | None = None,
        inv_perm: torch.Tensor | None = None,
    ):
        if self.attnres_block_size <= 0:
            if self.use_ac and torch.is_grad_enabled():
                def _recompute_plain(x):
                    with active_sp_context(sp_size):
                        return self._forward_plain(
                            x, positions, sample_lengths, padded_lengths, sp_size, perm, inv_perm
                        )

                return pt_checkpoint(_recompute_plain, state, use_reentrant=False)
            return self._forward_plain(
                state, positions, sample_lengths, padded_lengths, sp_size, perm, inv_perm
            )

        hist, partial = state
        if self.use_ac and torch.is_grad_enabled():
            n_h = len(hist)
            has_p = partial is not None
            flat_in = list(hist) + ([partial] if has_p else [])

            def _fn(*tensors):
                h_in = tuple(tensors[:n_h])
                p_in = tensors[n_h] if has_p else None
                with active_sp_context(sp_size):
                    h_out, p_out = self._forward_attnres(
                        h_in, p_in, positions, sample_lengths, padded_lengths, sp_size, perm, inv_perm
                    )
                return (*h_out, p_out) if p_out is not None else tuple(h_out)

            flat_out = pt_checkpoint(_fn, *flat_in, use_reentrant=False)
            n_hist_out, has_p_out = attnres_layout_after(
                self.layer_id + 1, self.attnres_block_size
            )
            if has_p_out:
                return tuple(flat_out[:n_hist_out]), flat_out[n_hist_out]
            return tuple(flat_out[:n_hist_out]), None

        return self._forward_attnres(
            hist, partial, positions, sample_lengths, padded_lengths, sp_size, perm, inv_perm
        )


class RelayTransformer(nn.Module):
    """Standalone Llama3-style decoder ready for Hot-Switch SP + Layer Relay + FSDP2."""

    def __init__(self, config: RelayTransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.layers = nn.ModuleDict(
            {str(i): RelayTransformerBlock(config, i) for i in range(config.n_layers)}
        )
        self.norm = _RMSNorm(config.dim, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.attnres_block_size > 0:
            self.final_attnres = _BlockAttnResMix(config.dim, eps=config.norm_eps)
        else:
            self.final_attnres = None
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_embeddings.weight, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02 / math.sqrt(max(1, self.config.n_layers)))
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def enable_activation_checkpointing(self, enabled: bool = True) -> None:
        for b in iter_inner_blocks(self):
            if hasattr(b, "use_ac"):
                b.use_ac = enabled

    def forward(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        *,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int] | None = None,
        sp_size: int = 1,
        relay_route: dict | None = None,
    ) -> torch.Tensor:
        del relay_route
        if padded_lengths is None:
            padded_lengths = list(sample_lengths)
        perm, inv_perm = _build_ulysses_sample_permutations(
            padded_lengths, sp_size, tokens.device
        )
        h = self.tok_embeddings(tokens)
        bs = self.config.attnres_block_size
        state: Any = ((h,), None) if bs > 0 else h
        with active_sp_context(sp_size):
            for layer in self.layers.values():
                state = layer(
                    state,
                    positions,
                    sample_lengths,
                    padded_lengths,
                    sp_size=sp_size,
                    perm=perm,
                    inv_perm=inv_perm,
                )
        if bs > 0:
            assert self.final_attnres is not None
            h_final = self.final_attnres(state[0], state[1])
        else:
            h_final = state
        return self.lm_head(self.norm(h_final))


# =============================================================================
# Regrouping & FSDP2 application for RelayUnit-based decoders
# =============================================================================
def regroup_layers_for_relay(model: nn.Module, n_layers: int) -> None:
    """Group consecutive blocks in ``model.layers`` into ``RelayUnit`` modules."""
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    if isinstance(model.layers, nn.ModuleDict):
        blocks = list(model.layers.values())
        units = nn.ModuleDict()
        for u, i in enumerate(range(0, len(blocks), n_layers)):
            units[str(u)] = RelayUnit(blocks[i : i + n_layers], u, i)
        model.layers = units
    elif isinstance(model.layers, nn.ModuleList):
        blocks = list(model.layers)
        units_list = [
            RelayUnit(blocks[i : i + n_layers], u, i)
            for u, i in enumerate(range(0, len(blocks), n_layers))
        ]
        model.layers = nn.ModuleList(units_list)
    else:
        raise TypeError(f"Unsupported model.layers container: {type(model.layers)}")
    model._relay_n_layers = n_layers
    model._relay_num_layers = len(blocks)


def apply_fsdp_to_relay_model(
    model: nn.Module,
    dp_mesh=None,
    *,
    param_dtype: torch.dtype | None = None,
    reduce_dtype: torch.dtype | None = None,
    reshard_after_forward: bool = True,
    prefetch_depth: int = 0,
    zero_missing_grads: bool = False,
    rs_debug_level: int = 0,
) -> nn.Module:
    """Apply FSDP2 ``fully_shard`` to each ``RelayUnit`` and root model.

    Works on both ``RelayTransformer`` and official TorchTitan ``Decoder``
    models after ``regroup_layers_for_relay``.
    """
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

    if getattr(model, "tok_embeddings", None) is not None:
        fully_shard(model.tok_embeddings, **fsdp_kwargs)
    for unit in iter_relay_units(model):
        fully_shard(unit, **fsdp_kwargs)
    out_mods = [
        m
        for m in (
            getattr(model, "final_attnres", None),
            getattr(model, "norm", None),
            getattr(model, "lm_head", None),
        )
        if m is not None
    ]
    if out_mods:
        fully_shard(out_mods, **fsdp_kwargs)
    fully_shard(model, **fsdp_kwargs)

    if prefetch_depth > 0:
        set_fsdp_prefetch_depth(model, prefetch_depth)
    if zero_missing_grads or rs_debug_level > 0:
        install_fsdp_zero_missing_grads_guard(
            zero_fill=zero_missing_grads, debug_level=rs_debug_level
        )
    return model


# =============================================================================
# Packed-sequence Layer Relay runtime adapter (for Decoder & RelayTransformer)
# =============================================================================
_ENTRY_CAP = 128


@dataclass
class _SeqSegCtx:
    positions: torch.Tensor
    sample_lengths: list[int]
    padded_lengths: list[int]
    local_len: int
    sp_size: int
    hidden: int
    hist_dtype: torch.dtype
    perm: torch.Tensor | None
    inv_perm: torch.Tensor | None
    # Official TorchTitan Decoder optional attention_metadata
    attention_metadata: Any = None


def _flatten_seq_state(
    state, block_size: int, tag: torch.Tensor
) -> list[torch.Tensor]:
    if block_size <= 0:
        return [state, tag]
    hist, partial = state
    out = list(hist)
    if partial is not None:
        out.append(partial)
    out.append(tag)
    return out


def _unflatten_seq_state(
    flat: list[torch.Tensor], layers_done: int, block_size: int
):
    if block_size <= 0:
        if len(flat) != 2:
            raise RuntimeError(f"relay: expected [h, tag], got {len(flat)} tensors")
        return flat[0], flat[1]
    n_hist, has_partial = attnres_layout_after(layers_done, block_size)
    hist = tuple(flat[:n_hist])
    k = n_hist
    partial = None
    if has_partial:
        partial = flat[k]
        k += 1
    if k != len(flat) - 1:
        raise RuntimeError(
            f"relay: state has {len(flat)} tensors, layout after {layers_done} expects {k + 1}"
        )
    return (hist, partial), flat[-1]


def _slice_packed_tensor(
    t: torch.Tensor,
    padded_lengths: Sequence[int],
    sp_size: int,
    pos_indices: Sequence[int],
) -> torch.Tensor:
    """Slice packed rank-local tensor along dim 0 for selected sample positions."""
    chunks = [p // sp_size for p in padded_lengths]
    starts = [0]
    for c in chunks:
        starts.append(starts[-1] + c)
    parts = [t[starts[i] : starts[i + 1]] for i in pos_indices]
    return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]


def _segment_packed_seq(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int],
    sp_size: int,
    pos_indices: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor, list[int], list[int]]:
    """Slice packed rank-local ``(tokens, positions)`` for selected sample indices."""
    chunks = [p // sp_size for p in padded_lengths]
    starts = [0]
    for c in chunks:
        starts.append(starts[-1] + c)

    tok_parts = [tokens[starts[i] : starts[i + 1]].clone() for i in pos_indices]
    pos_parts = [positions[starts[i] : starts[i + 1]].clone() for i in pos_indices]
    seg_orig = [int(sample_lengths[i]) for i in pos_indices]
    seg_pad = [int(padded_lengths[i]) for i in pos_indices]
    return (
        torch.cat(tok_parts, dim=0) if len(tok_parts) > 1 else tok_parts[0],
        torch.cat(pos_parts, dim=0) if len(pos_parts) > 1 else pos_parts[0],
        seg_orig,
        seg_pad,
    )


def _actual_seq_route(
    route: dict,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int],
    rank: int,
    device: torch.device,
) -> tuple[list[tuple[int, int, list[int]]], dict[int, float], list[int], dict[int, int]]:
    """Reconstruct global ``(groups, cost, local_order, tokens)`` from actual lengths."""
    n = len(sample_lengths)
    if n > _ENTRY_CAP:
        raise RuntimeError(f"relay: {n} packed samples exceeds cap {_ENTRY_CAP}")
    row = torch.zeros(1 + 2 * _ENTRY_CAP, dtype=torch.int64, device=device)
    row[0] = n
    if n:
        vals = [x for pair in zip(sample_lengths, padded_lengths) for x in pair]
        row[1 : 1 + 2 * n] = torch.tensor(vals, dtype=torch.int64, device=device)
    world = dist.get_world_size()
    rows_flat = torch.empty(world * row.numel(), dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(rows_flat, row)
    rows = rows_flat.view(world, -1).tolist()

    groups: list[tuple[int, int, list[int]]] = []
    orig_by_sid: dict[int, int] = {}
    local_order: list[int] = []
    for r0, sp, _ in route["groups"]:
        ref = rows[r0]
        bad = [r for r in range(r0, r0 + sp) if rows[r] != ref]
        if bad:
            raise RuntimeError(
                f"relay: SP group at rank {r0} has mismatched lengths on ranks {bad}"
            )
        ids: list[int] = []
        for j in range(ref[0]):
            orig_l = int(ref[1 + 2 * j])
            sid = len(orig_by_sid)
            orig_by_sid[sid] = orig_l
            ids.append(sid)
        groups.append((r0, sp, ids))
        if r0 <= rank < r0 + sp:
            local_order = list(ids)

    sids = sorted(orig_by_sid)
    lens_list = [orig_by_sid[s] for s in sids]
    ql = parse_cost_ql(RUNTIME.cost_ql)
    if ql is not None:
        w = [ql[0] * float(L) ** 2 + ql[1] * float(L) for L in lens_list]
    else:
        cm = route.get("cost_model") or {}
        w = compute_per_sample_weight(
            lens_list,
            cost_model_type=cm.get("type", "quadratic"),
            q=float(cm.get("q", 1.0e-5)),
            l=float(cm.get("l", 1.0)),
        )
    cost = {s: float(x) for s, x in zip(sids, w)}
    return groups, cost, local_order, orig_by_sid


def _exchange_seq_raw_inputs(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int],
    sp_size: int,
    pos_of: dict[int, int],
    sched,
    groups,
    owner,
    device: torch.device,
) -> dict[int, tuple[torch.Tensor, torch.Tensor, list[int], list[int]]]:
    """Two-round P2P exchange of moving samples' raw ``(tokens, positions, lengths)``."""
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

    own_seg = {
        sid: _segment_packed_seq(
            tokens, positions, sample_lengths, padded_lengths, sp_size, [pos_of[sid]]
        )
        for sid in dests
    }

    # Round 1: 4-int64 header [orig_len, pad_len, local_len, tok_dtype_is_int32]
    hdr_out = {
        sid: torch.tensor(
            [seg[2][0], seg[3][0], int(seg[0].numel()), int(seg[0].dtype == torch.int32)],
            dtype=torch.int64,
            device=device,
        )
        for sid, seg in own_seg.items()
    }
    hdr_in = {
        sid: torch.empty(4, dtype=torch.int64, device=device) for sid in srcs
    }
    ops = []
    for sid in sorted(dests):
        for dst in dests[sid]:
            ops.append(dist.P2POp(dist.isend, hdr_out[sid], dst, group=COMM.group))
    for sid in sorted(srcs):
        ops.append(dist.P2POp(dist.irecv, hdr_in[sid], srcs[sid], group=COMM.group))
    for w in _batch(ops, ("rawx_hdr", -1)):
        w.wait()

    # Round 2: packed [tokens, positions]
    ops, bufs, keep = [], {}, []
    for sid in sorted(dests):
        seg_tok, seg_pos, _, _ = own_seg[sid]
        buf = pack_flat([seg_tok, seg_pos])
        assert buf is not None
        keep.append(buf)
        for dst in dests[sid]:
            ops.append(dist.P2POp(dist.isend, buf, dst, group=COMM.group))

    meta_in = {}
    for sid in sorted(srcs):
        orig_l, pad_l, local_l, is_i32 = [int(x) for x in hdr_in[sid].tolist()]
        tok_dt = torch.int32 if is_i32 else torch.int64
        specs = [((local_l,), tok_dt), ((local_l,), positions.dtype)]
        meta_in[sid] = (orig_l, pad_l, specs)
        bufs[sid] = torch.empty(flat_nbytes(specs), dtype=torch.uint8, device=device)
        ops.append(dist.P2POp(dist.irecv, bufs[sid], srcs[sid], group=COMM.group))
    for w in _batch(ops, ("rawx_data", -1)):
        w.wait()

    out = {}
    for sid in srcs:
        orig_l, pad_l, specs = meta_in[sid]
        seg_tok, seg_pos = unpack_flat(bufs[sid], specs)
        out[sid] = (seg_tok, seg_pos, [orig_l], [pad_l])
    return out


def _reassemble_seq_outputs(
    outs: dict[int, torch.Tensor],
    seg_samples: dict[int, list[int]],
    local_order: list[int],
    padded_lengths: Sequence[int],
    sp_size: int,
) -> torch.Tensor:
    """Concatenate per-segment outputs back into the group's packed sample order."""
    pieces: dict[int, torch.Tensor] = {}
    for segid, tensor in outs.items():
        sids = seg_samples[segid]
        off = 0
        for s in sids:
            chunk = padded_lengths[local_order.index(s)] // sp_size
            pieces[s] = tensor[off : off + chunk]
            off += chunk
    return torch.cat([pieces[s] for s in local_order], dim=0)


def _relay_transformer_forward(
    self,
    tokens: torch.Tensor,
    positions: torch.Tensor,
    *,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int] | None = None,
    sp_size: int = 1,
    relay_route: dict | None = None,
) -> torch.Tensor:
    """Bound forward replacement for ``RelayTransformer`` installed by :func:`install_relay`."""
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
        return self._relay_orig_forward(
            tokens,
            positions,
            sample_lengths=sample_lengths,
            padded_lengths=padded_lengths,
            sp_size=sp_size,
        )

    device = tokens.device
    rt.use_cuda_events = device.type == "cuda"
    rank = dist.get_rank()
    n_layers = self._relay_n_layers
    total = self._relay_num_layers
    n_plan = rt.plan_n or n_layers
    block_size = getattr(self.config, "attnres_block_size", 0)
    hidden = self.config.dim

    if rt.raw_provider is None:
        groups, cost, local_order, tok_counts = _actual_seq_route(
            rt.route, sample_lengths, padded_lengths, rank, device
        )
    else:
        groups = rt.route["groups"]
        cost = rt.route["cost"]
        local_order = rt.route["local_order"]
        tok_counts = dict(rt.route.get("tokens", {}))

    sel = rt.sel and rt.mode in ("relaym", "notransfer")
    cfg_sel = sel_config(rt.sel_cfg) if sel else None
    key = (
        rt.route["key"],
        rt.mode,
        rt.policy,
        n_plan,
        total,
        rt.topo,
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
                block_size,
                hidden,
                cfg_sel,
                topo=rt.topo,
                allow_swap=not rt.no_swap,
                ranks_per_node=rt.ranks_per_node,
            )
            n_plan = win or n_plan
            owner, split = owner_table(cuts, groups, n_plan, total, rt.mode), ()
            choice = (
                f" sel={'w%d' % win if win else 'static'} "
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
            )
        sched = (
            build_rank_schedule(groups, owner, rank, n_plan, rt.policy, split)
            if win != 0
            else None
        )
        rt.plan_cache = {key: (cuts, owner, sched)}
        if rank == 0 and rt.raw_provider is None and rt.log_plan:
            st_plan = plan_stats(groups, cost, owner)
            print(
                f"[relay] key={rt.route['key']} mode={rt.mode} policy={rt.policy} "
                f"bwd={rt.bwd} xfer={rt.xfer} N={n_plan} groups={len(groups)} "
                f"moving={st_plan['moving']} offhome={st_plan['offhome_frac']:.4f} "
                f"pred_delta={st_plan['delta_before']:.4f}->{st_plan['delta_after']:.4f}"
                + (" inc_hist" if rt.inc_hist else "")
                + choice,
                flush=True,
            )

    cuts, owner, sched = rt.plan_cache[key]
    if sched is None:
        return self._relay_orig_forward(
            tokens,
            positions,
            sample_lengths=sample_lengths,
            padded_lengths=padded_lengths,
            sp_size=sp_size,
        )

    COMM.no_transfer = rt.mode == "notransfer"
    COMM.xfer_dtype = rt.xfer
    if COMM.group is None:
        raise RuntimeError("relay: P2P group not initialized (call install_relay first)")

    pos_of = {sid: i for i, sid in enumerate(local_order)}
    seg_samples: dict[int, list[int]] = {}
    if sched.stationary:
        seg_samples[S0] = sched.stationary
    for sid in sched.moving_home:
        seg_samples[sid] = [sid]
    home_segs = list(seg_samples)

    raw: dict[int, tuple[torch.Tensor, torch.Tensor, list[int], list[int]]] = {}
    for segid, sids in seg_samples.items():
        raw[segid] = _segment_packed_seq(
            tokens,
            positions,
            sample_lengths,
            padded_lengths,
            sp_size,
            [pos_of[s] for s in sids],
        )
    if rt.raw_provider is not None:
        for sid in sched.incoming:
            raw[sid] = rt.raw_provider(sid)
    else:
        raw.update(
            _exchange_seq_raw_inputs(
                tokens,
                positions,
                sample_lengths,
                padded_lengths,
                sp_size,
                pos_of,
                sched,
                groups,
                owner,
                device,
            )
        )

    # Run tok_embeddings ONCE across all home tokens so every rank executes
    # the exact same number of FSDP2 all-gathers regardless of len(home_segs).
    h_all_in = self.tok_embeddings(tokens)
    emb_dtype = h_all_in.dtype

    # Build per-segment contexts and initial hidden states.
    ctxs: dict[int, _SeqSegCtx] = {}
    init: dict[int, list[torch.Tensor]] = {}
    seg_order = (
        list(sched.incoming)
        + list(sched.moving_home)
        + ([S0] if sched.stationary else [])
    )
    for segid in seg_order:
        seg_tok, seg_pos, seg_orig, seg_pad = raw[segid]
        perm, inv_perm = _build_ulysses_sample_permutations(seg_pad, sp_size, device)
        if segid in home_segs:
            h0 = _slice_packed_tensor(
                h_all_in, padded_lengths, sp_size, [pos_of[s] for s in seg_samples[segid]]
            )
            tag0 = torch.full(
                (), float((segid + 1) * 1000), dtype=torch.float64, device=device
            )
            state0: Any = ((h0,), None) if block_size > 0 else h0
            init[segid] = _flatten_seq_state(state0, block_size, tag0)
        ctxs[segid] = _SeqSegCtx(
            positions=seg_pos,
            sample_lengths=seg_orig,
            padded_lengths=seg_pad,
            local_len=int(seg_tok.numel()),
            sp_size=sp_size,
            hidden=hidden,
            hist_dtype=emb_dtype,
            perm=perm,
            inv_perm=inv_perm,
        )

    def compute_fn(l: int, segid: int, flat: list[torch.Tensor], ctx: _SeqSegCtx, block):
        state, tag = _unflatten_seq_state(flat, l, block_size)
        if segid == S0:
            out = block(
                state,
                ctx.positions,
                ctx.sample_lengths,
                ctx.padded_lengths,
                sp_size=ctx.sp_size,
                perm=ctx.perm,
                inv_perm=ctx.inv_perm,
            )
        else:
            with no_block_caches():
                out = block(
                    state,
                    ctx.positions,
                    ctx.sample_lengths,
                    ctx.padded_lengths,
                    sp_size=ctx.sp_size,
                    perm=ctx.perm,
                    inv_perm=ctx.inv_perm,
                )
        return _flatten_seq_state(out, block_size, tag + 1)

    def spec_fn(segid: int, layer_done: int):
        ctx = ctxs[segid]
        n_hist, has_partial = attnres_layout_after(layer_done + 1, block_size)
        specs = [((ctx.local_len, ctx.hidden), ctx.hist_dtype)] * n_hist
        if has_partial:
            specs.append(((ctx.local_len, ctx.hidden), torch.float32))
        specs.append(((), torch.float64))
        return specs

    def anchor_index_fn(flat: list[torch.Tensor]) -> int:
        for i in range(len(flat) - 2, -1, -1):
            if isinstance(flat[i], torch.Tensor) and flat[i].requires_grad:
                return i
        return 0

    def hist_fn(segid: int, layer_done: int) -> list[int]:
        del segid
        n_hist, _ = attnres_layout_after(layer_done + 1, block_size)
        return [n_hist]

    _engine.STEP = StepState(
        sched=sched,
        compute_fn=compute_fn,
        spec_fn=spec_fn,
        anchor_index_fn=anchor_index_fn,
        ctxs=ctxs,
        policy=rt.policy,
        device=device,
        timing=rt.timing,
        owner=owner,
        hist_fn=hist_fn if block_size > 0 else None,
    )
    COMM.bytes_sent = 0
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

    # Reassemble home segments BEFORE final_attnres / norm / lm_head so every
    # rank invokes those FSDP2-wrapped modules exactly once.
    tags: dict[int, torch.Tensor] = {}
    if block_size > 0:
        n_hist, has_partial = attnres_layout_after(total, block_size)
        hist_segs: list[dict[int, torch.Tensor]] = [{} for _ in range(n_hist)]
        part_segs: dict[int, torch.Tensor] = {}
        for segid in home_segs:
            (h_tuple, p_t), tag = _unflatten_seq_state(held[segid], total, block_size)
            tags[segid] = tag
            for hi in range(n_hist):
                hist_segs[hi][segid] = h_tuple[hi]
            if has_partial and p_t is not None:
                part_segs[segid] = p_t
        hist_all = tuple(
            _reassemble_seq_outputs(
                hist_segs[hi], seg_samples, local_order, padded_lengths, sp_size
            )
            for hi in range(n_hist)
        )
        part_all = (
            _reassemble_seq_outputs(
                part_segs, seg_samples, local_order, padded_lengths, sp_size
            )
            if has_partial
            else None
        )
        h_final_all = self.final_attnres(hist_all, part_all)
    else:
        h_segs: dict[int, torch.Tensor] = {}
        for segid in home_segs:
            h_seg, tag = _unflatten_seq_state(held[segid], total, 0)
            tags[segid] = tag
            h_segs[segid] = h_seg
        h_final_all = _reassemble_seq_outputs(
            h_segs, seg_samples, local_order, padded_lengths, sp_size
        )

    h_final_all = h_final_all + token.to(h_final_all.dtype) * 0
    logits_all = self.lm_head(self.norm(h_final_all))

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
    return logits_all


def _relay_official_decoder_forward(
    self,
    tokens: torch.Tensor,
    positions: torch.Tensor | None = None,
    attention_metadata=None,
    *,
    padding_mask: torch.Tensor | None = None,
    aux_loss_denominators: torch.Tensor | None = None,
    sample_lengths: Sequence[int] | None = None,
    padded_lengths: Sequence[int] | None = None,
    sp_size: int = 1,
    relay_route: dict | None = None,
):
    """Bound forward replacement for official TorchTitan ``Decoder`` subclasses."""
    rt = RUNTIME
    drain_backward_sends()
    COMM.p2p_step += 1
    _arm_hang_dump()

    if relay_route is not None:
        rt.route = relay_route
        if rt.mode_lock is not None:
            rt.mode = rt.mode_lock

    if (
        rt.route is None
        or rt.mode == "static"
        or sample_lengths is None
        or positions is None
    ):
        return self._relay_orig_forward(
            tokens,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )

    if padded_lengths is None:
        padded_lengths = list(sample_lengths)

    device = tokens.device
    rt.use_cuda_events = device.type == "cuda"
    rank = dist.get_rank()
    n_layers = self._relay_n_layers
    total = self._relay_num_layers
    n_plan = rt.plan_n or n_layers
    hidden = self.config.dim

    groups, cost, local_order, tok_counts = _actual_seq_route(
        rt.route, sample_lengths, padded_lengths, rank, device
    )
    sel = rt.sel and rt.mode in ("relaym", "notransfer")
    cfg_sel = sel_config(rt.sel_cfg) if sel else None
    key = (
        rt.route["key"],
        rt.mode,
        rt.policy,
        n_plan,
        total,
        rt.topo,
        rt.no_swap,
        tuple(sorted(cfg_sel.items())) if cfg_sel is not None else None,
        tuple(map(tuple, (g[2] for g in groups))),
    )
    if key not in rt.plan_cache:
        win = None
        if sel and cfg_sel is not None:
            win, cuts, _scores = choose_plan(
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
            )
            n_plan = win or n_plan
            owner, split = owner_table(cuts, groups, n_plan, total, rt.mode), ()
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
            )
        sched = (
            build_rank_schedule(groups, owner, rank, n_plan, rt.policy, split)
            if win != 0
            else None
        )
        rt.plan_cache = {key: (cuts, owner, sched)}

    cuts, owner, sched = rt.plan_cache[key]
    if sched is None:
        return self._relay_orig_forward(
            tokens,
            positions,
            attention_metadata,
            padding_mask=padding_mask,
            aux_loss_denominators=aux_loss_denominators,
        )

    COMM.no_transfer = rt.mode == "notransfer"
    COMM.xfer_dtype = rt.xfer
    if COMM.group is None:
        raise RuntimeError("relay: P2P group not initialized")

    pos_of = {sid: i for i, sid in enumerate(local_order)}
    seg_samples: dict[int, list[int]] = {}
    if sched.stationary:
        seg_samples[S0] = sched.stationary
    for sid in sched.moving_home:
        seg_samples[sid] = [sid]
    home_segs = list(seg_samples)

    raw = {
        segid: _segment_packed_seq(
            tokens, positions, sample_lengths, padded_lengths, sp_size, [pos_of[s] for s in sids]
        )
        for segid, sids in seg_samples.items()
    }
    raw.update(
        _exchange_seq_raw_inputs(
            tokens, positions, sample_lengths, padded_lengths, sp_size, pos_of, sched, groups, owner, device
        )
    )

    # Run tok_embeddings ONCE across all home tokens (FSDP2 collective-safe).
    h_all_in = self.tok_embeddings(tokens)
    emb_dtype = h_all_in.dtype

    ctxs: dict[int, _SeqSegCtx] = {}
    init: dict[int, list[torch.Tensor]] = {}
    seg_order = (
        list(sched.incoming)
        + list(sched.moving_home)
        + ([S0] if sched.stationary else [])
    )
    for segid in seg_order:
        seg_tok, seg_pos, seg_orig, seg_pad = raw[segid]
        # Build official Decoder per-segment attention metadata from global positions
        full_pos = torch.cat(
            [torch.arange(L, dtype=seg_pos.dtype, device=device) for L in seg_pad], dim=0
        )
        seg_attn_meta = self._get_attention_metadata(
            positions=full_pos, padding_mask=None, max_num_documents=None
        )
        if segid in home_segs:
            h0 = _slice_packed_tensor(
                h_all_in, padded_lengths, sp_size, [pos_of[s] for s in seg_samples[segid]]
            )
            tag0 = torch.full((), float((segid + 1) * 1000), dtype=torch.float64, device=device)
            init[segid] = [h0, tag0]
        ctxs[segid] = _SeqSegCtx(
            positions=seg_pos,
            sample_lengths=seg_orig,
            padded_lengths=seg_pad,
            local_len=int(seg_tok.numel()),
            sp_size=sp_size,
            hidden=hidden,
            hist_dtype=emb_dtype,
            perm=None,
            inv_perm=None,
            attention_metadata=seg_attn_meta,
        )

    aux_denom = None if aux_loss_denominators is None else aux_loss_denominators[0]

    def compute_fn(l: int, segid: int, flat: list[torch.Tensor], ctx: _SeqSegCtx, block):
        del l
        h, tag = flat[0], flat[1]
        layer_meta = (
            None
            if ctx.attention_metadata is None
            else ctx.attention_metadata.get(type(block.attention.inner_attention))
        )
        if segid == S0:
            h_out = block(
                h, layer_meta, ctx.positions, padding_mask=None, aux_loss_denominator=aux_denom
            )
        else:
            with no_block_caches():
                h_out = block(
                    h, layer_meta, ctx.positions, padding_mask=None, aux_loss_denominator=aux_denom
                )
        return [h_out, tag + 1]

    def spec_fn(segid: int, layer_done: int):
        del layer_done
        ctx = ctxs[segid]
        return [((ctx.local_len, ctx.hidden), ctx.hist_dtype), ((), torch.float64)]

    def anchor_index_fn(flat: list[torch.Tensor]) -> int:
        return 0

    _engine.STEP = StepState(
        sched=sched,
        compute_fn=compute_fn,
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
    COMM.stall_events = []
    token = torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)
    held = dict(init)

    with active_sp_context(sp_size):
        for unit in iter_relay_units(self):
            held, token = unit(_relay_held=held, _relay_token=token)

    if token.requires_grad and (COMM.pre or COMM.early):
        token.register_hook(lambda g: (_flush_early(), g)[1])
    if token.requires_grad and V6.order:
        token.register_hook(lambda g: (_v6_flush(), g)[1])

    # Reassemble home segments BEFORE norm / lm_head so every rank calls them once.
    h_segs: dict[int, torch.Tensor] = {}
    tags: dict[int, torch.Tensor] = {}
    for segid in home_segs:
        h_segs[segid] = held[segid][0]
        tags[segid] = held[segid][1]
    h_final_all = _reassemble_seq_outputs(
        h_segs, seg_samples, local_order, padded_lengths, sp_size
    )
    h_final_all = h_final_all + token.to(h_final_all.dtype) * 0
    h_final_all = self._pre_lm_head_norm_and_gather(h_final_all)
    out_all = (
        h_final_all
        if getattr(self, "_skip_lm_head", False)
        else self.lm_head(h_final_all)
    )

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
    return out_all


def install_relay(
    model: nn.Module,
    n_layers: int | None = None,
    config: RelayConfig | None = None,
) -> nn.Module:
    """Install Layer Relay onto either ``RelayTransformer`` or an official ``Decoder``.

    1. Regroups ``model.layers`` into ``RelayUnit`` modules of ``n_layers`` blocks.
    2. Binds the relay forward method (preserving original forward for static mode).
    3. Creates the dedicated P2P relay communicator with eager all-pair warm-up.
    """
    cfg = config or RelayConfig()
    unit_layers = int(n_layers if n_layers is not None else cfg.n_layers)
    RUNTIME.apply_config(cfg)

    if not hasattr(model, "_relay_n_layers"):
        regroup_layers_for_relay(model, unit_layers)
        model._relay_orig_forward = model.forward
        if isinstance(model, RelayTransformer):
            model.forward = types.MethodType(_relay_transformer_forward, model)
        else:
            model.forward = types.MethodType(_relay_official_decoder_forward, model)

    setup_diagnostics(cfg)
    make_relay_groups(nccl_ctas=cfg.nccl_ctas)
    return model


# =============================================================================
# Loss helper matching exact Hot-Switch + FSDP2 gradient scaling
# =============================================================================
def compute_hot_switch_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    fsdp_averages_grads: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact token-averaged cross-entropy loss invariant to dynamic SP sizes.

    Because each SP rank holds a disjoint shard of the group's tokens (padded
    positions have ``labels == ignore_index``), summing valid token losses across
    all ranks yields the exact global token loss sum without double counting.

    Returns ``(backward_loss, global_mean_loss)`` where:
    - ``global_mean_loss`` is the exact global average cross-entropy per valid token.
    - ``backward_loss`` is scaled so that after FSDP/DP gradient reduction
      (``AVG`` when ``fsdp_averages_grads=True``, ``SUM`` when False), every
      parameter receives the exact gradient of ``global_mean_loss`` regardless of
      how Hot-Switch partitioned samples across SP groups.
    """
    valid = labels != ignore_index
    local_valid = valid.sum().to(torch.float64)
    local_sum = F.cross_entropy(
        logits.float(),
        labels,
        ignore_index=ignore_index,
        reduction="sum",
    )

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
