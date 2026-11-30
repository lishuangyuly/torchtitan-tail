# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standard-PyTorch dynamic Ulysses Sequence Parallel primitives for Hot-Switch.

Zero proprietary kernel dependencies: uses standard ``dist.all_to_all_single``
and PyTorch SDPA / ``varlen_attn`` so experiments run identically across
CUDA/NCCL and CPU/Gloo.

Core pieces:
- ``all_to_all_seq_to_head`` / ``all_to_all_head_to_seq``: differentiable
  Ulysses all-to-all switching ``[T/sp, H, D] <-> [T, H/sp, D]`` on the active
  Hot-Switch SP group (no-op when ``sp_size == 1``).
- ``shard_packed_samples`` / ``gather_packed_samples``: sample-balanced
  sharding of variable-length packed sequences across an SP group (padding
  each sample up to a multiple of ``sp_size`` so every rank receives exact
  equal shard sizes and Ulysses all-to-all reconstructs each sample cleanly).
- ``HotSwitchUlyssesVarlenAttention``: packed multi-document attention that
  dynamically routes through the active Hot-Switch SP group.
- ``make_official_hot_switch_ulysses_inner_attention``: optional adapter class
  compatible with official TorchTitan's ``VarlenInnerAttention`` / ``GQAttention``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import ProcessGroup

from .sp_groups import get_active_sp_group, get_active_sp_size


# =============================================================================
# Differentiable Ulysses All-to-All on [T, H, D]
# =============================================================================
def _a2a_scatter_gather(
    x: torch.Tensor,
    scatter_dim: int,
    gather_dim: int,
    group: ProcessGroup,
) -> torch.Tensor:
    """Exchange ``scatter_dim`` and ``gather_dim`` across ``group`` via all_to_all_single."""
    sp_size = dist.get_world_size(group)
    if sp_size <= 1:
        return x
    # x shape: [T_in, H_in, D]
    assert x.ndim == 3, f"expected 3D [T, H, D] tensor, got {tuple(x.shape)}"
    T, H, D = x.shape
    if scatter_dim == 1 and gather_dim == 0:
        # [T_local, H, D] -> [sp, T_local, H/sp, D] -> all_to_all -> [sp, T_local, H/sp, D] -> [T_full, H/sp, D]
        assert H % sp_size == 0, f"H={H} not divisible by sp_size={sp_size}"
        h_local = H // sp_size
        send_buf = (
            x.view(T, sp_size, h_local, D)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        return recv_buf.reshape(sp_size * T, h_local, D)
    elif scatter_dim == 0 and gather_dim == 1:
        # [T_full, H_local, D] -> [sp, T_local, H_local, D] -> all_to_all -> [sp, T_local, H_local, D] -> [T_local, H, D]
        assert T % sp_size == 0, f"T={T} not divisible by sp_size={sp_size}"
        t_local = T // sp_size
        send_buf = x.view(sp_size, t_local, H, D).contiguous()
        recv_buf = torch.empty_like(send_buf)
        dist.all_to_all_single(recv_buf, send_buf, group=group)
        return (
            recv_buf.permute(1, 0, 2, 3)
            .contiguous()
            .view(t_local, sp_size * H, D)
        )
    raise ValueError(
        f"Unsupported (scatter_dim, gather_dim)=({scatter_dim}, {gather_dim})"
    )


class _UlyssesAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scatter_dim: int, gather_dim: int, group: ProcessGroup):
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.group = group
        return _a2a_scatter_gather(x, scatter_dim, gather_dim, group)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_in = _a2a_scatter_gather(
            grad_output.contiguous(), ctx.gather_dim, ctx.scatter_dim, ctx.group
        )
        return grad_in, None, None, None


def all_to_all_seq_to_head(
    x_THD: torch.Tensor, group: ProcessGroup | None
) -> torch.Tensor:
    """``[T/sp, H, D] -> [T, H/sp, D]`` (no-op when ``group is None``)."""
    if group is None or dist.get_world_size(group) <= 1:
        return x_THD
    return _UlyssesAllToAll.apply(x_THD, 1, 0, group)


def all_to_all_head_to_seq(
    x_THD: torch.Tensor, group: ProcessGroup | None
) -> torch.Tensor:
    """``[T, H/sp, D] -> [T/sp, H, D]`` (no-op when ``group is None``)."""
    if group is None or dist.get_world_size(group) <= 1:
        return x_THD
    return _UlyssesAllToAll.apply(x_THD, 0, 1, group)


# =============================================================================
# Packed sample sharding across an SP group
# =============================================================================
@dataclass(frozen=True)
class PackedSPBatch:
    """Rank-local packed sequence tensors for one SP group (``sp_size >= 1``).

    Every sample ``i`` with original length ``L_i`` is right-padded to
    ``padded_L_i = ceil(L_i / sp_size) * sp_size`` so that each rank in the SP
    group owns a contiguous slice of length ``padded_L_i // sp_size`` per
    sample.  When Ulysses all-to-all gathers the sequence dimension across ranks,
    the tokens of each sample are reconstructed cleanly in order via
    ``gather_perm`` / ``scatter_perm`` (only needed when ``num_samples > 1``
    and ``sp_size > 1``).
    """

    tokens: torch.Tensor  # [T_local]
    labels: torch.Tensor  # [T_local]
    positions: torch.Tensor  # [T_local]
    valid_mask: torch.Tensor  # [T_local] bool (False on SP padding tokens)
    sample_lengths: list[int]  # original unpadded length per sample
    padded_lengths: list[int]  # padded length per sample (multiple of sp_size)
    sp_size: int
    sp_rank: int


def shard_packed_samples(
    samples_tokens: Sequence[torch.Tensor],
    samples_labels: Sequence[torch.Tensor],
    *,
    sp_size: int,
    sp_rank: int,
    pad_token_id: int = 0,
    ignore_index: int = -100,
) -> PackedSPBatch:
    """Shard a list of variable-length 1D samples across ``sp_size`` ranks.

    For each sample ``s`` of length ``L``:
    - Pad to ``P = ceil(L / sp_size) * sp_size`` (with ``valid_mask=False`` and
      ``labels=ignore_index`` on padded positions).
    - Rank ``sp_rank`` receives the contiguous chunk
      ``[sp_rank * (P // sp_size) : (sp_rank + 1) * (P // sp_size)]``.
    """
    assert sp_size >= 1
    assert 0 <= sp_rank < sp_size
    assert len(samples_tokens) == len(samples_labels)
    assert len(samples_tokens) > 0, "Cannot shard an empty sample list"

    device = samples_tokens[0].device
    local_toks = []
    local_lbls = []
    local_pos = []
    local_valid = []
    orig_lens: list[int] = []
    padded_lens: list[int] = []

    for tok, lbl in zip(samples_tokens, samples_labels):
        L = int(tok.numel())
        P = ((L + sp_size - 1) // sp_size) * sp_size
        orig_lens.append(L)
        padded_lens.append(P)
        chunk = P // sp_size

        if P > L:
            pad_n = P - L
            tok_p = torch.cat(
                [tok, torch.full((pad_n,), pad_token_id, dtype=tok.dtype, device=device)]
            )
            lbl_p = torch.cat(
                [lbl, torch.full((pad_n,), ignore_index, dtype=lbl.dtype, device=device)]
            )
            pos_p = torch.cat(
                [
                    torch.arange(L, dtype=torch.long, device=device),
                    torch.zeros(pad_n, dtype=torch.long, device=device),
                ]
            )
            val_p = torch.cat(
                [
                    torch.ones(L, dtype=torch.bool, device=device),
                    torch.zeros(pad_n, dtype=torch.bool, device=device),
                ]
            )
        else:
            tok_p = tok
            lbl_p = lbl
            pos_p = torch.arange(L, dtype=torch.long, device=device)
            val_p = torch.ones(L, dtype=torch.bool, device=device)

        start = sp_rank * chunk
        end = start + chunk
        local_toks.append(tok_p[start:end])
        local_lbls.append(lbl_p[start:end])
        local_pos.append(pos_p[start:end])
        local_valid.append(val_p[start:end])

    return PackedSPBatch(
        tokens=torch.cat(local_toks, dim=0),
        labels=torch.cat(local_lbls, dim=0),
        positions=torch.cat(local_pos, dim=0),
        valid_mask=torch.cat(local_valid, dim=0),
        sample_lengths=orig_lens,
        padded_lengths=padded_lens,
        sp_size=sp_size,
        sp_rank=sp_rank,
    )


def _build_ulysses_sample_permutations(
    padded_lengths: Sequence[int],
    sp_size: int,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Permutations between rank-major ``[sp, local_pack]`` and sample-major ``[full_pack]``.

    When ``sp_size == 1`` or ``len(padded_lengths) == 1``, the rank-major order
    produced by ``all_to_all_seq_to_head`` is already sample-major contiguous,
    so ``(None, None)`` is returned (zero extra index_select).
    """
    if sp_size <= 1 or len(padded_lengths) <= 1:
        return None, None

    chunk_lens = [p // sp_size for p in padded_lengths]
    local_total = sum(chunk_lens)
    local_offsets = [0]
    for c in chunk_lens:
        local_offsets.append(local_offsets[-1] + c)

    # Index into rank-major flat buffer [sp_rank * local_total + local_off + t]
    # in sample-major order: for each sample s, for each sp_rank r, tokens [0..c_s).
    to_sample_major: list[int] = []
    for s, c in enumerate(chunk_lens):
        off = local_offsets[s]
        for r in range(sp_size):
            base = r * local_total + off
            to_sample_major.extend(range(base, base + c))

    perm = torch.tensor(to_sample_major, dtype=torch.long, device=device)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel(), dtype=torch.long, device=device)
    return perm, inv_perm


# =============================================================================
# Packed variable-length attention with dynamic Hot-Switch Ulysses SP
# =============================================================================
_FA_VARLEN_FN = None
_FA_VARLEN_PROBED = False
_TORCH_VARLEN_FN = None
_TORCH_VARLEN_PROBED = False


def _get_flash_attn_varlen_fn():
    """Lazily probe open-source FlashAttention-3 / FlashAttention-2 varlen kernel."""
    global _FA_VARLEN_FN, _FA_VARLEN_PROBED
    if _FA_VARLEN_PROBED:
        return _FA_VARLEN_FN
    _FA_VARLEN_PROBED = True
    for mod_name in ("flash_attn_interface", "flash_attn"):
        try:
            mod = __import__(mod_name, fromlist=["flash_attn_varlen_func"])
            fn = getattr(mod, "flash_attn_varlen_func", None)
            if fn is not None:
                _FA_VARLEN_FN = fn
                return _FA_VARLEN_FN
        except Exception:
            continue
    return None


def _get_torch_varlen_attn_fn():
    """Lazily probe PyTorch native ``torch.nn.attention.varlen.varlen_attn``."""
    global _TORCH_VARLEN_FN, _TORCH_VARLEN_PROBED
    if _TORCH_VARLEN_PROBED:
        return _TORCH_VARLEN_FN
    _TORCH_VARLEN_PROBED = True
    try:
        from torch.nn.attention.varlen import varlen_attn

        _TORCH_VARLEN_FN = varlen_attn
    except Exception:
        _TORCH_VARLEN_FN = None
    return _TORCH_VARLEN_FN


def _packed_sdpa_per_sample(
    q_THD: torch.Tensor,
    k_THD: torch.Tensor,
    v_THD: torch.Tensor,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int],
    *,
    is_causal: bool = True,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact packed multi-document SDPA over ``[T_full, H, D]`` (works on CPU & CUDA).

    Runs each sample's valid ``[0 : orig_len]`` prefix independently via
    ``F.scaled_dot_product_attention`` (enabling FlashAttention/Math/CuDNN on
    CUDA and exact math on CPU), zeroing any tail SP-padding positions so
    padding tokens never contaminate valid tokens or gradients.
    """
    H = q_THD.shape[1]
    H_kv = k_THD.shape[1]
    if H != H_kv:
        assert H % H_kv == 0
        rep = H // H_kv
        k_THD = k_THD.repeat_interleave(rep, dim=1)
        v_THD = v_THD.repeat_interleave(rep, dim=1)

    outs: list[torch.Tensor] = []
    off = 0
    for orig_l, pad_l in zip(sample_lengths, padded_lengths):
        if orig_l > 0:
            q_s = q_THD[off : off + orig_l].transpose(0, 1).unsqueeze(0)  # [1, H, L, D]
            k_s = k_THD[off : off + orig_l].transpose(0, 1).unsqueeze(0)
            v_s = v_THD[off : off + orig_l].transpose(0, 1).unsqueeze(0)
            o_s = F.scaled_dot_product_attention(
                q_s, k_s, v_s, is_causal=is_causal, scale=scale
            )
            outs.append(o_s.squeeze(0).transpose(0, 1))
        if pad_l > orig_l:
            outs.append(
                torch.zeros(
                    (pad_l - orig_l, H, v_THD.shape[2]),
                    dtype=q_THD.dtype,
                    device=q_THD.device,
                )
            )
        off += pad_l
    return torch.cat(outs, dim=0)


def _packed_varlen_kernel(
    q_THD: torch.Tensor,
    k_THD: torch.Tensor,
    v_THD: torch.Tensor,
    sample_lengths: Sequence[int],
    padded_lengths: Sequence[int],
    *,
    is_causal: bool = True,
    scale: float | None = None,
    backend: str = "auto",
) -> torch.Tensor:
    """Single-kernel packed varlen FlashAttention (FA3/FA2 or PyTorch varlen_attn) with SDPA fallback."""
    use_cuda_lowp = (
        q_THD.is_cuda
        and q_THD.dtype in (torch.bfloat16, torch.float16)
        and all(o == p for o, p in zip(sample_lengths, padded_lengths))
        and len(sample_lengths) > 0
    )
    if use_cuda_lowp and backend in ("auto", "flash_attn"):
        fa_fn = _get_flash_attn_varlen_fn()
        if fa_fn is not None:
            cu = torch.zeros(len(sample_lengths) + 1, dtype=torch.int32, device=q_THD.device)
            cu[1:] = torch.tensor(sample_lengths, dtype=torch.int32, device=q_THD.device).cumsum(0)
            max_l = max(int(x) for x in sample_lengths)
            out = fa_fn(
                q_THD.contiguous(),
                k_THD.contiguous(),
                v_THD.contiguous(),
                cu,
                cu,
                max_l,
                max_l,
                softmax_scale=scale,
                causal=is_causal,
            )
            return out[0] if isinstance(out, tuple) else out

    if use_cuda_lowp and backend in ("auto", "varlen_sdpa"):
        tv_fn = _get_torch_varlen_attn_fn()
        if tv_fn is not None:
            cu = torch.zeros(len(sample_lengths) + 1, dtype=torch.int32, device=q_THD.device)
            cu[1:] = torch.tensor(sample_lengths, dtype=torch.int32, device=q_THD.device).cumsum(0)
            max_l = max(int(x) for x in sample_lengths)
            out = tv_fn(
                q_THD.contiguous(),
                k_THD.contiguous(),
                v_THD.contiguous(),
                cu,
                cu,
                max_l,
                max_l,
                is_causal=is_causal,
                scale=scale,
            )
            return out[0] if isinstance(out, tuple) else out

    return _packed_sdpa_per_sample(
        q_THD,
        k_THD,
        v_THD,
        sample_lengths=sample_lengths,
        padded_lengths=padded_lengths,
        is_causal=is_causal,
        scale=scale,
    )


class HotSwitchUlyssesVarlenAttention(nn.Module):
    """Dynamic Hot-Switch Ulysses SP attention for packed ``[T_local, H, D]`` inputs.

    Reads the active micro-batch ``sp_size`` and ``ProcessGroup`` from
    :func:`get_active_sp_group` / ``sp_size`` argument.
    - When ``sp_size == 1``: zero collective communication.
    - When ``sp_size > 1``:
      1. Replicate KV heads if ``n_kv_heads < sp_size``.
      2. Ulysses all-to-all ``[T_local, H, D] -> [T_full, H/sp, D]``.
      3. Reorder rank-major -> sample-major (only when multiple samples packed).
      4. Packed multi-document FlashAttention varlen (FA3/FA2 / PyTorch ``varlen_attn`` / SDPA).
      5. Inverse reorder -> Ulysses all-to-all ``[T_full, H/sp, D] -> [T_local, H, D]``.
    """

    def __init__(
        self,
        *,
        is_causal: bool = True,
        scale: float | None = None,
        attn_backend: str = "auto",
    ) -> None:
        super().__init__()
        self.is_causal = is_causal
        self.scale = scale
        self.attn_backend = attn_backend

    def forward(
        self,
        q_THD: torch.Tensor,
        k_THD: torch.Tensor,
        v_THD: torch.Tensor,
        *,
        sample_lengths: Sequence[int],
        padded_lengths: Sequence[int] | None = None,
        sp_size: int | None = None,
        sp_group: ProcessGroup | None = None,
        perm: torch.Tensor | None = None,
        inv_perm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eff_sp = get_active_sp_size() if sp_size is None else int(sp_size)
        group = (
            get_active_sp_group(eff_sp) if sp_group is None and eff_sp > 1 else sp_group
        )
        if padded_lengths is None:
            padded_lengths = list(sample_lengths)

        if eff_sp > 1:
            assert group is not None, f"sp_size={eff_sp} requires an active SP ProcessGroup"
            n_kv = k_THD.shape[1]
            if n_kv < eff_sp:
                assert eff_sp % n_kv == 0, (
                    f"sp_size={eff_sp} must be divisible by n_kv_heads={n_kv}"
                )
                rep = eff_sp // n_kv
                k_THD = k_THD.repeat_interleave(rep, dim=1)
                v_THD = v_THD.repeat_interleave(rep, dim=1)
            q_full = all_to_all_seq_to_head(q_THD, group)
            k_full = all_to_all_seq_to_head(k_THD, group)
            v_full = all_to_all_seq_to_head(v_THD, group)
            if perm is None and len(padded_lengths) > 1:
                perm, inv_perm = _build_ulysses_sample_permutations(
                    padded_lengths, eff_sp, q_full.device
                )
            if perm is not None:
                q_full = q_full.index_select(0, perm)
                k_full = k_full.index_select(0, perm)
                v_full = v_full.index_select(0, perm)
        else:
            q_full, k_full, v_full = q_THD, k_THD, v_THD

        out_full = _packed_varlen_kernel(
            q_full,
            k_full,
            v_full,
            sample_lengths=sample_lengths,
            padded_lengths=padded_lengths,
            is_causal=self.is_causal,
            scale=self.scale,
            backend=self.attn_backend,
        )

        if eff_sp > 1:
            if inv_perm is not None:
                out_full = out_full.index_select(0, inv_perm)
            return all_to_all_head_to_seq(out_full, group)
        return out_full


def build_official_hot_switch_ulysses_inner_attention():
    """Return a subclass of official TorchTitan's ``VarlenInnerAttention`` that
    uses the dynamic Hot-Switch SP group instead of a static CP mesh axis.

    Imported lazily so environments without ``spmd_types`` / ``torch_remat``
    do not fail when importing the standalone relay modules.
    """
    from torchtitan.models.common.attention.attention import (
        VarlenAttentionMetadata,
        VarlenInnerAttention,
    )

    class HotSwitchUlyssesInnerAttention(VarlenInnerAttention[VarlenAttentionMetadata]):
        @dataclass(kw_only=True, slots=True)
        class Config(VarlenInnerAttention.Config):
            pass

        def forward(
            self,
            q_THK: torch.Tensor,
            k_THK: torch.Tensor,
            v_THV: torch.Tensor,
            **kwargs,
        ) -> torch.Tensor:
            sp_size = get_active_sp_size()
            if sp_size <= 1:
                return super().forward(q_THK, k_THK, v_THV, **kwargs)
            group = get_active_sp_group()
            assert group is not None
            n_kv = k_THK.shape[1]
            if n_kv < sp_size:
                rep = sp_size // n_kv
                k_THK = k_THK.repeat_interleave(rep, dim=1)
                v_THV = v_THV.repeat_interleave(rep, dim=1)
            q_full = all_to_all_seq_to_head(q_THK, group)
            k_full = all_to_all_seq_to_head(k_THK, group)
            v_full = all_to_all_seq_to_head(v_THV, group)
            out_full = super().forward(q_full, k_full, v_full, **kwargs)
            return all_to_all_head_to_seq(out_full, group)

    return HotSwitchUlyssesInnerAttention
