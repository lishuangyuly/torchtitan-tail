# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Model-agnostic Layer Relay execution engine, RelayUnit, and FSDP2 utilities.

Provides:
- ``StepState`` & ``run_unit``: runs N consecutive layers inside one FSDP2
  ``RelayUnit`` for all segments held by this rank (``S0`` + moving samples),
  including incremental history transfer (``inc_hist``) and v5/v6 backward
  integration.
- ``RelayUnit(nn.Module)``: wraps N (already AC-wrapped) blocks behind a single
  FSDP2 module so unshard/reshard/backward hooks fire once per micro-batch.
- ``set_fsdp_prefetch_depth``: explicit forward/backward FSDP2 prefetch depth.
- ``install_fsdp_zero_missing_grads_guard``: zero-fills parameters missing
  gradients before FSDP2 reduce-scatter so ranks never hang on mismatched sizes.
- ``no_block_caches`` / ``skip_block_caches``: thread-local opt-out for
  per-block single-slot caches during moving-sample relay calls.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.distributed as dist
import torch.nn as nn

from .comm import (
    COMM,
    RUNTIME,
    V6,
    _BoundaryXfer,
    _early_hook,
    _early_leaf_hook,
    _inject,
    _mark_seg,
    _trace,
    _v6_new_record,
    _v6_unit_out_hook,
    _v6_wrap_departing,
    _v6_wrap_received,
    release_unit_sends,
    wait_boundary,
)
from .planner import RankSchedule, S0

# =============================================================================
# Thread-local opt-out for per-block single-slot caches during moving calls
# =============================================================================
_TLS = threading.local()


def skip_block_caches() -> bool:
    return bool(getattr(_TLS, "skip", False))


@contextlib.contextmanager
def no_block_caches():
    prev = getattr(_TLS, "skip", False)
    _TLS.skip = True
    try:
        yield
    finally:
        _TLS.skip = prev


# =============================================================================
# Step state & incremental history helpers
# =============================================================================
@dataclass
class StepState:
    sched: RankSchedule
    compute_fn: Callable  # (layer, segid, state_list, ctx, block) -> state_list
    spec_fn: Callable  # (segid, layer_done) -> [(shape, dtype)]
    anchor_index_fn: Callable  # (state_list) -> index of freshest grad tensor
    ctxs: dict[int, Any]
    policy: str
    device: Any
    trace: list = field(default_factory=list)
    timing: bool = False
    unit_last: int = -1
    v6_waited: set = field(default_factory=set)
    # Incremental history (RUNTIME.inc_hist): owner table + hist_fn(segid, layer_done)
    # returning sizes of leading append-only history groups in the flat state.
    owner: list | None = None
    hist_fn: Callable | None = None
    inc_cache: dict = field(default_factory=dict)
    inc_prewrap: dict = field(default_factory=dict)
    # Optional co-resident packed compute:
    # (layer, segids, flats_list, ctxs_dict, block) -> list[state_list]
    compute_packed_fn: Callable | None = None


STEP: StepState | None = None


def _last_held(owner, segid: int, g: int, layer: int) -> int:
    for lp in range(layer - 1, -1, -1):
        if owner[lp][segid] == g:
            return lp
    return -1


def _inc_have(st: StepState, segid: int, g: int, layer: int):
    lp = _last_held(st.owner, segid, g, layer)
    return st.hist_fn(segid, lp) if lp >= 0 and st.hist_fn is not None else None


def _inc_select(items: list, sizes: list[int], have: list[int]) -> list:
    out, off = [], 0
    for n, h in zip(sizes, have):
        out.extend(items[off + h : off + n])
        off += n
    out.extend(items[off:])
    return out


def _inc_rebuild(cache: list, have: list[int], delta: list, sizes: list[int]):
    out, pos, coff, doff = [], [], 0, 0
    for n, h in zip(sizes, have):
        out.extend(cache[coff : coff + h])
        coff += h
        pos.extend(range(len(out), len(out) + n - h))
        out.extend(delta[doff : doff + n - h])
        doff += n - h
    pos.extend(range(len(out), len(out) + len(delta) - doff))
    out.extend(delta[doff:])
    return out, pos


def _recv_segs(sch: RankSchedule, l: int) -> set[int]:
    return {s for s, _ in sch.recvs[l]} if 0 <= l < len(sch.recvs) else set()


# =============================================================================
# Core unit execution loop
# =============================================================================
def run_unit(unit: "RelayUnit", held: dict[int, list], token: torch.Tensor):
    """Run layers ``[unit.first_layer, unit.first_layer + N)`` for all held segments."""
    st = STEP
    assert st is not None, "relay STEP state not initialized"
    sch = st.sched
    first = unit.first_layer
    nblk = len(unit.blocks)
    st.unit_last = first + nblk - 1
    held = dict(held)
    v6 = RUNTIME.bwd == "v6"
    inc = RUNTIME.inc_hist and st.hist_fn is not None and st.owner is not None

    for l in range(first, first + nblk):
        block = unit.blocks[l - first]
        order = sch.compute[l]
        post_seg = sch.post_after[l]
        sends = sch.sends[l]
        recvs = sch.recvs[l]
        has_ops = bool(sends or recvs)
        out_segs = {s for s, _ in sends}
        posted = False

        def post() -> None:
            nonlocal token, posted
            posted = True
            if not has_ops:
                return
            _inject("fwd_post")
            if v6:
                anchor_seg = anchor = None
                for segid in out_segs:
                    if (l, segid) not in st.v6_waited:
                        _v6_wrap_departing(
                            l, held, segid, st.inc_prewrap if inc else None
                        )
                        st.v6_waited.add((l, segid))
            else:
                anchor_seg = next(
                    (s for s in ([S0] + order) if s in held and s not in out_segs),
                    None,
                )
                anchor = None
            idx = 0
            if anchor_seg is not None:
                idx = st.anchor_index_fn(held[anchor_seg])
                anchor = held[anchor_seg][idx]

            send_tensors, send_meta = [], []
            by_dst: dict[int, list[int]] = {}
            for segid, dst in sends:
                by_dst.setdefault(dst, []).append(segid)
            for dst in sorted(by_dst):
                specs = []
                for segid in by_dst[dst]:
                    t = held.pop(segid)
                    act = [(tuple(x.shape), x.dtype) for x in t]
                    exp = [(tuple(s), d) for s, d in st.spec_fn(segid, l)]
                    if act != exp:
                        raise RuntimeError(
                            f"relay: segment {segid} after layer {l}: "
                            f"actual state {act} != receive spec {exp}"
                        )
                    if inc:
                        pre = st.inc_prewrap.pop((l, segid), None)
                        st.inc_cache[segid] = (l, list(pre if pre is not None else t))
                        have = _inc_have(
                            st,
                            segid,
                            st.owner[(l + 1) % st.sched.total_layers][segid],
                            l,
                        )
                        if have is not None:
                            sizes = st.hist_fn(segid, l)
                            t = _inc_select(t, sizes, have)
                            act = _inc_select(act, sizes, have)
                    send_tensors.extend(t)
                    specs.extend(act)
                send_meta.append((dst, specs))

            by_src: dict[int, list[int]] = {}
            for segid, src in recvs:
                by_src.setdefault(src, []).append(segid)
            recv_meta, recv_order, rebuild = [], [], {}
            for src in sorted(by_src):
                specs = []
                for segid in by_src[src]:
                    sp = st.spec_fn(segid, l)
                    if inc:
                        have = _inc_have(st, segid, st.sched.gi, l)
                        if have is not None:
                            lp = _last_held(st.owner, segid, st.sched.gi, l)
                            if st.inc_cache.get(segid, (None,))[0] != lp:
                                raise RuntimeError(
                                    f"relay: segment {segid} back after layer {l}: "
                                    f"no cached copy from layer {lp}"
                                )
                            sizes = st.hist_fn(segid, l)
                            sp = _inc_select(sp, sizes, have)
                            rebuild[segid] = (have, sizes)
                    specs.extend(sp)
                    recv_order.append((segid, len(sp)))
                recv_meta.append((src, specs))

            meta = {
                "key": l,
                "sends": send_meta,
                "recvs": recv_meta,
                "device": st.device,
            }
            outs = _BoundaryXfer.apply(meta, token, anchor, *send_tensors)
            _trace("fwd_post", l, n_send=len(send_meta), n_recv=len(recv_meta))
            if v6:
                _v6_new_record(l, meta, send_tensors, recv_order)
            else:
                COMM.bwd_order.append(l)

            mixed = bool(send_meta) and RUNTIME.bwd_leaf
            if v6:
                pass
            elif (
                RUNTIME.bwd_early
                and recv_meta
                and (mixed or not send_meta)
                and not COMM.no_transfer
            ):
                est: dict[str, Any] = {
                    "pending": 0,
                    "posted": False,
                    "grads": {},
                    "mixed": mixed,
                }
                if mixed:
                    est["meta"] = meta
                    est["send_specs"] = [
                        (tuple(t.shape), t.dtype) for t in send_tensors
                    ]
                outs = list(outs)
                k2 = 2
                for src, specs in recv_meta:
                    gl = []
                    for i, (shape, dtype) in enumerate(specs):
                        t = outs[k2 + i]
                        if dtype == torch.float64 or not t.requires_grad:
                            gl.append(torch.zeros(shape, dtype=dtype, device=st.device))
                        else:
                            gl.append(None)
                            est["pending"] += 1
                            if RUNTIME.bwd_leaf:
                                leaf = t.detach().requires_grad_(True)
                                leaf.register_post_accumulate_grad_hook(
                                    _early_leaf_hook(l, src, i)
                                )
                                outs[k2 + i] = leaf
                            else:
                                t.register_hook(
                                    _early_hook(l, src, i, shape, dtype, st.device)
                                )
                    est["grads"][src] = gl
                    k2 += len(specs)
                COMM.early[l] = est
            elif (
                RUNTIME.bwd_early
                and RUNTIME.bwd_ahead > 0
                and send_meta
                and not recv_meta
                and not COMM.no_transfer
            ):
                COMM.pre[l] = {
                    "meta": meta,
                    "send_specs": [(tuple(t.shape), t.dtype) for t in send_tensors],
                    "posted": False,
                }

            token = outs[0]
            if anchor is not None and anchor_seg is not None:
                held[anchor_seg] = list(held[anchor_seg])
                held[anchor_seg][idx] = outs[1]
            k = 2
            for segid, n in recv_order:
                held[segid] = list(outs[k : k + n])
                if segid in rebuild:
                    have, sizes = rebuild[segid]
                    held[segid], pos = _inc_rebuild(
                        st.inc_cache[segid][1], have, held[segid], sizes
                    )
                    if v6:
                        V6.rec[l].setdefault("recv_pos", {})[segid] = pos
                k += n

        if st.policy == "sendfirst" and post_seg is None:
            post()

        arrived_prev = _recv_segs(sch, l - 1)
        # Partition `order` into contiguous co-resident batches that strictly preserve
        # wait_boundary(l - 1), _v6_wrap_received, _v6_wrap_departing, and post() timing.
        if RUNTIME.pack_coresident and st.compute_packed_fn is not None and len(order) > 1:
            batches: list[list[int]] = []
            cur_tag = None
            for segid in order:
                tag = (segid in out_segs, segid in arrived_prev)
                if cur_tag != tag:
                    batches.append([segid])
                    cur_tag = tag
                else:
                    batches[-1].append(segid)
        else:
            batches = [[segid] for segid in order]

        for batch in batches:
            if any(segid in arrived_prev for segid in batch):
                if (l - 1) in COMM.pending:
                    wait_boundary(l - 1)
                if (
                    v6
                    and (l - 1) in V6.rec
                    and not V6.rec[l - 1]["wrapped"]
                ):
                    _v6_wrap_received(l - 1, held)
            for segid in batch:
                if segid not in held:
                    raise RuntimeError(f"relay: segment {segid} not held at layer {l}")

            ev0 = ev1 = None
            if st.timing and RUNTIME.use_cuda_events:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev0.record()
            if RUNTIME.trace:
                for segid in batch:
                    held[segid] = _mark_seg(held[segid], ("seg_bwd_end", f"{l}:{segid}"))

            COMM.block_calls += 1
            if len(batch) == 1:
                s0 = batch[0]
                held[s0] = st.compute_fn(l, s0, held[s0], st.ctxs[s0], block)
            else:
                outs_batch = st.compute_packed_fn(
                    l, batch, [held[s] for s in batch], st.ctxs, block
                )
                for segid, out_flat in zip(batch, outs_batch):
                    held[segid] = out_flat

            if RUNTIME.trace:
                for segid in batch:
                    held[segid] = _mark_seg(held[segid], ("seg_bwd_start", f"{l}:{segid}"))
            if st.timing and RUNTIME.use_cuda_events:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
                st.trace.append((l, batch[0], ev0, ev1))
            if v6:
                for segid in batch:
                    if segid in out_segs:
                        _v6_wrap_departing(l, held, segid, st.inc_prewrap if inc else None)
                        st.v6_waited.add((l, segid))
            if st.policy == "sendfirst" and post_seg in batch and not posted:
                post()

        if not posted:
            post()

    last_unit = first + nblk >= sch.total_layers
    if last_unit:
        wait_boundary(sch.total_layers - 1)
    release_unit_sends(final=last_unit)

    if v6 and V6.order and RUNTIME.unit_flush:
        hook = _v6_unit_out_hook(first + nblk - 1)
        for t in held.values():
            for x in t:
                if isinstance(x, torch.Tensor) and x.requires_grad:
                    x.register_hook(hook)
        if token.requires_grad:
            token.register_hook(hook)

    return held, token


# =============================================================================
# RelayUnit: N consecutive transformer blocks behind one FSDP2 unit
# =============================================================================
class RelayUnit(nn.Module):
    """FSDP2 unit wrapping ``N`` consecutive transformer blocks.

    - Plain call (static mode): runs each inner block sequentially on ``x``.
    - Relay call (``_relay_held=...``): dispatches to :func:`run_unit`.
    """

    def __init__(
        self,
        blocks: list[nn.Module],
        unit_index: int,
        first_layer: int,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.unit_index = unit_index
        self.first_layer = first_layer

    def forward(self, *args, **kwargs):
        if "_relay_held" in kwargs:
            return run_unit(self, kwargs["_relay_held"], kwargs["_relay_token"])
        # Static / plain pass: run inner blocks sequentially.
        x = args[0]
        rest = args[1:]
        for block in self.blocks:
            x = block(x, *rest, **kwargs)
        return x

    def init_states(self, **kwargs) -> None:
        for b in self.blocks:
            if hasattr(b, "init_states"):
                b.init_states(**kwargs)

    def reset_parameters(self) -> None:
        for b in self.blocks:
            if hasattr(b, "reset_parameters"):
                b.reset_parameters()


def iter_inner_blocks(model: nn.Module):
    """Yield every inner transformer block whether grouped in RelayUnits or flat."""
    container = getattr(model, "layers", None)
    if container is None:
        container = getattr(model, "blocks", ())
    items = container.values() if isinstance(container, nn.ModuleDict) else container
    for b in items:
        if isinstance(b, RelayUnit):
            yield from b.blocks
        else:
            yield b


def iter_relay_units(model: nn.Module) -> list[nn.Module]:
    container = getattr(model, "layers", None)
    if container is None:
        container = getattr(model, "blocks", ())
    return (
        list(container.values())
        if isinstance(container, nn.ModuleDict)
        else list(container)
    )


# =============================================================================
# FSDP2 prefetch depth & missing-gradient reduce-scatter guard
# =============================================================================
def set_fsdp_prefetch_depth(model: nn.Module, depth: int) -> None:
    """Explicit FSDP2 forward/backward prefetch across RelayUnits (0 = default)."""
    units = iter_relay_units(model)
    for i, u in enumerate(units):
        if not hasattr(u, "set_modules_to_forward_prefetch"):
            continue
        if depth <= 0:
            u.set_modules_to_forward_prefetch([])
            u.set_modules_to_backward_prefetch([])
        else:
            u.set_modules_to_forward_prefetch(units[i + 1 : i + 1 + depth])
            u.set_modules_to_backward_prefetch(units[max(0, i - depth) : i][::-1])


_FSDP_RS_FILL = [False]


def set_fsdp_zero_missing_grads(enabled: bool) -> None:
    _FSDP_RS_FILL[0] = bool(enabled)


def install_fsdp_zero_missing_grads_guard(
    *,
    zero_fill: bool = True,
    debug_level: int = 0,
) -> None:
    """Zero-fill parameters left without gradients before FSDP2 reduce-scatter.

    FSDP2 builds a unit's reduce-scatter buffer only from parameters that
    received a gradient on that rank.  If one rank skips a parameter (e.g. an
    empty branch/modality or expert) while peers have gradients, reduce-scatter
    mismatches buffer lengths and hangs.  Zero-filling missing gradients keeps
    every rank's collective shape identical with zero mathematical distortion.
    """
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup

    _FSDP_RS_FILL[0] = bool(zero_fill)
    if getattr(FSDPParamGroup, "_relay_rs_guard", False):
        return

    orig = FSDPParamGroup.post_backward

    def post_backward(self, *unused):
        if self.reduce_grads:
            have, numel, missing = 0, 0, []
            for fp in self.fsdp_params:
                if not hasattr(fp, "_unsharded_param"):
                    continue
                if (
                    fp.unsharded_accumulated_grad is not None
                    or fp.unsharded_param.grad is not None
                ):
                    have += 1
                    numel += fp.unsharded_param.numel()
                else:
                    missing.append(fp)
            if debug_level and (missing or debug_level >= 2):
                names = [
                    f"{getattr(fp, '_param_fqn', '?')}{tuple(fp.unsharded_param.shape)}"
                    for fp in missing
                ]
                rank = dist.get_rank() if dist.is_initialized() else 0
                print(
                    f"[fsdp-rs] rank {rank} unit {getattr(self, '_module_fqn', '?')} "
                    f"grads {have}/{len(self.fsdp_params)} numel {numel} "
                    f"missing {names[:12]}"
                    + (" -> zero-filled" if _FSDP_RS_FILL[0] and missing else ""),
                    flush=True,
                )
            if _FSDP_RS_FILL[0]:
                for fp in missing:
                    fp.unsharded_param.grad = torch.zeros_like(fp.unsharded_param)
        return orig(self, *unused)

    FSDPParamGroup.post_backward = post_backward  # type: ignore[method-assign]
    FSDPParamGroup._relay_rs_guard = True  # type: ignore[attr-defined]
