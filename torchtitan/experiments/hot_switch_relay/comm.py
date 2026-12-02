# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Point-to-point transport, wire formats, and v5/v6 backward engines for Layer Relay.

Implements:
- 256-byte aligned flat buffer packing/unpacking (``pack_flat`` / ``unpack_flat``)
- Forward wire formats: ``native``, ``bf16`` (fp32 -> bf16), ``fp8`` (e4m3fn + scale)
- Dedicated P2P communicator with optional NCCL CTA cap and eager all-pair
  connection warm-up (eliminating lazy-connect deadlocks against FSDP collectives)
- Deferred send-buffer release (kept across one unit so slow receivers never
  stall senders at unit boundaries)
- Backward engines:
  - ``v5``: ``bwd_lag`` + ``bwd_early`` + ``bwd_leaf`` + ``bwd_ahead``
  - ``v6`` (recommended): ``_EarlyPost`` + ``_WaitGrad`` + ``_v6_unit_out_hook``
    with strict descending boundary FIFO order and no anchor tensor
- Event tracing, P2P FIFO logging, delay injection, and hang watchdog
"""

from __future__ import annotations

import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.distributed as dist

from .config import RelayConfig

# 256-byte alignment so unpacked views can enter fused / TMA kernels directly.
_ALIGN = 256
_FP8 = getattr(torch, "float8_e4m3fn", None)
_NT_FLOATS = (torch.bfloat16, torch.float16, torch.float32)


def _nbytes(shape: tuple[int, ...], dtype: torch.dtype) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n * torch.empty((), dtype=dtype).element_size()


def _slot(nb: int) -> int:
    return (nb + _ALIGN - 1) // _ALIGN * _ALIGN


def flat_nbytes(specs: list[tuple[tuple[int, ...], torch.dtype]]) -> int:
    return sum(_slot(_nbytes(s, d)) for s, d in specs)


def pack_flat(tensors: list[torch.Tensor]) -> torch.Tensor | None:
    if not tensors:
        return None
    sizes = [t.numel() * t.element_size() for t in tensors]
    buf = torch.empty(
        sum(_slot(n) for n in sizes), dtype=torch.uint8, device=tensors[0].device
    )
    off = 0
    for t, nb in zip(tensors, sizes):
        if nb:
            buf[off : off + nb].copy_(
                t.detach().contiguous().reshape(-1).view(torch.uint8)
            )
        off += _slot(nb)
    return buf


def unpack_flat(
    buf: torch.Tensor, specs: list[tuple[tuple[int, ...], torch.dtype]]
) -> list[torch.Tensor]:
    out, off = [], 0
    for shape, dtype in specs:
        nb = _nbytes(shape, dtype)
        out.append(buf[off : off + nb].view(dtype).view(shape))
        off += _slot(nb)
    return out


# =============================================================================
# Wire formats (forward state transfers; gradients always travel natively)
# =============================================================================
def _wire_specs(shape: tuple[int, ...], dtype: torch.dtype, fmt: str):
    if fmt == "bf16" and dtype == torch.float32:
        return [(shape, torch.bfloat16)]
    if fmt == "fp8" and _FP8 is not None and dtype in (torch.float32, torch.bfloat16):
        return [(shape, _FP8), ((1,), torch.float32)]
    return [(shape, dtype)]


def _wire_parts(t: torch.Tensor, fmt: str) -> list[torch.Tensor]:
    if fmt == "bf16" and t.dtype == torch.float32:
        return [t.detach().to(torch.bfloat16)]
    if fmt == "fp8" and _FP8 is not None and t.dtype in (torch.float32, torch.bfloat16):
        x = t.detach().float()
        amax = x.abs().amax() if x.numel() else x.new_zeros(())
        scale = (amax.clamp_min(1e-12) / 448.0).reshape(1)
        return [(x / scale).to(_FP8), scale]
    return [t]


def _from_wire(parts: list[torch.Tensor], dtype: torch.dtype, fmt: str) -> torch.Tensor:
    if fmt == "fp8" and len(parts) == 2:
        return (parts[0].float() * parts[1]).to(dtype)
    return parts[0].to(dtype)


# =============================================================================
# Runtime configuration & P2P communicator state
# =============================================================================
@dataclass
class RelayRuntime:
    """Mutable per-step runtime settings driving the relay engine."""

    route: dict | None = None
    mode: str = "static"  # static | split | relaym | relay | notransfer
    policy: str = "sendfirst"  # sendfirst | localfirst
    timing: bool = False
    verify: bool = False
    raw_provider: Callable | None = None
    plan_n: int | None = None
    topo: bool = False
    ranks_per_node: int = 8
    intra_node_only: bool = False
    shard_size: int = 0
    no_swap: bool = False
    pack_coresident: bool = True
    sel: bool = False
    sel_cfg: str = ""
    auto_s_per_unit: float | None = None
    xfer: str = "native"  # native | bf16 | fp8
    bwd: str = "v6"  # v5 | v6
    bwd_lag: int = 2
    bwd_early: bool = True
    bwd_leaf: bool = True
    bwd_ahead: int = 2
    bwd_prepost: bool = False
    unit_flush: bool = True
    inc_hist: bool = False
    bwd_noxfer: bool = False
    cost_ql: str = ""
    log_plan: bool = True
    trace: bool = False
    trace_sink: Any = None
    use_cuda_events: bool = False
    inject_ms: float = 0.0
    inject_p: float = 0.5
    inject_seed: int = 0
    mode_lock: str | None = None
    plan_cache: dict = field(default_factory=dict)
    last: dict = field(default_factory=dict)

    def apply_config(self, cfg: RelayConfig) -> None:
        self.mode = self.mode_lock or cfg.mode
        self.policy = cfg.policy
        self.timing = cfg.timing
        self.plan_n = cfg.plan_n
        self.topo = cfg.topo
        self.ranks_per_node = cfg.ranks_per_node
        self.intra_node_only = cfg.intra_node_only
        self.shard_size = cfg.shard_size
        self.no_swap = cfg.no_swap
        self.pack_coresident = cfg.pack_coresident
        self.sel = cfg.sel
        self.sel_cfg = cfg.sel_cfg
        self.auto_s_per_unit = None
        self.xfer = cfg.xfer
        self.bwd = cfg.bwd
        self.bwd_lag = cfg.bwd_lag
        self.bwd_early = cfg.bwd_early
        self.bwd_leaf = cfg.bwd_leaf
        self.bwd_ahead = cfg.bwd_ahead
        self.bwd_prepost = cfg.bwd_prepost
        self.unit_flush = cfg.unit_flush
        self.inc_hist = cfg.inc_hist
        self.bwd_noxfer = cfg.bwd_noxfer
        self.cost_ql = cfg.cost_ql
        self.log_plan = cfg.log_plan
        self.inject_ms = cfg.inject_ms
        self.inject_p = cfg.inject_p
        self.inject_seed = cfg.inject_seed
        COMM.nt_fill = cfg.nt_fill
        if cfg.trace_dir:
            self.trace = True
            if self.trace_sink is None and dist.is_initialized():
                os.makedirs(cfg.trace_dir, exist_ok=True)
                self.trace_sink = open(
                    os.path.join(cfg.trace_dir, f"trace_r{dist.get_rank()}.txt"),
                    "a",
                    buffering=1,
                )
        else:
            self.trace = cfg.trace

    def set_training_route(
        self, relay_route: dict, cfg: RelayConfig | None = None
    ) -> None:
        self.route = relay_route
        if cfg is not None:
            self.apply_config(cfg)
        elif self.mode_lock is not None:
            self.mode = self.mode_lock
        self.raw_provider = None


class _RelayComm:
    """Process group and in-flight P2P bookkeeping for the current step."""

    def __init__(self) -> None:
        self.group = None
        self.groups: dict[int, Any] = {}
        self.pending: dict[int, list] = {}
        self.keep_cur: list = []
        self.keep_prev: list = []
        self.bwd_keep: list = []
        self.bwd_order: list[int] = []
        self.bwd_done: set[int] = set()
        self.early: dict[int, dict] = {}
        self.pre: dict[int, dict] = {}
        self.early_stats = {"hook": 0, "node": 0}
        self.no_transfer = False
        self.nt_fill = "zero"
        self.nt_gen: dict[torch.device, torch.Generator] = {}
        self.fills: dict[int, list] = {}
        self.bytes_sent = 0
        self.block_calls = 0
        self.stall_events: list = []
        self.xfer_dtype: str | None = None
        self.p2p_log: list | None = None
        self.p2p_fh = None
        self.p2p_step = 0


COMM = _RelayComm()
RUNTIME = RelayRuntime()
TRACE: list[dict] = []
_INJECT_RNG: random.Random | None = None
_HANG: dict[str, Any] = {}


def reset_comm_state() -> None:
    """Clear per-step and communicator state (useful between independent tests)."""
    drain_backward_sends()
    release_unit_sends(final=True)
    COMM.group = None
    COMM.groups.clear()
    COMM.pending.clear()
    COMM.fills.clear()
    COMM.stall_events.clear()
    COMM.nt_gen.clear()
    COMM.p2p_step = 0
    RUNTIME.plan_cache.clear()
    RUNTIME.last.clear()
    TRACE.clear()


def _nt_rand(device: torch.device) -> torch.Generator | None:
    if COMM.nt_fill == "zero":
        return None
    if COMM.nt_fill != "rand":
        raise ValueError(f"nt_fill={COMM.nt_fill!r}: expected 'zero' or 'rand'")
    gen = COMM.nt_gen.get(device)
    if gen is None:
        gen = COMM.nt_gen[device] = torch.Generator(device=device)
        gen.manual_seed(498)
    return gen


def _nt_fill(buf: torch.Tensor, specs) -> None:
    buf.zero_()
    gen = _nt_rand(buf.device)
    if gen is not None:
        for v in unpack_flat(buf, specs):
            if v.dtype in _NT_FLOATS and v.numel():
                v.normal_(generator=gen)


def _nt_fill_tensor(t: torch.Tensor) -> None:
    t.zero_()
    gen = _nt_rand(t.device)
    if gen is not None and t.dtype in _NT_FLOATS and t.numel():
        t.normal_(generator=gen)


def _batch(ops: list, tag: tuple[str, int]):
    if COMM.p2p_log is not None or COMM.p2p_fh is not None:
        rec = [
            (
                "s" if op.op is dist.isend else "r",
                op.peer,
                op.tensor.numel() * op.tensor.element_size(),
            )
            for op in ops
        ]
        if COMM.p2p_log is not None:
            COMM.p2p_log.append((tag, rec))
        if COMM.p2p_fh is not None:
            COMM.p2p_fh.write(
                f"{time.time():.6f} {COMM.p2p_step} {tag[0]} {tag[1]} "
                + " ".join(f"{k}{p}:{nb}" for k, p, nb in rec)
                + "\n"
            )
            COMM.p2p_fh.flush()
    return dist.batch_isend_irecv(ops) if ops else []


class _Once:
    """Work handle waited on at most once (required by gloo counted waits)."""

    __slots__ = ("work", "done")

    def __init__(self, work):
        self.work = work
        self.done = False

    def wait(self) -> None:
        if not self.done:
            self.work.wait()
            self.done = True


# =============================================================================
# Tracing & delay injection
# =============================================================================
def _inject(where: str) -> None:
    del where
    ms = RUNTIME.inject_ms
    if ms <= 0:
        return
    global _INJECT_RNG
    if _INJECT_RNG is None:
        seed = RUNTIME.inject_seed * 1000003 + (
            dist.get_rank() if dist.is_initialized() else 0
        )
        _INJECT_RNG = random.Random(seed)
    if _INJECT_RNG.random() < RUNTIME.inject_p:
        time.sleep(_INJECT_RNG.random() * ms / 1000.0)


def _trace(kind: str, key: Any, ev_from=None, **kw):
    if not RUNTIME.trace:
        return None
    ev = None
    if RUNTIME.use_cuda_events:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
    TRACE.append(
        {
            "kind": kind,
            "key": key,
            "t": time.time(),
            "pc": time.perf_counter(),
            "ev": ev,
            "ev_from": ev_from,
            **kw,
        }
    )
    sink = RUNTIME.trace_sink
    if sink is not None:
        sink.write(f"{time.time():.6f} {kind} {key} {kw}\n")
        sink.flush()
    return ev


def trace_dump() -> list[dict]:
    """Return last step's trace events as plain dicts (call after synchronize)."""
    if not TRACE:
        return []
    t0, e0 = TRACE[0]["pc"], TRACE[0]["ev"]
    out = []
    for r in TRACE:
        d = {k: v for k, v in r.items() if k not in ("ev", "ev_from", "pc")}
        d["cpu_ms"] = (r["pc"] - t0) * 1e3
        if e0 is not None and r["ev"] is not None:
            d["gpu_ms"] = e0.elapsed_time(r["ev"])
            if r.get("ev_from") is not None:
                d["stall_ms"] = r["ev_from"].elapsed_time(r["ev"])
        out.append(d)
    return out


class _UnitMark(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tag, *xs):
        ctx.tag = tag
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *gs):
        _trace(ctx.tag[0], ctx.tag[1])
        return (None, *gs)


class _SegMark(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tag, *xs):
        ctx.tag = tag
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *gs):
        _trace(ctx.tag[0], ctx.tag[1])
        return (None, *gs)


def _mark_seg(state: list, tag: tuple[str, str]) -> list:
    idx = [
        i for i, x in enumerate(state) if isinstance(x, torch.Tensor) and x.requires_grad
    ]
    if not idx:
        return state
    ys = _SegMark.apply(tag, *[state[i] for i in idx])
    state = list(state)
    for i, y in zip(idx, ys):
        state[i] = y
    return state


def _mark_unit_io(held: dict, token: torch.Tensor, tag: tuple[str, int], inputs: bool):
    slots = [
        (segid, i)
        for segid, t in held.items()
        for i, x in enumerate(t)
        if isinstance(x, torch.Tensor) and x.requires_grad
    ]
    xs = [held[s][i] for s, i in slots] + ([token] if token.requires_grad else [])
    if not xs:
        return held, token
    if not inputs:
        torch.autograd.graph.register_multi_grad_hook(
            xs, lambda gs: _trace(tag[0], tag[1]), mode="any"
        )
        return held, token
    ys = list(_UnitMark.apply(tag, *xs))
    held = {k: list(v) for k, v in held.items()}
    for (s, i), y in zip(slots, ys):
        held[s][i] = y
    if token.requires_grad:
        token = ys[-1]
    return held, token


# =============================================================================
# Backward engine v5 helpers (early hook/leaf returns + send-only pre-posting)
# =============================================================================
def drain_backward_sends() -> None:
    for _, works in COMM.bwd_keep:
        for w in works:
            w.wait()
    COMM.bwd_keep = []
    COMM.bwd_order, COMM.bwd_done, COMM.early, COMM.pre = [], set(), {}, {}
    COMM.early_stats = {"hook": 0, "node": 0}
    _v6_reset()


def _reap_sends() -> None:
    keep = []
    for bufs, works in COMM.bwd_keep:
        if all(getattr(w.work, "is_completed", lambda: False)() for w in works):
            for w in works:
                w.done = True
        else:
            keep.append((bufs, works))
    COMM.bwd_keep = keep


def _post_early(key: int) -> None:
    st = COMM.early[key]
    COMM.early_stats["node" if st.get("from_node") else "hook"] += 1
    ops, bufs = [], []
    skip = COMM.no_transfer or RUNTIME.bwd_noxfer
    for src, grads in st["grads"].items():
        buf = pack_flat(grads)
        if buf is not None:
            bufs.append(buf)
            if not skip:
                ops.append(dist.P2POp(dist.isend, buf, src, group=COMM.group))
    in_bufs = []
    if st.get("mixed"):
        meta, j = st["meta"], 0
        for dst, specs in meta["sends"]:
            sp = st["send_specs"][j : j + len(specs)]
            j += len(specs)
            buf = torch.empty(flat_nbytes(sp), dtype=torch.uint8, device=meta["device"])
            if skip:
                _nt_fill(buf, sp)
            else:
                ops.append(dist.P2POp(dist.irecv, buf, dst, group=COMM.group))
            in_bufs.append((buf, sp))
    with torch.profiler.record_function(f"relay::post_early[{key}]"):
        works = [_Once(w) for w in _batch(ops, ("bwd", key))]
    _trace(
        "bwd_post",
        key,
        n_send=len(st["grads"]),
        n_recv=len(in_bufs),
        via="node" if st.get("from_node") else "hook",
    )
    if in_bufs:
        st["works"], st["bufs"], st["send_bufs"] = works, in_bufs, bufs
        COMM.early_stats["mixed"] = COMM.early_stats.get("mixed", 0) + 1
    elif works:
        COMM.bwd_keep.append((bufs, works))
    st["posted"] = True
    st["grads"] = {}
    COMM.bwd_done.add(key)


def _post_recvs(key: int) -> None:
    st = COMM.pre[key]
    meta, ops, bufs = st["meta"], [], []
    j = 0
    for dst, specs in meta["sends"]:
        sp = st["send_specs"][j : j + len(specs)]
        j += len(specs)
        buf = torch.empty(flat_nbytes(sp), dtype=torch.uint8, device=meta["device"])
        if COMM.no_transfer or RUNTIME.bwd_noxfer:
            _nt_fill(buf, sp)
        else:
            ops.append(dist.P2POp(dist.irecv, buf, dst, group=COMM.group))
        bufs.append((buf, sp))
    st["works"] = [_Once(w) for w in _batch(ops, ("bwd", key))]
    _trace("bwd_post", key, n_send=0, n_recv=len(bufs), via="prepost")
    st["bufs"] = bufs
    st["posted"] = True
    COMM.early_stats["prepost"] = COMM.early_stats.get("prepost", 0) + 1
    COMM.bwd_done.add(key)


def _flush_early() -> None:
    waiting = sum(
        1 for st in COMM.pre.values() if st["posted"] and not st.get("consumed")
    )
    for key in reversed(COMM.bwd_order):
        if key in COMM.bwd_done:
            continue
        st = COMM.early.get(key)
        if st is not None:
            if st["pending"] > 0:
                break
            _post_early(key)
            continue
        st = COMM.pre.get(key)
        if st is not None and waiting < RUNTIME.bwd_ahead:
            _post_recvs(key)
            waiting += 1
            continue
        break
    _reap_sends()


def _early_hook(key: int, src: int, i: int, shape, dtype, device):
    def hook(grad):
        st = COMM.early.get(key)
        if st is None or st["posted"]:
            return grad
        if st["grads"][src][i] is None:
            st["grads"][src][i] = (
                grad.detach()
                if grad is not None
                else torch.zeros(shape, dtype=dtype, device=device)
            )
            st["pending"] -= 1
            if st["pending"] == 0:
                _flush_early()
        return grad

    return hook


def _early_leaf_hook(key: int, src: int, i: int):
    def hook(leaf):
        g, leaf.grad = leaf.grad, None
        st = COMM.early.get(key)
        if st is None or st["posted"] or g is None or st["grads"][src][i] is not None:
            return
        with torch.profiler.record_function(f"relay::leaf_grad[{key}]"):
            st["grads"][src][i] = g.detach()
            st["pending"] -= 1
            if st["pending"] == 0:
                _flush_early()

    return hook


# =============================================================================
# Backward engine v6: _EarlyPost + _WaitGrad + unit-output flush hook
# =============================================================================
class _V6State:
    __slots__ = ("rec", "order", "ahead", "unit_flushed")

    def __init__(self) -> None:
        self.rec: dict[int, dict] = {}
        self.order: list[int] = []
        self.ahead: int = 0
        self.unit_flushed: set[int] = set()


V6 = _V6State()


def _v6_reset() -> None:
    for rec in V6.rec.values():
        for w in rec.get("works") or ():
            w.wait()
    V6.rec, V6.order, V6.ahead = {}, [], 0
    V6.unit_flushed = set()


def _v6_unit_out_hook(last: int):
    """Post ready batches at or above ``last`` before FSDP2's pre-backward rendezvous."""

    def hook(g):
        if last not in V6.unit_flushed:
            V6.unit_flushed.add(last)
            _v6_flush(force_from=last)
        return g

    return hook


def _v6_new_record(key: int, meta: dict, send_tensors, recv_order) -> None:
    gslots = []
    for src, specs in meta["recvs"]:
        for i, (_, dtype) in enumerate(specs):
            if dtype != torch.float64:
                gslots.append((src, i))
    V6.rec[key] = {
        "meta": meta,
        "send_specs": [(tuple(t.shape), t.dtype) for t in send_tensors],
        "recv_order": recv_order,
        "gslots": gslots,
        "grads": {src: [None] * len(specs) for src, specs in meta["recvs"]},
        "pending": len(gslots),
        "recv_only": bool(meta["sends"]) and not meta["recvs"],
        "wrapped": False,
        "posted": False,
        "consumed": False,
        "works": [],
        "in_bufs": [],
        "send_bufs": [],
    }
    V6.order.append(key)


def _v6_post(key: int) -> None:
    rec = V6.rec[key]
    higher = [k for k in V6.order if k > key and not V6.rec[k]["posted"]]
    if higher:
        raise RuntimeError(
            f"relay v6: boundary {key} posted before higher boundaries {higher}"
        )
    meta, dev = rec["meta"], rec["meta"]["device"]
    skip = COMM.no_transfer or RUNTIME.bwd_noxfer
    ops, send_bufs, in_bufs = [], [], []
    for src, specs in meta["recvs"]:
        grads = [
            g if g is not None else torch.zeros(shape, dtype=dtype, device=dev)
            for g, (shape, dtype) in zip(rec["grads"][src], specs)
        ]
        buf = pack_flat(grads)
        if buf is not None:
            send_bufs.append(buf)
            if not skip:
                ops.append(dist.P2POp(dist.isend, buf, src, group=COMM.group))
    j = 0
    for dst, specs in meta["sends"]:
        sp = rec["send_specs"][j : j + len(specs)]
        j += len(specs)
        buf = torch.empty(flat_nbytes(sp), dtype=torch.uint8, device=dev)
        if skip:
            _nt_fill(buf, sp)
        else:
            ops.append(dist.P2POp(dist.irecv, buf, dst, group=COMM.group))
        in_bufs.append((buf, sp))
    _inject("post")
    with torch.profiler.record_function(f"relay::v6_post[{key}]"):
        works = [_Once(w) for w in _batch(ops, ("bwd", key))]
    rec.update(
        posted=True, works=works, in_bufs=in_bufs, send_bufs=send_bufs, grads=None
    )
    if rec["recv_only"]:
        V6.ahead += 1
    _trace("bwd_post", key, n_send=len(meta["recvs"]), n_recv=len(meta["sends"]))


def _v6_flush(force_key: int | None = None, force_from: int | None = None) -> None:
    for key in reversed(V6.order):
        rec = V6.rec[key]
        if rec["posted"]:
            continue
        if rec["pending"] > 0:
            break
        forced = key == force_key or (force_from is not None and key >= force_from)
        if (
            rec["recv_only"]
            and not forced
            and (not RUNTIME.bwd_prepost or V6.ahead >= max(1, RUNTIME.bwd_ahead))
        ):
            break
        _v6_post(key)
    for rec in V6.rec.values():
        if rec["send_bufs"] and all(
            getattr(w.work, "is_completed", lambda: False)() for w in rec["works"]
        ):
            rec["send_bufs"] = []


class _EarlyPost(torch.autograd.Function):
    """Identity on tensors received at boundary ``key``, created at first use."""

    @staticmethod
    def forward(ctx, key, *xs):
        ctx.key = key
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *gs):
        rec = V6.rec.get(ctx.key)
        if rec is not None and not rec["posted"] and rec["pending"] > 0:
            for (src, i), g, (shape, dtype) in zip(rec["gslots"], gs, rec["gspecs"]):
                rec["grads"][src][i] = (
                    g.detach()
                    if g is not None
                    else torch.zeros(shape, dtype=dtype, device=rec["meta"]["device"])
                )
            rec["pending"] = 0
            _trace("bwd_ready", ctx.key)
            _inject("early")
            _v6_flush()
        return (None, *gs)


class _WaitGrad(torch.autograd.Function):
    """Identity on a departing segment's state; waits on gradient receive here."""

    @staticmethod
    def forward(ctx, key, *xs):
        ctx.key = key
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *gs):
        rec = V6.rec.get(ctx.key)
        if rec is not None and not rec["consumed"]:
            if not rec["posted"]:
                raise RuntimeError(
                    f"relay v6: wait on boundary {ctx.key} before its batch was posted"
                )
            _inject("wait")
            ev0 = _trace("bwd_wait0", ctx.key)
            for w in rec["works"]:
                w.wait()
            _trace("bwd_wait1", ctx.key, ev_from=ev0)
            rec["consumed"] = True
            if rec["recv_only"]:
                V6.ahead -= 1
            _v6_flush()
        return (None, *gs)


def _v6_wrap_received(key: int, held: dict) -> None:
    rec = V6.rec[key]
    rec["wrapped"] = True
    slots, xs, gspecs = [], [], []
    k = 0
    pos = {}
    for src, specs in rec["meta"]["recvs"]:
        for i in range(len(specs)):
            pos[(src, i)] = k
            k += 1
    where = []
    rpos = rec.get("recv_pos", {})
    for segid, n in rec["recv_order"]:
        for i in range(n):
            where.append((segid, rpos[segid][i] if segid in rpos else i))
    flat_specs = [spec for _, specs in rec["meta"]["recvs"] for spec in specs]
    for src, i in rec["gslots"]:
        j = pos[(src, i)]
        segid, idx = where[j]
        slots.append((segid, idx))
        xs.append(held[segid][idx])
        gspecs.append(flat_specs[j])
    rec["gspecs"] = gspecs
    if not xs:
        rec["pending"] = 0
        return
    ys = _EarlyPost.apply(key, *xs)
    for (segid, idx), y in zip(slots, ys):
        held[segid] = list(held[segid])
        held[segid][idx] = y


def _v6_wrap_departing(
    key: int, held: dict, segid: int, inc_prewrap: dict | None = None
) -> None:
    t = list(held[segid])
    if inc_prewrap is not None:
        # Incremental history caches state below _WaitGrad so a second consumer
        # never makes autograd sum into an unwaited gradient buffer.
        inc_prewrap[(key, segid)] = list(t)
    gidx = [
        i
        for i, x in enumerate(t)
        if isinstance(x, torch.Tensor) and x.requires_grad and x.dtype != torch.float64
    ]
    if not gidx:
        return
    ys = _WaitGrad.apply(key, *[t[i] for i in gidx])
    for i, y in zip(gidx, ys):
        t[i] = y
    held[segid] = t


# =============================================================================
# Boundary transfer autograd node
# =============================================================================
class _BoundaryXfer(torch.autograd.Function):
    """forward(meta, token, anchor, *send_tensors) -> (token, anchor, *recv_tensors)."""

    @staticmethod
    def forward(ctx, meta, token, anchor, *send_tensors):
        ctx.meta = meta
        device = meta["device"]
        outs = []
        ops = []
        k = 0
        send_bufs = []
        fmt = COMM.xfer_dtype or "native"
        for dst, specs in meta["sends"]:
            group_tensors = list(send_tensors[k : k + len(specs)])
            k += len(specs)
            parts = [p for t in group_tensors for p in _wire_parts(t, fmt)]
            buf = pack_flat(parts)
            if buf is not None:
                send_bufs.append(buf)
                COMM.bytes_sent += buf.numel()
                if not COMM.no_transfer:
                    ops.append(dist.P2POp(dist.isend, buf, dst, group=COMM.group))
        recv_bufs = []
        for src, specs in meta["recvs"]:
            wspecs = [w for sh, dt in specs for w in _wire_specs(sh, dt, fmt)]
            buf = torch.empty(flat_nbytes(wspecs), dtype=torch.uint8, device=device)
            if COMM.no_transfer:
                _nt_fill(buf, wspecs)
            else:
                ops.append(dist.P2POp(dist.irecv, buf, src, group=COMM.group))
            recv_bufs.append((buf, specs, wspecs))
        works = [_Once(w) for w in _batch(ops, ("fwd", meta["key"]))]
        COMM.pending[meta["key"]] = works
        COMM.keep_cur.append((send_bufs, works))
        fills = []
        for buf, specs, wspecs in recv_bufs:
            views = unpack_flat(buf, wspecs)
            j = 0
            for sh, dt in specs:
                n = len(_wire_specs(sh, dt, fmt))
                if n == 1 and views[j].dtype == dt:
                    outs.append(views[j])
                else:
                    tgt = torch.empty(sh, dtype=dt, device=device)
                    if COMM.no_transfer:
                        _nt_fill_tensor(tgt)
                    else:
                        fills.append((tgt, views[j : j + n], dt, fmt))
                    outs.append(tgt)
                j += n
        if fills:
            COMM.fills[meta["key"]] = fills
        ctx.n_send = len(send_tensors)
        ctx.send_specs = [(tuple(t.shape), t.dtype) for t in send_tensors]
        anchor_out = anchor.view_as(anchor) if anchor is not None else None
        return (token.view_as(token), anchor_out, *outs)

    @staticmethod
    def backward(ctx, grad_token, grad_anchor, *grad_recvs):
        meta = ctx.meta
        device = meta["device"]
        key = meta["key"]
        if key in V6.rec:
            rec = V6.rec[key]
            if not rec["posted"]:
                if rec["pending"] > 0:
                    k = 0
                    for src, specs in meta["recvs"]:
                        gl = rec["grads"][src]
                        for i, ((shape, dtype), g) in enumerate(
                            zip(specs, grad_recvs[k : k + len(specs)])
                        ):
                            if gl[i] is None and dtype != torch.float64:
                                gl[i] = (
                                    g
                                    if g is not None
                                    else torch.zeros(shape, dtype=dtype, device=device)
                                )
                        k += len(specs)
                    rec["pending"] = 0
                _v6_flush(force_key=key)
                if not rec["posted"]:
                    raise RuntimeError(
                        f"relay v6: boundary {key} could not be posted at its node"
                    )
            _trace("bwd_node", key)
            grads_send = []
            for buf, sp in rec["in_bufs"]:
                grads_send.extend(unpack_flat(buf, sp))
            return (None, grad_token, grad_anchor, *grads_send)

        if key in COMM.early:
            st = COMM.early[key]
            if not st["posted"]:
                k = 0
                for src, specs in meta["recvs"]:
                    gl = st["grads"][src]
                    for i, ((shape, dtype), g) in enumerate(
                        zip(specs, grad_recvs[k : k + len(specs)])
                    ):
                        if gl[i] is None:
                            gl[i] = (
                                g
                                if g is not None
                                else torch.zeros(shape, dtype=dtype, device=device)
                            )
                    k += len(specs)
                st["pending"] = 0
                st["from_node"] = True
                _flush_early()
                if not st["posted"]:
                    raise RuntimeError(
                        f"relay: boundary {key} backward ran before a higher boundary posted"
                    )
            if not st.get("mixed"):
                return (None, grad_token, grad_anchor)
            ev0 = _trace("bwd_wait0", key)
            for w in st["works"]:
                w.wait()
            _trace("bwd_wait1", key, ev_from=ev0)
            grads_send = []
            for buf, sp in st["bufs"]:
                grads_send.extend(t.clone() for t in unpack_flat(buf, sp))
            st["bufs"] = st["send_bufs"] = None
            _flush_early()
            return (None, grad_token, grad_anchor, *grads_send)

        if key in COMM.pre:
            st = COMM.pre[key]
            if not st["posted"]:
                _post_recvs(key)
            ev0 = _trace("bwd_wait0", key)
            for w in st["works"]:
                w.wait()
            _trace("bwd_wait1", key, ev_from=ev0)
            grads_send = []
            for buf, sp in st["bufs"]:
                grads_send.extend(t.clone() for t in unpack_flat(buf, sp))
            st["consumed"] = True
            st["bufs"] = None
            _flush_early()
            return (None, grad_token, grad_anchor, *grads_send)

        ops = []
        k = 0
        send_back = []
        for src, specs in meta["recvs"]:
            grads = []
            for (shape, dtype), g in zip(specs, grad_recvs[k : k + len(specs)]):
                grads.append(
                    g if g is not None else torch.zeros(shape, dtype=dtype, device=device)
                )
            k += len(specs)
            buf = pack_flat(grads)
            if buf is not None:
                send_back.append(buf)
                if not (COMM.no_transfer or RUNTIME.bwd_noxfer):
                    ops.append(dist.P2POp(dist.isend, buf, src, group=COMM.group))
        in_bufs = []
        j = 0
        for dst, specs in meta["sends"]:
            n = len(specs)
            sp = ctx.send_specs[j : j + n]
            j += n
            buf = torch.empty(flat_nbytes(sp), dtype=torch.uint8, device=device)
            if COMM.no_transfer or RUNTIME.bwd_noxfer:
                _nt_fill(buf, sp)
            else:
                ops.append(dist.P2POp(dist.irecv, buf, dst, group=COMM.group))
            in_bufs.append((buf, sp))
        works = [_Once(w) for w in _batch(ops, ("bwd", key))]
        _trace("bwd_post", key, n_send=len(send_back), n_recv=len(in_bufs), via="node")
        COMM.bwd_done.add(key)
        if in_bufs:
            ev0 = _trace("bwd_wait0", key)
            for w in works:
                w.wait()
            _trace("bwd_wait1", key, ev_from=ev0)
        elif works:
            COMM.bwd_keep.append((send_back, works))
            if RUNTIME.bwd_lag == 0:
                for w in works:
                    w.wait()
        _flush_early()
        grads_send = []
        for buf, sp in in_bufs:
            grads_send.extend(t.clone() for t in unpack_flat(buf, sp))
        del send_back
        return (None, grad_token, grad_anchor, *grads_send)


def wait_boundary(key: int) -> None:
    works = COMM.pending.pop(key, None)
    fills = COMM.fills.pop(key, ())
    if not works and not fills:
        return
    ev0 = torch.cuda.Event(enable_timing=True) if RUNTIME.use_cuda_events else None
    if ev0 is not None:
        ev0.record()
    for w in works or ():
        w.wait()
    with torch.no_grad():
        for tgt, parts, dt, fmt in fills:
            tgt.copy_(_from_wire(parts, dt, fmt))
    if ev0 is not None:
        ev1 = torch.cuda.Event(enable_timing=True)
        ev1.record()
        COMM.stall_events.append((key, ev0, ev1))


def release_unit_sends(final: bool = False) -> None:
    for _bufs, works in COMM.keep_prev:
        for w in works:
            w.wait()
    COMM.keep_prev = COMM.keep_cur
    COMM.keep_cur = []
    if final:
        release_unit_sends(final=False)


# =============================================================================
# Dedicated P2P communicator creation + eager all-pair warm-up
# =============================================================================
def make_relay_groups(nccl_ctas: str = "0") -> None:
    """Create dedicated relay P2P communicator(s) and connect every pair eagerly."""
    if not dist.is_initialized():
        return
    if COMM.group is not None:
        return

    if isinstance(nccl_ctas, int):
        ctas_list = [nccl_ctas]
    else:
        ctas_list = [int(x) for x in str(nccl_ctas).split(",") if x.strip()] or [0]
    backend = dist.get_backend()
    is_nccl = backend == "nccl"

    for ctas in ctas_list:
        opts = None
        if is_nccl and ctas > 0:
            try:
                opts = dist.ProcessGroupNCCL.Options()
                opts.config.min_ctas = 1
                opts.config.max_ctas = ctas
            except (AttributeError, TypeError) as e:
                print(
                    f"[relay] no CTA cap ({type(e).__name__}: {e}); "
                    f"communicator ctas={ctas} not created",
                    flush=True,
                )
                continue
        COMM.groups[ctas] = dist.new_group(backend=backend, pg_options=opts)

    if not COMM.groups:
        COMM.groups[0] = dist.new_group(backend=backend)
    COMM.group = COMM.groups.get(ctas_list[0]) or next(iter(COMM.groups.values()))

    # Warm up the communicator on every rank and connect every P2P pair upfront
    # so lazy NCCL pair creation cannot deadlock against FSDP collectives later.
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if is_nccl
        else torch.device("cpu")
    )
    world, me = dist.get_world_size(), dist.get_rank()
    peers = [r for r in range(world) if r != me]
    for g in COMM.groups.values():
        t = torch.zeros(1, device=dev)
        dist.all_reduce(t, group=g)
        if peers:
            snd = torch.zeros(len(peers), device=dev)
            rcv = torch.empty(len(peers), device=dev)
            ops = [
                dist.P2POp(dist.isend, snd[i : i + 1], p, group=g)
                for i, p in enumerate(peers)
            ]
            ops += [
                dist.P2POp(dist.irecv, rcv[i : i + 1], p, group=g)
                for i, p in enumerate(peers)
            ]
            for w in dist.batch_isend_irecv(ops):
                w.wait()
        if is_nccl:
            torch.cuda.synchronize()


# =============================================================================
# Optional hang watchdog + NCCL flight recorder dump
# =============================================================================
def _arm_hang_dump() -> None:
    fault = _HANG.get("fault")
    if fault is None:
        return
    fault.cancel_dump_traceback_later()
    _HANG["fh"].write(f"#ARM {time.time():.3f} step {COMM.p2p_step}\n")
    fault.dump_traceback_later(_HANG["s"], repeat=True, file=_HANG["fh"])


def _works_done(works):
    return [
        getattr(getattr(w, "work", w), "is_completed", lambda: None)()
        for w in works or ()
    ]


def _fr_lines(limit: int = 40) -> list[str]:
    import pickle

    fr = pickle.loads(
        torch._C._distributed_c10d._dump_nccl_trace(
            includeCollectives=True, includeStackTraces=False, onlyActive=True
        )
    )
    cfg = fr.get("pg_config", {})
    out = []
    for pid, st in sorted(fr.get("pg_status", {}).items(), key=lambda kv: int(kv[0])):
        if st.get("last_enqueued_collective") != st.get("last_completed_collective"):
            out.append(
                f"  FR pg {pid}: collective enqueued {st.get('last_enqueued_collective')} "
                f"started {st.get('last_started_collective')} "
                f"completed {st.get('last_completed_collective')}"
            )
    ents = fr.get("entries", [])
    is_p2p = [
        str(e.get("profiling_name", "")).startswith(
            ("nccl:send", "nccl:recv", "nccl:coalesced")
        )
        for e in ents
    ]
    coll = [e for e, p in zip(ents, is_p2p) if not p]
    p2p = [e for e, p in zip(ents, is_p2p) if p]
    keep = (
        coll
        if len(coll) <= limit
        else coll[: limit // 2] + [None] + coll[-(limit - limit // 2) :]
    )
    out.append(
        f"  FR {len(ents)} unfinished entries: {len(coll)} collectives, "
        f"{min(8, len(p2p))}/{len(p2p)} p2p"
    )
    for e in keep + p2p[-8:]:
        if e is None:
            out.append(f"   ... {len(coll) - limit} more collectives ...")
            continue
        pg = e.get("process_group")
        name, desc = (
            (pg[0], pg[1]) if isinstance(pg, (tuple, list)) and len(pg) > 1 else (pg, "")
        )
        ranks = str(cfg.get(name, {}).get("ranks", "?"))
        out.append(
            f"   {e.get('state')} pg {e.get('pg_id')} {desc} ranks {ranks[:48]} "
            f"seq c{e.get('collective_seq_id')}/p{e.get('p2p_seq_id')} "
            f"{e.get('profiling_name')} in {str(e.get('input_sizes'))[:60]}"
        )
    return out


def _hang_watch() -> None:
    s = _HANG["s"]
    last_step, since, dumped = None, time.time(), 0.0
    while True:
        time.sleep(s / 2)
        step, now = COMM.p2p_step, time.time()
        if step != last_step:
            last_step, since, dumped = step, now, now
            continue
        if now - dumped < s:
            continue
        try:
            tr = list(TRACE)
            gpu = next(
                (
                    i
                    for i in range(len(tr) - 1, -1, -1)
                    if tr[i].get("ev") is not None and tr[i]["ev"].query()
                ),
                -1,
            )
            out = [
                f"#WATCH {now:.3f} step {step} stalled {now - since:.0f}s, "
                f"trace={len(tr)}, gpu_done={gpu}"
            ]
            for i in range(max(0, min(gpu, len(tr) - 12) - 4), len(tr)):
                e = tr[i]
                out.append(
                    f"  {'G' if i <= gpu else '.'} {i:5d} {e['t']:.3f} {e['kind']} {e['key']}"
                )
            for key, works in list(COMM.pending.items()):
                out.append(f"  fwd recv {key}: done {_works_done(works)}")
            for key, rec in sorted(V6.rec.items()):
                out.append(
                    f"  v6 {key}: posted {rec['posted']} consumed {rec['consumed']} "
                    f"pending {rec['pending']} recv_only {rec['recv_only']} "
                    f"done {_works_done(rec.get('works'))}"
                )
            if dist.is_initialized() and dist.get_backend() == "nccl":
                try:
                    out.extend(_fr_lines())
                except Exception as e:
                    out.append(f"  FR error {type(e).__name__}: {e}")
            _HANG["fh"].write("\n".join(out) + "\n")
            _HANG["fh"].flush()
        except Exception as e:
            _HANG["fh"].write(f"#WATCH error {type(e).__name__}: {e}\n")
        dumped = now


def setup_diagnostics(cfg: RelayConfig) -> None:
    """Enable optional P2P logging and hang watchdog from ``RelayConfig``."""
    if not dist.is_initialized():
        return
    rank = dist.get_rank()
    if cfg.p2p_log_dir and COMM.p2p_fh is None:
        os.makedirs(cfg.p2p_log_dir, exist_ok=True)
        COMM.p2p_fh = open(
            os.path.join(cfg.p2p_log_dir, f"p2p_r{rank}.txt"), "a", buffering=1
        )
    if cfg.hang_dump_s > 0 and "fh" not in _HANG:
        hdir = cfg.p2p_log_dir or cfg.trace_dir or "."
        os.makedirs(hdir, exist_ok=True)
        _HANG["fh"] = open(
            os.path.join(hdir, f"stacks_r{rank}.txt"), "a", buffering=1
        )
        _HANG["s"] = cfg.hang_dump_s
        if cfg.hang_fault:
            import faulthandler

            _HANG["fault"] = faulthandler
        threading.Thread(target=_hang_watch, name="relay-hang-watch", daemon=True).start()
