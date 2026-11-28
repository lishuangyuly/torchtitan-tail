# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""5-pass numerical gate for Layer Relay training.

Runs the exact same micro-batch on the exact same weights five times:
``relay_a -> static_a -> static_b -> split -> relay_b``, comparing per-group
gradients through low-overhead random sketches (no gradient copies retained):

- ``floor``:    ``static_a`` vs ``static_b`` and ``relay_a`` vs ``relay_b``
                (run-to-run nondeterminism floor)
- ``segment``:  ``static_a`` vs ``split`` (re-segmentation rounding alone,
                moving samples run as separate calls at home, no P2P)
- ``transfer``: ``split`` vs ``relay_a``/``relay_b`` (P2P transport error)
- ``total``:    ``static_a`` vs ``relay_b``

A dropped or doubled gradient moves a layer group by >= several 1e-2; numerical
rounding stays ~1e-3 (or ~1e-6 in fp32).  The gate passes when:
1. All pass losses agree with ``static_a`` within ``loss_tol`` (default 1e-5).
2. No parameter group differs from ``static_a`` by ``total_tol`` (default 5e-2).
3. No group's ``transfer`` exceeds ``max(3 * max(segment, floor_s, floor_r), transfer_floor)``.
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from typing import Callable

import torch
import torch.distributed as dist

from .comm import RUNTIME

_K = 4
_UNIT_BLOCK_RE = re.compile(r"^(?:layers|blocks)\.(\d+)\.blocks\.(\d+)\.")


def _group_of(name: str, n_layers: int) -> tuple[str, int]:
    m = _UNIT_BLOCK_RE.match(name)
    if not m:
        return name.split(".", 1)[0], -1
    layer = int(m.group(1)) * n_layers + int(m.group(2))
    rest = name[m.end() :]
    if "router" in rest:
        kind = "blk.router"
    elif "attnres" in rest:
        kind = "blk.attnres"
    elif any(tok in rest for tok in ("mlp", "ffn", "expert", "w1", "w2", "w3")):
        kind = "blk.mlp"
    elif any(tok in rest for tok in ("attn", "wq", "wk", "wv", "wo", "qkv", "proj")):
        kind = "blk.attn"
    else:
        kind = "blk.other"
    return kind, layer


def canonical_name(name: str, n_layers: int) -> str:
    """Map ``layers.<unit>.blocks.<j>.<rest>`` to depth-independent ``layers.<l>.<rest>``."""
    m = _UNIT_BLOCK_RE.match(name)
    if not m:
        return name
    layer = int(m.group(1)) * n_layers + int(m.group(2))
    return f"layers.{layer}.{name[m.end() :]}"


@torch.no_grad()
def grad_sketch(
    model: torch.nn.Module,
    seed: int = 409,
    n_layers: int | None = None,
) -> tuple[list[str], torch.Tensor]:
    """Compute per-parameter random sketches ``[|g|^2, <g, r_1>, ..., <g, r_K>]`` summed over ranks."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    names: list[str] = []
    rows: list[torch.Tensor | None] = []
    dev: torch.device | None = None
    for i, (name, p) in enumerate(model.named_parameters()):
        g = p.grad
        names.append(name)
        if g is None:
            rows.append(None)
            continue
        gl = g.to_local() if hasattr(g, "to_local") else g
        gl = gl.detach().reshape(-1).float()
        dev = gl.device
        row = torch.zeros(1 + _K, dtype=torch.float64, device=dev)
        row[0] = gl.double().square().sum()
        gen = torch.Generator(device=dev)
        key = zlib.crc32(canonical_name(name, n_layers).encode()) if n_layers else i
        gen.manual_seed((seed * 1000003 + key * 7919 + rank * 104729) % (2**62))
        for k in range(_K):
            r = torch.randn(gl.numel(), generator=gen, device=dev, dtype=torch.float32)
            row[1 + k] = torch.dot(gl, r).double()
        rows.append(row)
    if dev is None:
        dev = next(model.parameters()).device
    out = torch.stack(
        [
            r if r is not None else torch.zeros(1 + _K, dtype=torch.float64, device=dev)
            for r in rows
        ]
    )
    if dist.is_initialized():
        dist.all_reduce(out)
    return names, out


def compare_sketches(
    names: list[str], n_layers: int, a: torch.Tensor, b: torch.Tensor
) -> dict[str, float]:
    """Estimate relative gradient difference ``||g_b - g_a|| / ||g_a||`` per parameter group."""
    acc: dict[str, list[float]] = {}
    for name, ra, rb in zip(names, a.tolist(), b.tolist()):
        kind, layer = _group_of(name, n_layers)
        for key in (kind, f"layer{layer:02d}" if layer >= 0 else None):
            if key is None:
                continue
            s = acc.setdefault(key, [0.0, 0.0])
            s[0] += ra[0]
            s[1] += sum((xb - xa) ** 2 for xa, xb in zip(ra[1:], rb[1:])) / _K
    return {
        k: (
            math.sqrt(v[1]) / math.sqrt(v[0])
            if v[0] > 0
            else (0.0 if v[1] == 0 else math.inf)
        )
        for k, v in acc.items()
    }


@dataclass
class RelayGateResult:
    passed: bool
    bad: list[str]
    losses: dict[str, float]
    loss_rel: dict[str, float]
    floor_static: dict[str, float]
    floor_relay: dict[str, float]
    segment: dict[str, float]
    transfer: dict[str, float]
    total: dict[str, float]


def run_relay_gate(
    *,
    model: torch.nn.Module,
    fwd_bwd_fn: Callable[[], float],
    zero_grad_fn: Callable[[], None],
    first_loss: float | None = None,
    loss_tol: float = 1e-5,
    total_tol: float = 5e-2,
    transfer_floor: float = 1e-3,
    dump_path: str = "",
    verbose: bool = True,
) -> RelayGateResult:
    """Run the 5-pass numerical gate (``relay_a, static_a, static_b, split, relay_b``).

    Args:
        model: relay-installed model.
        fwd_bwd_fn: callable executing one forward+backward on the fixed micro-batch
            and returning the scalar global mean loss (float).
        zero_grad_fn: callable zeroing all model parameter gradients.
        first_loss: if the caller already ran the initial ``relay_a`` pass on the
            current gradients, pass its loss here; otherwise ``relay_a`` is run first.
    """
    rt = RUNTIME
    relay_mode = rt.mode
    n_layers = getattr(model, "_relay_n_layers", 1)
    rank0 = not dist.is_initialized() or dist.get_rank() == 0
    canon = n_layers if dump_path else None

    if first_loss is None:
        zero_grad_fn()
        rt.mode = rt.mode_lock = relay_mode
        try:
            first_loss = float(fwd_bwd_fn())
        finally:
            rt.mode, rt.mode_lock = relay_mode, None

    names, sk_a = grad_sketch(model, n_layers=canon)
    sketches: dict[str, torch.Tensor] = {"relay_a": sk_a}
    losses: dict[str, float] = {"relay_a": float(first_loss)}

    for tag, mode in (
        ("static_a", "static"),
        ("static_b", "static"),
        ("split", "split"),
        ("relay_b", relay_mode),
    ):
        zero_grad_fn()
        rt.mode = rt.mode_lock = mode
        try:
            loss_val = float(fwd_bwd_fn())
        finally:
            rt.mode, rt.mode_lock = relay_mode, None
        losses[tag] = loss_val
        sketches[tag] = grad_sketch(model, n_layers=canon)[1]

    floor_s = compare_sketches(names, n_layers, sketches["static_a"], sketches["static_b"])
    floor_r = compare_sketches(names, n_layers, sketches["relay_a"], sketches["relay_b"])
    seg = compare_sketches(names, n_layers, sketches["static_a"], sketches["split"])
    xfer_a = compare_sketches(names, n_layers, sketches["split"], sketches["relay_a"])
    xfer_b = compare_sketches(names, n_layers, sketches["split"], sketches["relay_b"])
    xfer = {k: max(xfer_a[k], xfer_b[k]) for k in xfer_a}
    total = compare_sketches(names, n_layers, sketches["static_a"], sketches["relay_b"])

    ls = losses["static_a"]
    denom = abs(ls) if abs(ls) > 1e-12 else 1.0
    loss_rel = {t: abs(v - ls) / denom for t, v in losses.items()}

    bad: list[str] = []
    for key in sorted(xfer):
        ref = max(seg.get(key, 0.0), floor_s.get(key, 0.0), floor_r.get(key, 0.0))
        if xfer[key] > max(3.0 * ref, transfer_floor):
            bad.append(f"transfer:{key}")
        if max(total.get(key, 0.0), seg.get(key, 0.0)) >= total_tol:
            bad.append(f"total:{key}")
    bad += [f"loss:{t}" for t, v in loss_rel.items() if v > loss_tol]

    if rank0 and verbose:
        print(
            "[relay-gate] loss "
            + " ".join(f"{t}={v:.6f}" for t, v in losses.items())
            + " | rel to static_a "
            + " ".join(f"{t} {v:.2e}" for t, v in loss_rel.items() if t != "static_a"),
            flush=True,
        )
        for key in sorted(xfer, key=lambda k: (k.startswith("layer"), k)):
            print(
                f"[relay-gate] {key:<14} floor {floor_s.get(key, 0.0):.2e}/{floor_r.get(key, 0.0):.2e}"
                f" segment {seg.get(key, 0.0):.2e} transfer {xfer[key]:.2e}"
                f" total {total.get(key, 0.0):.2e}",
                flush=True,
            )
        print(
            f"[relay-gate] VERDICT={'PASS' if not bad else 'FAIL'}"
            + (f" over: {','.join(bad)}" if bad else ""),
            flush=True,
        )
        if dump_path:
            torch.save(
                {
                    "names": [canonical_name(n, n_layers) for n in names],
                    "n_layers": n_layers,
                    "losses": losses,
                    "verdict": "PASS" if not bad else "FAIL",
                    "sketch": {t: s.detach().cpu() for t, s in sketches.items()},
                },
                dump_path,
            )
            print(f"[relay-gate] sketches saved to {dump_path}", flush=True)

    return RelayGateResult(
        passed=not bad,
        bad=bad,
        losses=losses,
        loss_rel=loss_rel,
        floor_static=floor_s,
        floor_relay=floor_r,
        segment=seg,
        transfer=xfer,
        total=total,
    )
