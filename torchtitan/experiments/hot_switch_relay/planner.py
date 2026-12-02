# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pure-Python cross-group Layer Relay planner & schedule builder.

Zero PyTorch dependency: runs identically on every rank to compute a global
per-layer sample owner table ``owner[l][sid] -> group_index`` and per-rank
execution/P2P schedule ``RankSchedule``.

Included optimizations from the production layer-relay stack:
- N-layer chain makespan lower bound (``lb_identical``)
- Same-SP-class target makespan search (``relay_search`` / ``plan_relay_class``)
- Same-node receiver locality preference (``topo=True``)
- Optional two-sample tail-swap fallback (``allow_swap`` / ``no_swap``)
- Time-mirrored odd FSDP units (``relaym``: zero transfer at unit boundaries)
- Per-microbatch plan selector with communication-overhead term (``choose_plan``
  & ``plan_score``), including ragged window support
- ``sendfirst`` / ``localfirst`` per-layer compute ordering
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

EPS = 1e-9

# Sentinel segment id for a group's stationary samples (packed together).
S0 = -1

# Reference empirical cost constants (for parity with v1 hot-switch cost).
EMP_A, EMP_B, EMP_C = 7706.03421944, 6528.86747592, 351.14154099


def emp_cost(length: float) -> float:
    return max(1.0, EMP_A * length * length / 1e10 + EMP_B * length / 1e5 + EMP_C)


def parse_cost_ql(raw: str | None) -> tuple[float, float] | None:
    """Parse ``"q,l"`` quadratic+linear cost override ``q * L^2 + l * L``."""
    raw = (raw or "").strip()
    if not raw:
        return None
    parts = [float(x) for x in raw.split(",")]
    if len(parts) != 2 or parts[0] < 0 or parts[1] < 0 or parts[0] + parts[1] <= 0:
        raise ValueError(
            f"cost_ql={raw!r}: expected 'q,l' with q, l >= 0 and not both 0"
        )
    return parts[0], parts[1]


def lb_identical(p_list: Sequence[float], machines: int, n_layers: int) -> float:
    """Lower bound of a unit's makespan on identical machines for N-layer chains."""
    if machines <= 0 or not p_list:
        return 0.0
    tasks = sorted((p for p in p_list for _ in range(n_layers)), reverse=True)
    avg = sum(tasks) / machines
    chain = n_layers * max(p_list)
    count = 0.0
    k = 1
    while k * machines + 1 <= len(tasks):
        top = tasks[: k * machines + 1]
        count = max(count, sum(top[-(k + 1) :]))
        k += 1
    return max(avg, chain, count)


def _place_tail(
    p: float,
    n_layers: int,
    x: int,
    cap: dict[int, float],
    near=None,
    intra_only: bool = False,
):
    layers = list(range(n_layers - x, n_layers))
    left = dict(cap)
    segs, used, i = [], {}, 0
    while i < len(layers):
        key = (
            (lambda r: (not near(r), -left[r], r))
            if near
            else (lambda r: (-left[r], r))
        )
        rs = [
            r
            for r in sorted(left, key=key)
            if left[r] >= p - EPS and (not intra_only or (near is not None and near(r)))
        ]
        if not rs:
            return None
        r = rs[0]
        y = min(len(layers) - i, int(math.floor((left[r] + EPS) / p)))
        segs.append((layers[i], layers[i + y - 1], r))
        left[r] -= y * p
        used[r] = used.get(r, 0.0) + y * p
        i += y
    return segs, used


def _best_swap(
    blocks,
    cuts,
    cap,
    h: int,
    deficit: float,
    n_layers: int,
    near=None,
    intra_only: bool = False,
):
    best = None
    for r in sorted(cap):
        if cap[r] <= EPS:
            continue
        if intra_only and (near is None or not near(r)):
            continue
        for a, pa in blocks[h]:
            if a in cuts:
                continue
            for b, pb in blocks[r]:
                if b in cuts or pb >= pa - EPS:
                    continue
                d = pa - pb
                xs = int(math.ceil((deficit - EPS) / d))
                if xs < 1 or xs > n_layers - 1 or xs * d > cap[r] + EPS:
                    continue
                key = (not near(r) if near else False, xs * d - deficit, xs, a, b, r)
                if best is None or key < best[0]:
                    best = (key, (r, (a, pa), (b, pb), xs))
    return best[1] if best else None


def plan_relay_class(
    blocks: dict[int, list[tuple[int, float]]],
    n_layers: int,
    target: float,
    same_node=None,
    allow_swap: bool = True,
    intra_node_only: bool = False,
):
    """Plan tail hand-offs within one same-SP class to meet ``target`` makespan.

    Heavy groups hand tail segments of one sample to light groups (a tail may
    be split across multiple light groups).  When ``allow_swap=True``, falls
    back to swapping tails of two samples when no single sample can be cut
    finely enough.
    """
    load = {g: n_layers * sum(p for _, p in bl) for g, bl in blocks.items()}
    cap = {g: target - load[g] for g in blocks if load[g] < target - EPS}
    cuts: dict[int, tuple[int, list[tuple[int, int, int]]]] = {}
    for h in sorted(
        [g for g in blocks if load[g] > target + EPS],
        key=lambda g: (-load[g], g),
    ):
        deficit = load[h] - target
        avail = sorted(blocks[h], key=lambda t: (t[1], t[0]))
        while deficit > EPS:
            cand = [t for t in avail if t[0] not in cuts]
            if not cand or n_layers < 2:
                return None
            fit = [t for t in cand if (n_layers - 1) * t[1] >= deficit - EPS]
            bid, p = fit[0] if fit else cand[-1]
            x = min(n_layers - 1, int(math.ceil((deficit - EPS) / p)))
            near = (lambda r, h=h: same_node(h, r)) if same_node else None
            placed = _place_tail(p, n_layers, x, cap, near, intra_only=intra_node_only)
            if placed is None:
                sw = (
                    _best_swap(
                        blocks,
                        cuts,
                        cap,
                        h,
                        deficit,
                        n_layers,
                        near=near,
                        intra_only=intra_node_only,
                    )
                    if allow_swap
                    else None
                )
                if sw is None:
                    return None
                r, (a, pa), (b, pb), xs = sw
                cuts[a] = (h, [(n_layers - xs, n_layers - 1, r)])
                cuts[b] = (r, [(n_layers - xs, n_layers - 1, h)])
                cap[r] -= xs * (pa - pb)
                deficit -= xs * (pa - pb)
                continue
            segs, used = placed
            for r, dc in used.items():
                cap[r] -= dc
            cuts[bid] = (h, segs)
            deficit -= x * p
    return cuts


def _same_node_fn(groups, ranks_per_node: int = 8):
    def node(gi: int):
        r0, sp, _ = groups[gi]
        return r0 // ranks_per_node if sp <= ranks_per_node else None

    return lambda a, b: node(a) is not None and node(a) == node(b)


def relay_search(
    w: dict[int, float],
    groups: Sequence[tuple[int, int, Sequence[int]]],
    n_layers: int,
    step: float = 0.0025,
    max_steps: int = 800,
    topo: bool = False,
    allow_swap: bool = True,
    ranks_per_node: int = 8,
    intra_node_only: bool = False,
    shard_size: int = 0,
) -> dict[int, tuple[int, list[tuple[int, int, int]]]]:
    """Scan unit target upward from the lower bound per SP-size class.

    Args:
        w: ``{sid: per_sample_cost}``
        groups: ``[(r0, sp, [sid, ...]), ...]``
        n_layers: planner window length in layers.
        topo: prefer receivers on the same node when capacity ties.
        allow_swap: allow two-sample tail swap fallback.
        intra_node_only: only allow same-node receivers (zero cross-node IB traffic).
        shard_size: if > 0, restrict transfers to groups within the same
            ``r0 // shard_size`` HSDP shard domain.

    Returns:
        ``cuts`` mapping ``sid -> (home_gi, [(l0, l1, dst_gi), ...])`` with
        layer indices relative to the unit ``[0, n_layers)``.
    """
    classes: dict[tuple[int, int], list[int]] = {}
    for gi, (r0, sp, _) in enumerate(groups):
        dom = (r0 // shard_size) if (shard_size and shard_size > 0) else 0
        classes.setdefault((sp, dom), []).append(gi)
    all_cuts: dict[int, tuple[int, list[tuple[int, int, int]]]] = {}
    same_node = _same_node_fn(groups, ranks_per_node) if (topo or intra_node_only) else None
    for cls_key in sorted(classes):
        gids = classes[cls_key]
        blocks = {gi: [(sid, w[sid] / sp) for sid in groups[gi][2]] for gi in gids}
        loads = {gi: n_layers * sum(p for _, p in bl) for gi, bl in blocks.items()}
        t_static = max(loads.values()) if loads else 0.0
        plist = [x for bl in blocks.values() for _, x in bl]
        lb = lb_identical(plist, len(gids), n_layers) if plist else 0.0
        if n_layers < 2 or lb >= t_static - EPS:
            continue
        for k in range(max_steps):
            target = lb * (1.0 + step * k)
            if target >= t_static - EPS:
                break
            c = plan_relay_class(
                blocks,
                n_layers,
                target,
                same_node,
                allow_swap,
                intra_node_only=intra_node_only,
            )
            if c is not None:
                all_cuts.update(c)
                break
    return all_cuts


def unit_owner(
    cuts: dict,
    groups: Sequence[tuple[int, int, Sequence[int]]],
    n_layers: int,
    mirror_odd: bool = False,
) -> list[dict[int, int]]:
    home = {sid: gi for gi, (_, _, sids) in enumerate(groups) for sid in sids}
    own = [dict(home) for _ in range(n_layers)]
    for sid, (_, segs) in cuts.items():
        for l0, l1, gi in segs:
            for l in range(l0, l1 + 1):
                own[l][sid] = gi
    return own[::-1] if mirror_odd else own


def owner_table(
    cuts: dict,
    groups: Sequence[tuple[int, int, Sequence[int]]],
    n_layers: int,
    total_layers: int,
    mode: str,
) -> list[dict[int, int]]:
    """Build ``owner[l][sid]`` across all ``total_layers`` layers.

    - ``relaym`` / ``notransfer``: odd units are time-mirrored so no transfer
      occurs at any unit boundary.
    - ``relay``: identical table per unit (samples return home every unit).
    - ``split`` / ``static``: always home.
    """
    out: list[dict[int, int]] = []
    for l in range(total_layers):
        u, li = divmod(l, n_layers)
        if mode in ("relaym", "relay", "notransfer"):
            own = unit_owner(
                cuts,
                groups,
                n_layers,
                mirror_odd=(mode in ("relaym", "notransfer") and u % 2 == 1),
            )[li]
        else:
            own = unit_owner({}, groups, n_layers)[li]
        out.append(own)
    return out


def make_plan(
    groups: Sequence[tuple[int, int, Sequence[int]]],
    cost: dict[int, float],
    n_layers: int,
    total_layers: int,
    mode: str,
    topo: bool = False,
    allow_swap: bool = True,
    ranks_per_node: int = 8,
    intra_node_only: bool = False,
    shard_size: int = 0,
):
    cuts = (
        relay_search(
            cost,
            groups,
            n_layers,
            topo=topo,
            allow_swap=allow_swap,
            ranks_per_node=ranks_per_node,
            intra_node_only=intra_node_only,
            shard_size=shard_size,
        )
        if mode in ("relaym", "relay", "split", "notransfer")
        else {}
    )
    owner = owner_table(cuts, groups, n_layers, total_layers, mode)
    split = sorted(cuts) if mode == "split" else ()
    return cuts, owner, split


@dataclass
class RankSchedule:
    """Per-rank per-layer compute order and boundary P2P lists."""

    gi: int
    lane: int
    n_layers: int
    total_layers: int
    moving_home: list[int]
    incoming: list[int]
    stationary: list[int]
    compute: list[list[int]]
    sends: list[list[tuple[int, int]]]
    recvs: list[list[tuple[int, int]]]
    post_after: list[int | None]


def build_rank_schedule(
    groups: Sequence[tuple[int, int, Sequence[int]]],
    owner: Sequence[dict[int, int]],
    rank: int,
    n_layers: int,
    policy: str = "sendfirst",
    split_sids: Sequence[int] = (),
) -> RankSchedule:
    """Convert global ``owner`` table into one rank's compute and P2P schedule."""
    L = len(owner)
    gi = next(i for i, (r0, sp, _) in enumerate(groups) if r0 <= rank < r0 + sp)
    r0, sp, mine = groups[gi]
    lane = rank - r0
    home = {sid: g for g, (_, _, sids) in enumerate(groups) for sid in sids}
    moving = sorted(
        {sid for sid in mine if any(owner[l][sid] != gi for l in range(L))}
        | {sid for sid in split_sids if home[sid] == gi}
    )
    incoming = sorted(
        {
            sid
            for l in range(L)
            for sid, g in owner[l].items()
            if g == gi and home[sid] != gi
        }
    )
    stationary = [sid for sid in mine if sid not in set(moving)]
    singles = moving + incoming

    compute: list[list[int]] = []
    sends: list[list[tuple[int, int]]] = []
    recvs: list[list[tuple[int, int]]] = []
    post_after: list[int | None] = []

    for l in range(L):
        nl = (l + 1) % L
        held = [s for s in singles if owner[l][s] == gi]
        prev_held = {s for s in singles if owner[(l - 1) % L][s] == gi}
        out = sorted(s for s in held if owner[nl][s] != gi)
        inc_next = sorted(s for s in singles if owner[nl][s] == gi and owner[l][s] != gi)
        retained = [s for s in held if s in prev_held or l == 0]
        arrived = [s for s in held if s not in retained]
        local = [S0] if stationary else []
        if policy == "sendfirst":
            order = (
                [s for s in retained if s in out]
                + local
                + [s for s in retained if s not in out]
                + [s for s in arrived if s in out]
                + [s for s in arrived if s not in out]
            )
            post = [s for s in order if s in out][-1] if out else None
        else:
            order = local + retained + arrived
            post = order[-1] if order else None
        compute.append(order)
        sends.append([(s, groups[owner[nl][s]][0] + lane) for s in out])
        recvs.append([(s, groups[owner[l][s]][0] + lane) for s in inc_next])
        post_after.append(post)

    return RankSchedule(
        gi=gi,
        lane=lane,
        n_layers=n_layers,
        total_layers=L,
        moving_home=moving,
        incoming=incoming,
        stationary=stationary,
        compute=compute,
        sends=sends,
        recvs=recvs,
        post_after=post_after,
    )


# =============================================================================
# Per-microbatch plan selector with communication-overhead term
# =============================================================================
SEL_DEFAULTS = {
    "kappa": 1.0,
    "s_per_unit": 5.49e-5,
    "s0": 1.438,
    "s_per_gb": 0.121,
    "inter_mult": 1.0,
    "extra_call_s": 0.0,
    "min_theory": 0.0,
    "mu": 0.02,
    "t": 0.007,
    "win": (2, 4),
    "force": 0.0,
    "ragged": 0.0,
}


def sel_config(raw: str | dict | None = None) -> dict:
    """Parse ``"key=value,..."`` or dict overrides onto ``SEL_DEFAULTS``."""
    cfg = dict(SEL_DEFAULTS)
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k not in cfg:
                raise ValueError(
                    f"sel_cfg: bad key {k!r} (valid keys: {sorted(cfg)})"
                )
            if k == "win" and isinstance(v, str):
                cfg[k] = tuple(int(x) for x in v.replace(",", "+").split("+"))
            elif k == "win":
                cfg[k] = tuple(int(x) for x in v)
            else:
                cfg[k] = float(v)
        return cfg
    raw = (raw or "").strip()
    for item in (x.strip() for x in raw.split(",")):
        if not item:
            continue
        k, _, v = item.partition("=")
        if k not in cfg or not v:
            raise ValueError(
                f"sel_cfg: bad item {item!r} (valid keys: {sorted(cfg)})"
            )
        cfg[k] = tuple(int(x) for x in v.split("+")) if k == "win" else float(v)
    return cfg


def attnres_layout_after(layers_done: int, block_size: int) -> tuple[int, bool]:
    """``(#history_entries, has_partial)`` after ``layers_done`` blocks.

    ``block_size <= 0`` represents a standard single residual stream
    (1 tensor, no partial), as in Llama3 / Qwen3 / H3.
    """
    if block_size <= 0:
        return 1, False
    residual = 2 * layers_done
    n_hist = 1 + residual // block_size
    partial = residual % block_size != 0 and layers_done > 0
    return n_hist, partial


def hist_entries(layers_done: int, block_size: int) -> int:
    n_hist, partial = attnres_layout_after(layers_done, block_size)
    return n_hist + (1 if partial else 0)


def plan_score(
    groups: Sequence[tuple[int, int, Sequence[int]]],
    cost: dict[int, float],
    tokens: dict[int, int],
    cuts: dict,
    n_layers: int,
    total: int,
    block_size: int,
    hidden: int,
    cfg: dict,
    elem: int = 2,
    ranks_per_node: int = 8,
) -> tuple[float, float, float]:
    """Return ``(score, theory_gain, exposed_gb)`` for one ``relaym`` plan."""
    owner = owner_table(cuts, groups, n_layers, total, "relaym")
    home = {sid: gi for gi, (_, _, sids) in enumerate(groups) for sid in sids}
    same_node = _same_node_fn(groups, ranks_per_node)
    n_g = len(groups)
    crit_s = crit_p = 0.0
    post = [0.0] * n_g
    for w0 in range(0, total, n_layers):
        lw, ls = [0.0] * n_g, [0.0] * n_g
        for l in range(w0, min(total, w0 + n_layers)):
            for sid, g in owner[l].items():
                p = cost[sid] / groups[home[sid]][1]
                lw[g] += p
                ls[home[sid]] += p
        crit_p += max(lw)
        crit_s += max(ls)
        post = [max(a, x) for a, x in zip(post, lw)]
    top = max(post) if post else 0.0
    tight = {g for g in range(n_g) if top - post[g] <= cfg["mu"] * top + EPS}
    inter_mult = float(cfg.get("inter_mult", 1.0))
    gb = 0.0
    handoff_layers: set[tuple[int, int]] = set()
    for sid, g0 in home.items():
        prev = g0
        for l in range(total + 1):
            cur = owner[l][sid] if l < total else g0
            if cur != prev:
                if l > 0:
                    handoff_layers.add((prev, l - 1))
                if l < total:
                    handoff_layers.add((cur, l))
                if cur in tight:
                    w_net = 1.0 if same_node(prev, cur) else inter_mult
                    gb += (
                        w_net
                        * 2.0
                        * hist_entries(l, block_size)
                        * tokens.get(sid, 0)
                        / groups[g0][1]
                        * hidden
                        * elem
                        / 1e9
                    )
            prev = cur
    theory = 1.0 - crit_p / crit_s if crit_s > 0 else 0.0
    if theory < float(cfg.get("min_theory", 0.0)) and not cfg.get("force"):
        return -1.0, theory, gb
    est = cfg["s0"] + cfg["s_per_unit"] * crit_s
    # Per-group worst-case extra split-packing block calls (under co-resident repacking)
    extra_per_g: dict[int, int] = {}
    for g, _l in handoff_layers:
        extra_per_g[g] = extra_per_g.get(g, 0) + 1
    max_extra_calls = max(extra_per_g.values()) if extra_per_g else 0
    call_pen = float(cfg.get("extra_call_s", 0.0)) * max_extra_calls
    return cfg["kappa"] * theory - (cfg["s_per_gb"] * gb + call_pen) / est, theory, gb


def choose_plan(
    groups: Sequence[tuple[int, int, Sequence[int]]],
    cost: dict[int, float],
    tokens: dict[int, int],
    total: int,
    block_size: int,
    hidden: int,
    cfg: dict,
    topo: bool = False,
    allow_swap: bool = True,
    ranks_per_node: int = 8,
    intra_node_only: bool = False,
    shard_size: int = 0,
):
    """Select the best window among ``cfg["win"]`` or return ``0`` (= static)."""
    scores: dict[int, tuple[float, float, float]] = {}
    plans: dict[int, dict] = {}
    for n in cfg["win"]:
        if n < 2 or (total % n and not cfg.get("ragged")):
            continue
        plans[n] = relay_search(
            cost,
            groups,
            n,
            topo=topo,
            allow_swap=allow_swap,
            ranks_per_node=ranks_per_node,
            intra_node_only=intra_node_only,
            shard_size=shard_size,
        )
        scores[n] = plan_score(
            groups,
            cost,
            tokens,
            plans[n],
            n,
            total,
            block_size,
            hidden,
            cfg,
            ranks_per_node=ranks_per_node,
        )
    if not scores:
        return 0, {}, scores
    best = max(scores, key=lambda n: (round(scores[n][0], 6), n))
    if scores[best][0] < cfg["t"] and not cfg["force"]:
        return 0, {}, scores
    return best, plans[best], scores


def plan_stats(
    groups: Sequence[tuple[int, int, Sequence[int]]],
    cost: dict[int, float],
    owner: Sequence[dict[int, int]],
    ranks_per_node: int = 8,
) -> dict[str, float | int]:
    """Per-group load imbalance before and after relay (``delta = max / mean - 1``)."""
    L = len(owner)
    home = {sid: g for g, (_, _, sids) in enumerate(groups) for sid in sids}
    same_node = _same_node_fn(groups, ranks_per_node)
    before = [L * sum(cost[s] for s in sids) / sp for _, sp, sids in groups]
    after = [0.0] * len(groups)
    off = 0
    per_layer_deltas: list[float] = []
    for own in owner:
        layer_load = [0.0] * len(groups)
        for sid, g in own.items():
            c_g = cost[sid] / groups[g][1]
            after[g] += c_g
            layer_load[g] += c_g
            off += int(g != home[sid])
        l_mean = sum(layer_load) / len(layer_load) if layer_load else 1.0
        per_layer_deltas.append(max(layer_load) / l_mean - 1.0 if l_mean > 0 else 0.0)
    handoffs = 0
    cross_node = 0
    for sid, g0 in home.items():
        prev = g0
        for l in range(L + 1):
            cur = owner[l][sid] if l < L else g0
            if cur != prev:
                handoffs += 1
                if not same_node(prev, cur):
                    cross_node += 1
            prev = cur
    mean = sum(before) / len(before) if before else 1.0
    return {
        "delta_before": max(before) / mean - 1.0 if mean > 0 else 0.0,
        "delta_after": max(after) / mean - 1.0 if mean > 0 else 0.0,
        "per_layer_delta_after": (
            sum(per_layer_deltas) / len(per_layer_deltas) if per_layer_deltas else 0.0
        ),
        "moving": len(
            {sid for own in owner for sid, g in own.items() if g != home[sid]}
        ),
        "offhome_frac": off / max(1, L * len(home)),
        "handoffs_total": handoffs,
        "cross_node_frac": cross_node / max(1, handoffs) if handoffs > 0 else 0.0,
    }
