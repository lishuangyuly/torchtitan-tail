# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""v1 (legacy) FSDP Hot-Switch Solver: dynamic SP-size & DP-slot assignment.

Migrated cleanly from the original Hot-Switch scheduler without stage-2 e2e
cost-model dependencies.  Given one micro-batch of variable-length samples,
every DP rank runs the exact same deterministic solve:

1. Classify samples into "long" (``flops > outlier_threshold * avg_flops``)
   and "short".
2. Assign each long sample a power-of-two SP group size via DP borrowing,
   respecting head divisibility, DP divisibility, candidate SP sizes, and C5
   contiguous interval alignment ``[j * sp, (j + 1) * sp)``.
   Two-pass short reservation guarantees enough shorts remain for empty min-SP
   groups before greedily pre-packing spare capacity in long buckets.
3. Assign remaining short samples with min-heap LPT across empty min-SP groups
   (or globally over all groups when ``pack_shorts_into_long_buckets=False``).
4. Rebalance safety net: steal the smallest-flops sample from the heaviest
   surplus donor to fill any remaining empty bucket deterministically.
"""

from __future__ import annotations

import heapq
import logging
import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

logger = logging.getLogger(__name__)


@dataclass
class BucketAssignment:
    """Assignment result for a single DP rank within one micro-batch."""

    sample_indices: list[int] = field(default_factory=list)
    sp_size: int = 1
    dp_rank: int = 0
    fwd_flops: float = 0.0
    total_length: int = 0


# Reference empirical forward cost fit (optional cost_model="empirical_fwd").
_EMPIRICAL_FWD_A_PER_1E10 = 7706.03421944
_EMPIRICAL_FWD_B_PER_1E5 = 6528.86747592
_EMPIRICAL_FWD_CONST = 351.14154099

# Reference 8-bucket load profile used only when skew_gain > 0 for controlled
# imbalance sweeps.
_REF_GROUP_SHAPE = (
    553544,
    555701,
    629413,
    629748,
    657361,
    644885,
    652423,
    656048,
)


def nearest_power_of_2(n: int) -> int:
    """Round *up* to the nearest power of 2 (minimum 1)."""
    if n < 1:
        return 1
    return 1 << (n - 1).bit_length()


def estimate_empirical_fwd_cost(length: float) -> float:
    """Empirical quadratic + linear forward cost model."""
    cost = (
        _EMPIRICAL_FWD_A_PER_1E10 * (length * length / 1e10)
        + _EMPIRICAL_FWD_B_PER_1E5 * (length / 1e5)
        + _EMPIRICAL_FWD_CONST
    )
    return max(1.0, float(cost))


def compute_per_sample_weight(
    lengths: Sequence[int],
    *,
    cost_model_type: str = "quadratic",
    q: float = 1.0e-5,
    l: float = 1.0,
    sample_cost_fn: Callable[[int], float] | None = None,
) -> list[float]:
    """Compute per-sample scalar cost weights fed into ``hot_switch_solve``.

    Supported modes:
    - ``"length"``:        ``w_i = L_i``
    - ``"quadratic"``:     ``w_i = max(1.0, q * L_i^2 + l * L_i)``
    - ``"empirical_fwd"``: empirical quadratic+linear fit
    - ``sample_cost_fn``:  caller-supplied callable overrides the built-in formula
    """
    if sample_cost_fn is not None:
        return [max(1.0, float(sample_cost_fn(int(L)))) for L in lengths]
    if cost_model_type == "length":
        return [max(1.0, float(L)) for L in lengths]
    if cost_model_type == "quadratic":
        return [max(1.0, float(q * L * L + l * L)) for L in lengths]
    if cost_model_type == "empirical_fwd":
        return [estimate_empirical_fwd_cost(float(L)) for L in lengths]
    raise ValueError(f"Unsupported cost_model_type: {cost_model_type!r}")


def _slice_shape(shape: Sequence[int], g: int) -> list[int]:
    """Sample ``g`` buckets evenly from ``shape``."""
    n = len(shape)
    if g == n:
        return list(shape)
    if g > n:
        return [shape[i % n] for i in range(g)]
    if g <= 1:
        return [shape[0]] * max(g, 0)
    return [shape[round(i * (n - 1) / (g - 1))] for i in range(g)]


def _skew_weights(lpt_ranks: Sequence[int], skew_gain: float) -> dict[int, float] | None:
    """Mean-preserving per-bucket weights for controlled imbalance experiments.

    Returns ``None`` when ``skew_gain == 0.0`` (balanced production behavior).
    """
    if skew_gain == 0.0:
        return None
    if skew_gain < 0.0:
        raise ValueError(f"skew_gain must be >= 0, got {skew_gain}")
    ranks = sorted(lpt_ranks)
    if not ranks:
        return None
    shares = _slice_shape(_REF_GROUP_SHAPE, len(ranks))
    mean = sum(shares) / len(shares)
    weights: dict[int, float] = {}
    for r, s in zip(ranks, shares):
        w = 1.0 + skew_gain * (s / mean - 1.0)
        if w <= 0.0:
            raise ValueError(
                f"skew_gain {skew_gain} drives bucket {r} to non-positive weight {w:.3f}"
            )
        weights[r] = w
    return weights


def _fill_with_short_samples(
    short_indices: list[int],
    remained_flops: float,
    all_flops: Sequence[float],
    max_take: int | None = None,
) -> list[int]:
    """Greedily pack short samples into a long-sample bucket's spare capacity.

    Modifies ``short_indices`` in-place in a single O(N) partition pass.
    ``max_take`` bounds the number of selected shorts so the pool never drops
    below the reserved floor needed by empty min-SP groups in Step 3.
    """
    selected: list[int] = []
    kept: list[int] = []

    for idx in short_indices:
        if max_take is not None and len(selected) >= max_take:
            kept.append(idx)
            continue
        if all_flops[idx] <= remained_flops * 1.05:
            selected.append(idx)
            remained_flops -= all_flops[idx]
        else:
            kept.append(idx)

    short_indices[:] = kept
    return selected


def _rebalance_empty_ranks(
    all_buckets: list[BucketAssignment],
    lengths: Sequence[int],
    flops: Sequence[float],
) -> int:
    """Deterministic safety net: steal samples from overloaded donors into empties.

    Groups replicas by ``id(sample_indices)`` so SP-replicated buckets stay
    synchronized across all ranks in an SP group.  Deterministic across all DP
    ranks (tie-breaks strictly on smallest ``dp_rank``).
    """
    empty_buckets = [b for b in all_buckets if not b.sample_indices]
    if not empty_buckets:
        return 0

    empty_groups_by_id: dict[int, list[BucketAssignment]] = {}
    for b in empty_buckets:
        empty_groups_by_id.setdefault(id(b.sample_indices), []).append(b)
    empty_groups = sorted(
        empty_groups_by_id.values(),
        key=lambda g: min(r.dp_rank for r in g),
    )

    group_replicas: dict[int, list[BucketAssignment]] = {}
    for b in all_buckets:
        if not b.sample_indices:
            continue
        group_replicas.setdefault(id(b.sample_indices), []).append(b)

    donor_groups = [
        replicas
        for replicas in group_replicas.values()
        if len(replicas[0].sample_indices) > 1
    ]
    if not donor_groups:
        return 0

    donor_heap = [
        (-replicas[0].fwd_flops, replicas[0].dp_rank, replicas)
        for replicas in donor_groups
    ]
    heapq.heapify(donor_heap)

    filled = 0
    for empty_group in empty_groups:
        if not donor_heap:
            break

        _neg_flops, key_rank, replicas = heapq.heappop(donor_heap)
        rep = replicas[0]
        if len(rep.sample_indices) <= 1:
            continue

        sample_indices = rep.sample_indices
        min_pos = min(
            range(len(sample_indices)),
            key=lambda i: flops[sample_indices[i]],
        )
        stolen_idx = sample_indices.pop(min_pos)

        per_replica_flops = flops[stolen_idx] / rep.sp_size
        for r in replicas:
            r.fwd_flops -= per_replica_flops
            r.total_length -= lengths[stolen_idx]

        empty_group[0].sample_indices.append(stolen_idx)
        for eb in empty_group:
            eb.fwd_flops = flops[stolen_idx] / eb.sp_size
            eb.total_length = int(lengths[stolen_idx])
            filled += 1

        if len(rep.sample_indices) > 1:
            heapq.heappush(donor_heap, (-rep.fwd_flops, key_rank, replicas))

    return filled


def _available_min_sp_groups(
    remain_slots: Sequence[int],
    min_sp_size: int,
) -> list[tuple[int, int]]:
    """Return available aligned rank intervals for the minimum-SP LPT tier."""
    groups: list[tuple[int, int]] = []
    for left in range(0, len(remain_slots), min_sp_size):
        right = left + min_sp_size
        if min(remain_slots[left:right]) > 0:
            groups.append((left, right))
    return groups


def hot_switch_solve(
    lengths: Sequence[int],
    flops: Sequence[float],
    dp_world_size: int,
    all_possible_sp_sizes: Sequence[int],
    num_heads: int,
    outlier_threshold: float = 1.3,
    pack_shorts_into_long_buckets: bool = True,
    usp_ulysses_degree: int = 0,
    forced_sp: dict[int, int] | None = None,
    solver_variant: str = "shipping",
    skew_gain: float = 0.0,
) -> list[BucketAssignment]:
    """v1 FSDP Hot-Switch solver for a single micro-batch.

    Args:
        lengths: per-sample token counts (len = N).
        flops: per-sample forward cost estimate (same length as ``lengths``).
        dp_world_size: total DP world size.
        all_possible_sp_sizes: candidate SP sizes (powers of 2), e.g. ``[1, 2, 4, 8]``.
        num_heads: number of attention heads. Ulysses requires divisibility by
            ``min(sp_size, usp_ulysses_degree)`` (or ``sp_size`` if ``usp_ulysses_degree == 0``).
        outlier_threshold: samples with ``flops > threshold * avg_flops`` are "long".
        pack_shorts_into_long_buckets:
            If True (default), pre-pack shorts into each long sample's spare
            ``sp * avg - flops[long]`` budget during Step 2c, then LPT on
            remaining empty ranks.  If False, run global LPT over all ranks.
        usp_ulysses_degree: max Ulysses factor (0 = pure Ulysses).
        forced_sp: optional ``{sample_index: sp_size}`` override.
        solver_variant: ``"shipping"`` (default, short reserve + empty-rank rebalance),
            ``"nores"`` (drop reserve, keep rebalance), or ``"pre"`` (drop both).
        skew_gain: optional controlled imbalance injection (0.0 = off).

    Returns:
        List of ``BucketAssignment`` of length ``dp_world_size``, one per DP rank.
    """
    if solver_variant not in ("shipping", "nores", "pre"):
        raise ValueError(
            f"solver_variant must be 'shipping', 'nores', or 'pre', got {solver_variant!r}"
        )

    N = len(lengths)
    assert len(flops) == N
    assert dp_world_size >= 1
    assert usp_ulysses_degree >= 0
    sp_candidates = sorted(all_possible_sp_sizes)
    assert sp_candidates, "all_possible_sp_sizes must be non-empty"
    min_sp_size = sp_candidates[0]
    max_sp = sp_candidates[-1]
    assert min_sp_size >= 1
    assert dp_world_size % min_sp_size == 0

    min_head_parallel = (
        min(min_sp_size, usp_ulysses_degree)
        if usp_ulysses_degree > 0
        else min_sp_size
    )
    assert num_heads % min_head_parallel == 0, (
        f"num_heads ({num_heads}) must be divisible by min_head_parallel ({min_head_parallel})"
    )
    if min_sp_size > 1 and not pack_shorts_into_long_buckets:
        raise ValueError(
            "all_possible_sp_sizes with min SP > 1 requires "
            "pack_shorts_into_long_buckets=True"
        )

    all_buckets: list[BucketAssignment] = []

    # ── Step 0: edge case — no samples ────────────────────────────
    if N == 0:
        return [
            BucketAssignment(sp_size=min_sp_size, dp_rank=r)
            for r in range(dp_world_size)
        ]

    avg_flops = sum(flops) / dp_world_size

    # ── Step 1: classify samples ──────────────────────────────────
    threshold = outlier_threshold * avg_flops
    forced_sp = forced_sp or {}
    long_indices = sorted(
        [i for i in range(N) if flops[i] > threshold or i in forced_sp],
        key=lambda i: flops[i],
        reverse=True,
    )
    short_indices = sorted(
        [i for i in range(N) if flops[i] <= threshold and i not in forced_sp],
        key=lambda i: flops[i],
        reverse=True,
    )

    # ── Step 2: assign long samples (DP borrowing) ────────────────
    remain_slots = [1] * dp_world_size
    long_bucket_groups: list[list[BucketAssignment]] = []

    # Pass 1: choose sp_size + C5 aligned interval, consume slots (no pre-pack).
    long_alloc_info: list[tuple[int, int, int, int]] = []
    for idx in long_indices:
        ideal_sp = math.ceil(flops[idx] / avg_flops) if avg_flops > 0 else 1
        ideal_sp = max(min_sp_size, ideal_sp)
        sp_size = nearest_power_of_2(ideal_sp)
        sp_size = min(sp_size, max_sp)

        head_parallel_size = (
            min(sp_size, usp_ulysses_degree)
            if usp_ulysses_degree > 0
            else sp_size
        )
        while num_heads % head_parallel_size != 0 and sp_size > 1:
            sp_size //= 2
            head_parallel_size = (
                min(sp_size, usp_ulysses_degree)
                if usp_ulysses_degree > 0
                else sp_size
            )

        while dp_world_size % sp_size != 0 and sp_size > 1:
            sp_size //= 2

        while sp_size > min_sp_size and sp_size not in sp_candidates:
            sp_size //= 2

        if idx in forced_sp:
            sp_size = int(forced_sp[idx])
        elif min_sp_size > 1 and sp_size <= min_sp_size:
            short_indices.append(idx)
            continue

        # C5 aligned interval search (prefer high-rank intervals on ties).
        best_interval = None
        best_min_remain = -1
        num_intervals = dp_world_size // sp_size
        for j in range(num_intervals - 1, -1, -1):
            left = j * sp_size
            right = (j + 1) * sp_size
            min_remain = min(remain_slots[left:right])
            if min_remain > best_min_remain:
                best_min_remain = min_remain
                best_interval = (left, right)

        if best_interval is None or best_min_remain <= 0:
            short_indices.append(idx)
            continue

        left, right = best_interval
        for r in range(left, right):
            remain_slots[r] -= 1
        long_alloc_info.append((idx, sp_size, left, right))

    # Reserve at least one short per empty min-SP group before pre-packing.
    empty_ranks_count = sum(remain_slots)
    empty_groups_count = -(-empty_ranks_count // min_sp_size)
    short_reserve = min(empty_groups_count, len(short_indices))
    if solver_variant != "shipping":
        short_reserve = 0

    # Pass 2: pre-pack spare capacity and materialize long-sample buckets.
    for idx, sp_size, left, right in long_alloc_info:
        if pack_shorts_into_long_buckets:
            max_take = max(0, len(short_indices) - short_reserve)
            if max_take > 0:
                remained_flops_budget = sp_size * avg_flops - flops[idx]
                packed_short = _fill_with_short_samples(
                    short_indices,
                    remained_flops_budget,
                    flops,
                    max_take=max_take,
                )
            else:
                packed_short = []
        else:
            packed_short = []

        bucket_samples = [idx] + packed_short
        bucket_flops = sum(flops[i] for i in bucket_samples)
        bucket_length = sum(lengths[i] for i in bucket_samples)

        for r in range(left, right):
            all_buckets.append(
                BucketAssignment(
                    sample_indices=bucket_samples,
                    sp_size=sp_size,
                    dp_rank=r,
                    fwd_flops=bucket_flops / sp_size,
                    total_length=bucket_length,
                )
            )
        long_bucket_groups.append(all_buckets[-sp_size:])

    # ── Step 3: assign short samples (min-heap LPT) ───────────────
    if min_sp_size > 1:
        short_indices.sort(key=lambda i: flops[i], reverse=True)
    empty_ranks = [r for r in range(dp_world_size) if remain_slots[r] > 0]

    if pack_shorts_into_long_buckets:
        lpt_groups = (
            [(r, r + 1) for r in empty_ranks]
            if min_sp_size == 1
            else _available_min_sp_groups(remain_slots, min_sp_size)
        )
        lpt_ranks = [left for left, _right in lpt_groups]
        rank_buckets: dict[int, dict] = {
            r: {"samples": [], "flops": 0.0, "length": 0} for r in lpt_ranks
        }
        rank_heap: list[tuple[float, int]] = [(0.0, r) for r in lpt_ranks]
        heapq.heapify(rank_heap)

        skew_w = _skew_weights(lpt_ranks, skew_gain)

        for idx in short_indices:
            if rank_heap:
                _cur_flops, best_rank = heapq.heappop(rank_heap)
                bucket = rank_buckets[best_rank]
                bucket["samples"].append(idx)
                bucket["flops"] += flops[idx]
                bucket["length"] += lengths[idx]
                heapq.heappush(
                    rank_heap,
                    (
                        bucket["flops"] / skew_w[best_rank]
                        if skew_w
                        else bucket["flops"],
                        best_rank,
                    ),
                )
            else:
                assert long_bucket_groups, (
                    "No empty ranks and no long-sample groups: solver invariant broken"
                )
                best_group = min(long_bucket_groups, key=lambda g: g[0].fwd_flops)
                best_group[0].sample_indices.append(idx)
                per_replica_flops = flops[idx] / best_group[0].sp_size
                for replica in best_group:
                    replica.fwd_flops += per_replica_flops
                    replica.total_length += lengths[idx]

        for left, right in lpt_groups:
            for r in range(left, right):
                all_buckets.append(
                    BucketAssignment(
                        sample_indices=rank_buckets[left]["samples"],
                        sp_size=min_sp_size,
                        dp_rank=r,
                        fwd_flops=rank_buckets[left]["flops"] / min_sp_size,
                        total_length=rank_buckets[left]["length"],
                    )
                )
    else:
        empty_bucket_by_rank: dict[int, BucketAssignment] = {}
        for r in empty_ranks:
            b = BucketAssignment(
                sample_indices=[],
                sp_size=1,
                dp_rank=r,
                fwd_flops=0.0,
                total_length=0,
            )
            all_buckets.append(b)
            empty_bucket_by_rank[r] = b

        rank_to_group: dict[int, list[BucketAssignment]] = {}
        for grp in long_bucket_groups:
            for replica in grp:
                rank_to_group[replica.dp_rank] = grp
        for r, b in empty_bucket_by_rank.items():
            rank_to_group[r] = [b]

        seen_keys: set[int] = set()
        rank_heap = []
        for r in range(dp_world_size):
            grp = rank_to_group.get(r)
            if grp is None:
                continue
            key_rank = grp[0].dp_rank
            if key_rank in seen_keys:
                continue
            seen_keys.add(key_rank)
            rank_heap.append((grp[0].fwd_flops, key_rank))
        heapq.heapify(rank_heap)

        for idx in short_indices:
            _cur_flops, key_rank = heapq.heappop(rank_heap)
            grp = rank_to_group[key_rank]
            sp = grp[0].sp_size
            grp[0].sample_indices.append(idx)
            per_replica_flops = flops[idx] / sp
            for replica in grp:
                replica.fwd_flops += per_replica_flops
                replica.total_length += lengths[idx]
            heapq.heappush(rank_heap, (grp[0].fwd_flops, key_rank))

    # ── Step 3.5: safety net — rebalance remaining empty ranks ────
    rebalanced = (
        _rebalance_empty_ranks(all_buckets, lengths, flops)
        if solver_variant != "pre"
        else 0
    )
    if rebalanced > 0:
        logger.warning(
            "[hot_switch_solve] rebalanced %d empty rank(s) from overloaded donors "
            "(N=%d, dp_world_size=%d, pack_shorts=%s)",
            rebalanced,
            N,
            dp_world_size,
            pack_shorts_into_long_buckets,
        )

    # ── Step 4: finalize & verify invariants ──────────────────────
    assignments: list[BucketAssignment | None] = [None] * dp_world_size
    for bucket in all_buckets:
        assert assignments[bucket.dp_rank] is None, (
            f"dp_rank {bucket.dp_rank} assigned twice"
        )
        assignments[bucket.dp_rank] = bucket

    for r in range(dp_world_size):
        if assignments[r] is None:
            assignments[r] = BucketAssignment(sp_size=min_sp_size, dp_rank=r)

    unique_samples: set[int] = set()
    for a in assignments:
        assert a is not None
        unique_samples.update(a.sample_indices)
    assert unique_samples == set(range(N)), (
        f"Sample coverage mismatch: expected {set(range(N))}, got {unique_samples}"
    )

    return assignments  # type: ignore[return-value]


def build_static_cp_assignments(
    lengths: Sequence[int],
    flops: Sequence[float],
    dp_world_size: int,
    sp_size: int,
) -> list[BucketAssignment]:
    """Standard round-robin fixed-SP assignment (no cross-DP LPT bin-packing).

    Matches the standard Static CP baseline (``MVB4_STATIC_CP_STANDARD=1``):
    divides ``dp_world_size`` into ``ng = dp_world_size // sp_size`` fixed
    SP groups and assigns sample ``i`` to group ``i % ng``.
    """
    sp = int(sp_size)
    if sp < 1 or dp_world_size % sp != 0:
        raise ValueError(
            f"static_cp requires dp_world_size ({dp_world_size}) divisible by sp_size ({sp})"
        )
    ng = dp_world_size // sp
    assignments: list[BucketAssignment | None] = [None] * dp_world_size
    for g in range(ng):
        b_ids = [i for i in range(len(lengths)) if i % ng == g]
        b_len = int(sum(lengths[i] for i in b_ids))
        b_flops = float(sum(flops[i] for i in b_ids)) / sp
        for r in range(g * sp, (g + 1) * sp):
            assignments[r] = BucketAssignment(
                sample_indices=list(b_ids),
                sp_size=sp,
                dp_rank=r,
                fwd_flops=b_flops,
                total_length=b_len,
            )
    return assignments  # type: ignore[return-value]


def assignments_to_groups(
    assignments: Sequence[BucketAssignment],
) -> list[tuple[int, int, list[int]]]:
    """Convert per-rank ``BucketAssignment`` list to SP-group tuples ``(r0, sp, [sids])``."""
    groups: list[tuple[int, int, list[int]]] = []
    r = 0
    while r < len(assignments):
        a = assignments[r]
        sp = max(1, int(a.sp_size))
        groups.append((r, sp, [int(i) for i in a.sample_indices]))
        r += sp
    return groups


def compute_hot_switch_stats(
    assignments: Sequence[BucketAssignment],
    lengths: Sequence[int],
    flops: Sequence[float] | None = None,
    outlier_threshold: float = 1.3,
) -> dict:
    """Summarize load balance and SP-size distribution for one solved micro-batch."""
    dp_world_size = len(assignments)
    if dp_world_size == 0:
        return {}
    per_rank_flops = [float(a.fwd_flops) for a in assignments]
    per_rank_tokens = [float(a.total_length) / max(1, a.sp_size) for a in assignments]
    mean_flops = sum(per_rank_flops) / dp_world_size
    mean_tokens = sum(per_rank_tokens) / dp_world_size

    sp_dist: dict[int, int] = {}
    for a in assignments:
        sp_dist[a.sp_size] = sp_dist.get(a.sp_size, 0) + 1

    unique_samples = {i for a in assignments for i in a.sample_indices}
    n_long = 0
    if flops is not None and len(flops) > 0:
        avg_f = sum(flops) / dp_world_size
        thr = outlier_threshold * avg_f
        n_long = sum(1 for f in flops if f > thr)

    return {
        "dp_world_size": dp_world_size,
        "num_unique_samples": len(unique_samples),
        "num_long_samples": n_long,
        "sp_dist": sp_dist,
        "flops_max": max(per_rank_flops),
        "flops_mean": mean_flops,
        "flops_min": min(per_rank_flops),
        "flops_imbalance_ratio": (
            max(per_rank_flops) / mean_flops if mean_flops > 0 else 1.0
        ),
        "tokens_max": max(per_rank_tokens),
        "tokens_mean": mean_tokens,
        "tokens_imbalance_ratio": (
            max(per_rank_tokens) / mean_tokens if mean_tokens > 0 else 1.0
        ),
    }
