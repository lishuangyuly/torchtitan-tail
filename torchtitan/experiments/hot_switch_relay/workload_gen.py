# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reproducible MiniMax H3 variable-length multimodal workload generator & analyzer.

Constructs realistic video + audio + text packed micro-batch length traces for
benchmarking **Cross-Group Layer Relay** against **v1 Hot-Switch** across any
GPU cluster size (8, 16, 32, 64, ... GPUs), and prints exact pre-flight load-balance
and theoretical speedup statistics using the real Hot-Switch v1 solver and Layer
Relay planner.

Supported workload presets:
  1. ``video_tiers``:
     Natural multi-duration video clip mix (5s/8s/10s/12s/16s clips, ~4.5k-16.5k
     tokens/sample). Leaves ~17-20% residual imbalance after v1 Hot-Switch LPT
     packing; Layer Relay cuts imbalance by ~65-72% with ~1.11-1.13x theoretical
     speedup.
  2. ``discrete_pack``:
     High-resolution video 2-vs-1 discrete bin-packing regime (0-25% long clips
     15k-19k tokens triggering SP=2 + medium clips 6.4k-9.6k tokens). Forces v1
     Hot-Switch into discrete 2-vs-1 sample count imbalance (~25% pred_delta);
     Layer Relay cuts imbalance by ~65-70% with ~1.15-1.18x theoretical speedup.
  3. ``long_tail_sp``:
     Heavy-tail multimodal bursts (1-2 ultra-long 22k-36k clips triggering SP=2/4
     alongside 4k-12k clips). Exercises mixed dynamic SP groups (SP=1/2/4) in the
     same step and cross-SP-size Layer Relay.

Example:
    python3 -m torchtitan.experiments.hot_switch_relay.workload_gen \\
      --world-size 8 --preset all --steps 16 --unit-layers 4 \\
      --out-dir torchtitan/experiments/hot_switch_relay/configs
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .h3_model import H3ArchConfig, h3_cost_ql
from .hot_switch_solver import (
    assignments_to_groups,
    compute_hot_switch_stats,
    compute_per_sample_weight,
    hot_switch_solve,
)
from .planner import owner_table, plan_stats, relay_search


def _round_up(val: float, mult: int) -> int:
    v = max(mult, int(round(val)))
    return ((v + mult - 1) // mult) * mult


def _default_sp_sizes(world_size: int, num_heads: int = 56) -> list[int]:
    return [
        s
        for s in (1, 2, 4, 8, 16)
        if s <= world_size and world_size % s == 0 and num_heads % s == 0
    ] or [1]


def generate_workload(
    preset: str,
    *,
    world_size: int = 8,
    steps: int = 16,
    seed: int = 2026,
    align_multiple: int = 8,
    tok_scale: float = 1.0,
) -> list[list[int]]:
    """Generate deterministic per-step sample length lists for MiniMax H3.

    ``tok_scale`` scales per-sample lengths (e.g. ``tok_scale=2.5`` targets
    ~26k-35k tokens/rank for high-MFU 64x H100 96GB runs while preserving exact
    discrete bin-packing and multi-SP imbalance geometry).
    """
    rng = random.Random(seed)
    align = max(8, align_multiple)
    scale = world_size / 8.0
    ts = max(0.1, float(tok_scale))
    rows: list[list[int]] = []

    if preset == "video_tiers":
        # Multi-duration video+audio+text clips (~4.5k, 7.2k, 9.7k, 12.2k, 16.3k) * ts
        tiers = [
            (4600 * ts, 0.24),
            (7200 * ts, 0.28),
            (9700 * ts, 0.24),
            (12250 * ts, 0.14),
            (16300 * ts, 0.10),
        ]
        centers = [t[0] for t in tiers]
        weights = [t[1] for t in tiers]
        lo_n = max(world_size + 2, int(round(11 * scale)))
        hi_n = max(lo_n + 2, int(round(14 * scale)))
        for _ in range(steps):
            n_samples = rng.randint(lo_n, hi_n)
            lens = []
            for _ in range(n_samples):
                c = rng.choices(centers, weights=weights, k=1)[0]
                jitter = rng.uniform(-0.04, 0.04)
                lens.append(_round_up(c * (1.0 + jitter), align))
            rows.append(lens)
        return rows

    if preset == "discrete_pack":
        # High-res 2-vs-1 discrete bin-packing: 0..2*(W/8) long clips + medium clips
        max_long = max(2, int(round(2 * scale)))
        for _ in range(steps):
            n_long = rng.randint(0, max_long)
            free_ranks = max(1, world_size - 2 * n_long)
            n_med = max(
                free_ranks + 1,
                int(round(free_ranks * rng.uniform(1.30, 1.48))),
            )
            lens = [
                _round_up(rng.uniform(15000 * ts, 18800 * ts), align) for _ in range(n_long)
            ] + [
                _round_up(rng.uniform(6400 * ts, 9600 * ts), align) for _ in range(n_med)
            ]
            rng.shuffle(lens)
            rows.append(lens)
        return rows

    if preset == "long_tail_sp":
        # Heavy-tail bursts exercising mixed SP=1, SP=2, SP=4, SP=8
        max_ultra = max(1, world_size // 8)
        for _ in range(steps):
            n_ultra = rng.randint(1, max_ultra)
            rem_ranks = max(4, world_size - 4 * n_ultra)
            n_long = rng.randint(0, max(1, rem_ranks // 4))
            free_r = max(2, rem_ranks - 2 * n_long)
            n_med = max(free_r + 1, int(round(free_r * rng.uniform(1.30, 1.60))))
            lens = (
                [_round_up(rng.uniform(22000 * ts, 32000 * ts), align) for _ in range(n_ultra)]
                + [_round_up(rng.uniform(13500 * ts, 17000 * ts), align) for _ in range(n_long)]
                + [_round_up(rng.uniform(7200 * ts, 11500 * ts), align) for _ in range(n_med)]
            )
            rng.shuffle(lens)
            rows.append(lens)
        return rows

    if preset == "ladder_3tier":
        # 3-tier benchmark ladder (Static CP -> DynCP v1 -> +TailRelay) with natural
        # per-step diversity: 2 balanced steps (selector OFF -> 0 regression),
        # medium discrete-pack steps, and heavy-tail steps (peak >= 1.5x).
        # Pattern aligns with 2 warmup + 14 bench steps (cycles cleanly for longer runs).
        pattern = [
            "medium", "medium",
            "medium", "heavy", "balanced", "medium", "medium",
            "medium", "heavy", "medium", "balanced", "medium",
            "medium", "heavy", "medium", "medium",
        ]
        for s in range(steps):
            reg = pattern[s % len(pattern)]
            if reg == "balanced":
                lens = [
                    _round_up(rng.uniform(11200 * ts, 12400 * ts), align)
                    for _ in range(world_size)
                ]
            elif reg == "medium":
                n_long = rng.randint(
                    max(1, int(round(0.45 * scale))),
                    max(2, int(round(0.85 * scale))),
                )
                free_ranks = max(1, world_size - 2 * n_long)
                n_med = max(
                    free_ranks + 1,
                    int(round(free_ranks * rng.uniform(1.36, 1.46))),
                )
                lens = (
                    [_round_up(rng.uniform(16500 * ts, 20000 * ts), align) for _ in range(n_long)]
                    + [_round_up(rng.uniform(6800 * ts, 9600 * ts), align) for _ in range(n_med)]
                )
                rng.shuffle(lens)
            else:
                n_ultra = max(1, int(round(0.25 * scale))) if world_size >= 16 else 0
                n_long = rng.randint(
                    max(1, int(round(0.45 * scale))),
                    max(2, int(round(0.75 * scale))),
                )
                free_ranks = max(2, world_size - 4 * n_ultra - 2 * n_long)
                n_med = max(
                    free_ranks + 1,
                    int(round(free_ranks * rng.uniform(1.38, 1.48))),
                )
                lens = (
                    [_round_up(rng.uniform(21000 * ts, 24000 * ts), align) for _ in range(n_ultra)]
                    + [_round_up(rng.uniform(15500 * ts, 18500 * ts), align) for _ in range(n_long)]
                    + [_round_up(rng.uniform(6600 * ts, 9400 * ts), align) for _ in range(n_med)]
                )
                rng.shuffle(lens)
            rows.append(lens)
        return rows

    raise ValueError(
        f"Unknown preset {preset!r}. Expected one of: video_tiers, discrete_pack, long_tail_sp, ladder_3tier"
    )


@dataclass(frozen=True)
class WorkloadStats:
    preset: str
    world_size: int
    steps: int
    unit_layers: int
    outlier_threshold: float
    avg_samples_per_step: float
    avg_tokens_per_rank: float
    min_sample_len: int
    max_sample_len: int
    hs_v1_avg_imbal: float
    hs_v1_avg_pred_delta_pct: float
    relay_avg_pred_delta_pct: float
    imbal_reduction_pct: float
    theo_speedup: float
    max_step_theo_speedup: float
    avg_moving_samples: float
    avg_off_home_pct: float
    sp_size_hist: dict[int, int]


def analyze_workload(
    rows: list[list[int]],
    *,
    preset: str = "custom",
    world_size: int = 8,
    unit_layers: int = 4,
    total_layers: int = 50,
    outlier_threshold: float = 1.0,
    sp_sizes: list[int] | None = None,
    arch: H3ArchConfig | None = None,
    topo: bool = True,
    ranks_per_node: int = 8,
) -> WorkloadStats:
    """Run exact v1 Hot-Switch solver + Layer Relay planner on every step."""
    arch = arch or H3ArchConfig(num_layers=total_layers)
    q, l = h3_cost_ql(arch)
    eff_sp = sp_sizes or _default_sp_sizes(world_size, arch.num_attention_heads)

    hs_imbals: list[float] = []
    v1_deltas: list[float] = []
    rel_deltas: list[float] = []
    theo_spds: list[float] = []
    mov_counts: list[int] = []
    off_home_pcts: list[float] = []
    sp_hist: dict[int, int] = {}

    total_samples = 0
    total_tokens = 0
    min_len = 10**12
    max_len = 0

    for lengths in rows:
        total_samples += len(lengths)
        total_tokens += sum(lengths)
        min_len = min(min_len, min(lengths))
        max_len = max(max_len, max(lengths))

        flops = compute_per_sample_weight(lengths, cost_model_type="quadratic", q=q, l=l)
        assignments = hot_switch_solve(
            lengths=lengths,
            flops=flops,
            dp_world_size=world_size,
            all_possible_sp_sizes=eff_sp,
            num_heads=arch.num_attention_heads,
            outlier_threshold=outlier_threshold,
            pack_shorts_into_long_buckets=True,
            solver_variant="shipping",
        )
        hs_st = compute_hot_switch_stats(
            assignments, lengths, flops, outlier_threshold=outlier_threshold
        )
        hs_imbals.append(float(hs_st["flops_imbalance_ratio"]))
        for sp_k, cnt in hs_st["sp_dist"].items():
            sp_hist[int(sp_k)] = sp_hist.get(int(sp_k), 0) + int(cnt)

        groups = assignments_to_groups(assignments)
        cost_map = {i: float(flops[i]) for i in range(len(lengths))}
        cuts = relay_search(
            cost_map,
            groups,
            unit_layers,
            topo=topo,
            allow_swap=True,
            ranks_per_node=min(ranks_per_node, world_size),
        )
        owner = owner_table(cuts, groups, unit_layers, total_layers, "relaym")
        pst = plan_stats(groups, cost_map, owner)

        d_before = float(pst["delta_before"])
        d_after = float(pst["delta_after"])
        v1_deltas.append(d_before * 100.0)
        rel_deltas.append(d_after * 100.0)
        theo_spds.append((1.0 + d_before) / max(1.0 + d_after, 1e-12))
        mov_counts.append(int(pst["moving"]))
        off_home_pcts.append(float(pst["offhome_frac"]) * 100.0)

    n = max(1, len(rows))
    avg_v1_d = sum(v1_deltas) / n
    avg_rel_d = sum(rel_deltas) / n
    red_pct = (1.0 - avg_rel_d / max(avg_v1_d, 1e-9)) * 100.0 if avg_v1_d > 0 else 0.0

    # Harmonic-equivalent ratio of total step times: sum(max_v1) / sum(max_rel) ≈ avg(theo_spds)
    avg_spd = sum(theo_spds) / n

    return WorkloadStats(
        preset=preset,
        world_size=world_size,
        steps=len(rows),
        unit_layers=unit_layers,
        outlier_threshold=outlier_threshold,
        avg_samples_per_step=round(total_samples / n, 2),
        avg_tokens_per_rank=round(total_tokens / (n * world_size), 1),
        min_sample_len=min_len,
        max_sample_len=max_len,
        hs_v1_avg_imbal=round(sum(hs_imbals) / n, 3),
        hs_v1_avg_pred_delta_pct=round(avg_v1_d, 2),
        relay_avg_pred_delta_pct=round(avg_rel_d, 2),
        imbal_reduction_pct=round(red_pct, 1),
        theo_speedup=round(avg_spd, 4),
        max_step_theo_speedup=round(max(theo_spds), 4),
        avg_moving_samples=round(sum(mov_counts) / n, 2),
        avg_off_home_pct=round(sum(off_home_pcts) / n, 2),
        sp_size_hist=dict(sorted(sp_hist.items())),
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Generate and analyze MiniMax H3 variable-length multimodal workloads"
    )
    p.add_argument(
        "--preset",
        choices=("video_tiers", "discrete_pack", "long_tail_sp", "ladder_3tier", "all"),
        default="all",
    )
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--unit-layers", type=int, default=4)
    p.add_argument("--outlier-threshold", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--tok-scale", type=float, default=1.0, help="Scale sample lengths (e.g. 2.5 for 64x H100 96GB high-MFU)")
    p.add_argument("--out-dir", type=str, default="", help="Directory to write JSON workload files")
    p.add_argument("--analyze-file", type=str, default="", help="Analyze an existing lengths JSON file")
    args = p.parse_args(argv)

    if args.analyze_file:
        rows = json.loads(Path(args.analyze_file).read_text(encoding="utf-8"))
        st = analyze_workload(
            rows,
            preset=Path(args.analyze_file).stem,
            world_size=args.world_size,
            unit_layers=args.unit_layers,
            outlier_threshold=args.outlier_threshold,
        )
        print(json.dumps(st.__dict__, indent=2))
        return

    presets = (
        ["video_tiers", "discrete_pack", "long_tail_sp", "ladder_3tier"]
        if args.preset == "all"
        else [args.preset]
    )
    out_dir = Path(args.out_dir) if args.out_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"MiniMax H3 Workload Pre-Flight Analysis (world={args.world_size}, "
        f"steps={args.steps}, unit_layers={args.unit_layers}, "
        f"outlier_threshold={args.outlier_threshold})"
    )
    print("-" * 116)
    print(
        f"{'preset':<15} {'samp/st':>7} {'tok/rk':>8} {'len_range':>13} "
        f"{'v1_delta':>9} {'rel_delta':>10} {'red%':>7} "
        f"{'theo_spd':>9} {'max_spd':>8} {'mov':>5} {'off%':>6} {'sp_hist'}"
    )
    print("-" * 116)

    for idx, name in enumerate(presets):
        rows = generate_workload(
            name,
            world_size=args.world_size,
            steps=args.steps,
            seed=args.seed + idx * 101,
            tok_scale=args.tok_scale,
        )
        st = analyze_workload(
            rows,
            preset=name,
            world_size=args.world_size,
            unit_layers=args.unit_layers,
            outlier_threshold=args.outlier_threshold,
        )
        print(
            f"{st.preset:<15} {st.avg_samples_per_step:7.1f} {st.avg_tokens_per_rank:8.0f} "
            f"{st.min_sample_len:5d}-{st.max_sample_len:<6d} "
            f"{st.hs_v1_avg_pred_delta_pct:8.2f}% {st.relay_avg_pred_delta_pct:9.2f}% "
            f"{st.imbal_reduction_pct:6.1f}% "
            f"{st.theo_speedup:8.4f}x {st.max_step_theo_speedup:7.4f}x "
            f"{st.avg_moving_samples:5.1f} {st.avg_off_home_pct:5.1f}% {st.sp_size_hist}"
        )
        if out_dir is not None:
            fname = out_dir / f"h3_workload_{args.world_size}gpu_{name}.json"
            fname.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
            print(f"  -> wrote {fname}")


if __name__ == "__main__":
    main()
