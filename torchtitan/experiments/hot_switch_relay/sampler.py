# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Hot-Switch micro-batch scheduler, BatchRoute, and synthetic variable-length data."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from .config import HotSwitchConfig
from .hot_switch_solver import (
    BucketAssignment,
    assignments_to_groups,
    compute_hot_switch_stats,
    compute_per_sample_weight,
    hot_switch_solve,
)
from .ulysses_sp import PackedSPBatch, shard_packed_samples


@dataclass
class BatchRoute:
    """Per-microbatch routing metadata produced by the Hot-Switch scheduler.

    - ``sp_size``: dynamic SP degree assigned to this DP rank for this step.
    - ``local_indices``: indices into the micro-batch sample list assigned to
      this rank's SP group.
    - ``local_iter``: monotonic micro-batch counter.
    - ``relay``: rank-invariant solve dictionary consumed by Layer Relay so
      every rank derives the exact same per-layer owner table.
    - ``stats``: optional balance summary (FLOPs/tokens imbalance & SP dist).
    """

    sp_size: int
    local_indices: list[int]
    local_iter: int
    sp_rank: int = 0
    relay: dict[str, Any] | None = None
    stats: dict[str, Any] | None = None


class HotSwitchMicrobatchScheduler:
    """Runs v1 Hot-Switch solving and packs rank-local SP-sharded micro-batches.

    Every rank supplies (or broadcasts) the same micro-batch sample lengths,
    runs the identical deterministic ``hot_switch_solve``, and builds its own
    ``BatchRoute`` + ``PackedSPBatch``.
    """

    def __init__(
        self,
        config: HotSwitchConfig,
        *,
        dp_rank: int,
        dp_world_size: int,
        num_heads: int,
        sample_cost_fn: Callable[[int], float] | None = None,
    ) -> None:
        self.config = config
        self.dp_rank = int(dp_rank)
        self.dp_world_size = int(dp_world_size)
        self.num_heads = int(num_heads)
        self.sample_cost_fn = sample_cost_fn
        self._iter = 0

    def solve_route(
        self,
        sample_lengths: Sequence[int],
        *,
        step_index: int | None = None,
        enable_relay_meta: bool = True,
    ) -> tuple[BatchRoute, list[BucketAssignment]]:
        """Run deterministic v1 Hot-Switch solve for one micro-batch."""
        local_iter = self._iter
        self._iter += 1
        step_idx = local_iter if step_index is None else int(step_index)

        all_lengths = [int(x) for x in sample_lengths]
        all_flops = compute_per_sample_weight(
            all_lengths,
            cost_model_type=self.config.cost_model_type,
            q=self.config.cost_q,
            l=self.config.cost_l,
            sample_cost_fn=self.sample_cost_fn,
        )
        assignments = hot_switch_solve(
            lengths=all_lengths,
            flops=all_flops,
            dp_world_size=self.dp_world_size,
            all_possible_sp_sizes=self.config.all_possible_sp_sizes,
            num_heads=self.num_heads,
            outlier_threshold=self.config.outlier_threshold,
            pack_shorts_into_long_buckets=self.config.pack_shorts_into_long_buckets,
            usp_ulysses_degree=self.config.usp_ulysses_degree,
            solver_variant=self.config.solver_variant,
            skew_gain=self.config.skew_gain,
        )

        empty = [a.dp_rank for a in assignments if not a.sample_indices]
        if empty:
            raise RuntimeError(
                f"hot_switch_solve left {len(empty)} empty dp_rank(s) "
                f"({empty[:8]}) for N={len(all_lengths)} samples over "
                f"dp_world_size={self.dp_world_size}. Increase micro-batch sample count."
            )

        my_bucket = assignments[self.dp_rank]
        groups = assignments_to_groups(assignments)
        my_group = next(
            g for g in groups if g[0] <= self.dp_rank < g[0] + g[1]
        )
        sp_rank = self.dp_rank - my_group[0]

        relay = None
        if enable_relay_meta:
            relay = {
                "key": (step_idx, local_iter),
                "groups": groups,
                "cost": {i: float(f) for i, f in enumerate(all_flops)},
                "tokens": {i: int(L) for i, L in enumerate(all_lengths)},
                "local_order": [int(i) for i in my_bucket.sample_indices],
                "cost_model": {
                    "type": self.config.cost_model_type,
                    "q": self.config.cost_q,
                    "l": self.config.cost_l,
                },
            }

        stats = compute_hot_switch_stats(
            assignments,
            all_lengths,
            flops=all_flops,
            outlier_threshold=self.config.outlier_threshold,
        )
        route = BatchRoute(
            sp_size=int(my_bucket.sp_size),
            local_indices=[int(i) for i in my_bucket.sample_indices],
            local_iter=local_iter,
            sp_rank=sp_rank,
            relay=relay,
            stats=stats,
        )
        return route, assignments

    def build_local_microbatch(
        self,
        all_tokens: Sequence[torch.Tensor],
        all_labels: Sequence[torch.Tensor],
        *,
        step_index: int | None = None,
        enable_relay_meta: bool = True,
    ) -> tuple[PackedSPBatch, BatchRoute]:
        """Solve Hot-Switch and shard this rank's assigned samples."""
        lengths = [int(t.numel()) for t in all_tokens]
        route, _ = self.solve_route(
            lengths, step_index=step_index, enable_relay_meta=enable_relay_meta
        )
        my_toks = [all_tokens[i] for i in route.local_indices]
        my_lbls = [all_labels[i] for i in route.local_indices]
        batch = shard_packed_samples(
            my_toks,
            my_lbls,
            sp_size=route.sp_size,
            sp_rank=route.sp_rank,
        )
        return batch, route


def generate_variable_length_microbatch(
    *,
    num_samples: int,
    vocab_size: int,
    min_len: int = 32,
    max_len: int = 512,
    distribution: str = "lognormal",
    seed: int = 42,
    device: torch.device | str = "cpu",
    align_multiple: int = 4,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Generate a deterministic synthetic micro-batch of variable-length sequences.

    Useful for reproducing load-imbalance regimes (e.g. mixed short/long video
    or long-context LLM documents) without external dataset dependencies.
    """
    rng = random.Random(seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed * 1000003 + 7919)

    lengths: list[int] = []
    for _ in range(num_samples):
        if distribution == "uniform":
            L = rng.randint(min_len, max_len)
        elif distribution == "lognormal":
            # Heavy-tailed distribution with occasional very long outliers.
            mu = math.log(max(min_len * 1.5, math.sqrt(min_len * max_len) * 0.6))
            sigma = 0.85
            L = int(round(rng.lognormvariate(mu, sigma)))
            L = max(min_len, min(max_len, L))
        elif distribution == "bimodal":
            L = (
                rng.randint(int(max_len * 0.7), max_len)
                if rng.random() < 0.2
                else rng.randint(min_len, max(min_len + 4, max_len // 5))
            )
        else:
            raise ValueError(f"Unknown distribution: {distribution!r}")
        L = max(align_multiple, (L // align_multiple) * align_multiple)
        lengths.append(L)

    tokens = [
        torch.randint(1, vocab_size, (L,), generator=gen, dtype=torch.long).to(device)
        for L in lengths
    ]
    labels = [
        torch.randint(0, vocab_size, (L,), generator=gen, dtype=torch.long).to(device)
        for L in lengths
    ]
    return tokens, labels
