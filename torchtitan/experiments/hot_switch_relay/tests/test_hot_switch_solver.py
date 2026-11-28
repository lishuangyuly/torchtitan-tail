# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for v1 Hot-Switch scheduler and microbatch sampler."""

from __future__ import annotations

import random

import pytest
import torch

from torchtitan.experiments.hot_switch_relay.config import (
    HotSwitchConfig,
    validate_hot_switch_config,
)
from torchtitan.experiments.hot_switch_relay.hot_switch_solver import (
    assignments_to_groups,
    compute_hot_switch_stats,
    compute_per_sample_weight,
    hot_switch_solve,
    nearest_power_of_2,
)
from torchtitan.experiments.hot_switch_relay.sampler import (
    HotSwitchMicrobatchScheduler,
    generate_variable_length_microbatch,
)


def _assert_valid_assignments(
    assignments,
    num_samples: int,
    dp_world_size: int,
    allowed_sp: list[int],
    num_heads: int = 8,
):
    assert len(assignments) == dp_world_size
    groups = assignments_to_groups(assignments)
    covered: list[int] = []
    covered_ranks = 0
    for r0, sp, sids in groups:
        assert sp in allowed_sp
        assert r0 % sp == 0, f"C5 alignment violated: r0={r0}, sp={sp}"
        assert num_heads % sp == 0 or sp == 1
        assert len(sids) >= 1 or num_samples < len(groups)
        for r in range(r0, r0 + sp):
            assert assignments[r].sp_size == sp
            assert assignments[r].sample_indices == sids
        covered.extend(sids)
        covered_ranks += sp
    assert covered_ranks == dp_world_size
    assert sorted(covered) == list(range(num_samples)), (
        f"Sample coverage mismatch: got {sorted(covered)} vs 0..{num_samples - 1}"
    )


def test_nearest_power_of_2():
    # Ceiling power-of-2 helper (identical to v1 hot-switch solver)
    assert nearest_power_of_2(0) == 1
    assert nearest_power_of_2(1) == 1
    assert nearest_power_of_2(2) == 2
    assert nearest_power_of_2(3) == 4
    assert nearest_power_of_2(5) == 8
    assert nearest_power_of_2(6) == 8
    assert nearest_power_of_2(8) == 8
    assert nearest_power_of_2(9) == 16


def test_validate_hot_switch_config():
    validate_hot_switch_config(
        use_packing=True, cp_degree=1, all_possible_sp_sizes=[1, 2, 4, 8], dp_degree=8
    )
    with pytest.raises(AssertionError, match="use_packing"):
        validate_hot_switch_config(
            use_packing=False, cp_degree=1, all_possible_sp_sizes=[1, 2], dp_degree=4
        )
    with pytest.raises(AssertionError, match="context_parallel_degree"):
        validate_hot_switch_config(
            use_packing=True, cp_degree=2, all_possible_sp_sizes=[1, 2], dp_degree=4
        )
    with pytest.raises(AssertionError, match="powers of 2"):
        validate_hot_switch_config(
            use_packing=True, cp_degree=1, all_possible_sp_sizes=[1, 3], dp_degree=6
        )
    with pytest.raises(AssertionError, match="must be divisible by max sp_size"):
        validate_hot_switch_config(
            use_packing=True, cp_degree=1, all_possible_sp_sizes=[1, 2, 8], dp_degree=4
        )


@pytest.mark.parametrize("variant", ["shipping", "nores", "pre"])
@pytest.mark.parametrize("pack_shorts", [True, False])
def test_hot_switch_solve_invariants(variant: str, pack_shorts: bool):
    rng = random.Random(1234)
    dp_world = 8
    allowed = [1, 2, 4, 8]
    for trial in range(25):
        n = rng.randint(8, 32)
        # Bimodal / skewed lengths
        lens = [
            rng.choice([32, 64, 96, 128, 512, 1024, 2048]) for _ in range(n)
        ]
        flops = compute_per_sample_weight(lens, cost_model_type="quadratic", q=1e-5, l=1.0)
        asgn = hot_switch_solve(
            lengths=lens,
            flops=flops,
            dp_world_size=dp_world,
            all_possible_sp_sizes=allowed,
            num_heads=16,
            outlier_threshold=1.3,
            pack_shorts_into_long_buckets=pack_shorts,
            solver_variant=variant,
        )
        _assert_valid_assignments(asgn, n, dp_world, allowed, num_heads=16)
        stats = compute_hot_switch_stats(asgn, lens, flops)
        assert stats["num_unique_samples"] == n
        assert stats["flops_imbalance_ratio"] >= 1.0 - 1e-9


def test_hot_switch_borrows_higher_sp_for_outliers():
    # One huge outlier among short samples should borrow sp >= 2
    lens = [4096] + [64] * 11
    flops = compute_per_sample_weight(lens, cost_model_type="quadratic", q=1e-4, l=1.0)
    asgn = hot_switch_solve(
        lengths=lens,
        flops=flops,
        dp_world_size=8,
        all_possible_sp_sizes=[1, 2, 4, 8],
        num_heads=8,
        outlier_threshold=1.3,
    )
    _assert_valid_assignments(asgn, len(lens), 8, [1, 2, 4, 8], num_heads=8)
    # Sample 0 should be placed in a group with sp > 1
    sp_of_0 = [a.sp_size for a in asgn if 0 in a.sample_indices]
    assert len(sp_of_0) >= 2 and all(s == sp_of_0[0] for s in sp_of_0)


def test_hot_switch_respects_head_divisibility_and_ulysses_cap():
    lens = [4096] + [64] * 7
    flops = compute_per_sample_weight(lens, cost_model_type="quadratic", q=1e-4, l=1.0)
    asgn = hot_switch_solve(
        lengths=lens,
        flops=flops,
        dp_world_size=8,
        all_possible_sp_sizes=[1, 2, 4, 8],
        num_heads=6,  # divisible by 1 and 2, NOT 4 or 8
        outlier_threshold=1.2,
    )
    _assert_valid_assignments(asgn, len(lens), 8, [1, 2], num_heads=6)

    # With usp_ulysses_degree=2, sp=4/8 is allowed since ring handles remaining factor
    asgn_usp = hot_switch_solve(
        lengths=lens,
        flops=flops,
        dp_world_size=8,
        all_possible_sp_sizes=[1, 2, 4, 8],
        num_heads=6,
        outlier_threshold=1.2,
        usp_ulysses_degree=2,
    )
    _assert_valid_assignments(asgn_usp, len(lens), 8, [1, 2, 4, 8], num_heads=8)


def test_hot_switch_rebalance_when_samples_sparse():
    # Fewer samples than ranks or exact count should still not crash and cover all samples
    for n in (4, 8):
        lens = [1024, 512] + [64] * (n - 2)
        flops = compute_per_sample_weight(lens, cost_model_type="quadratic", q=1e-4, l=1.0)
        asgn = hot_switch_solve(
            lengths=lens,
            flops=flops,
            dp_world_size=4,
            all_possible_sp_sizes=[1, 2, 4],
            num_heads=8,
        )
        _assert_valid_assignments(asgn, n, 4, [1, 2, 4], num_heads=8)


def test_hot_switch_skew_gain():
    lens = [256, 256, 128, 128, 64, 64, 64, 64, 64, 64, 64, 64]
    flops = compute_per_sample_weight(lens, cost_model_type="quadratic", q=1e-5, l=1.0)
    a0 = hot_switch_solve(lens, flops, 4, [1, 2, 4], num_heads=8, skew_gain=0.0)
    a1 = hot_switch_solve(lens, flops, 4, [1, 2, 4], num_heads=8, skew_gain=0.8)
    _assert_valid_assignments(a0, len(lens), 4, [1, 2, 4], num_heads=8)
    _assert_valid_assignments(a1, len(lens), 4, [1, 2, 4], num_heads=8)
    assert (
        compute_hot_switch_stats(a1, lens, flops)["flops_imbalance_ratio"]
        >= compute_hot_switch_stats(a0, lens, flops)["flops_imbalance_ratio"]
    )


def test_microbatch_scheduler_consistency_across_ranks():
    cfg = HotSwitchConfig(all_possible_sp_sizes=[1, 2, 4], outlier_threshold=1.3)
    toks, lbls = generate_variable_length_microbatch(
        num_samples=12,
        vocab_size=256,
        min_len=16,
        max_len=128,
        distribution="bimodal",
        seed=7,
        align_multiple=4,
    )
    routes = []
    batches = []
    for r in range(4):
        sched = HotSwitchMicrobatchScheduler(cfg, dp_rank=r, dp_world_size=4, num_heads=8)
        b, rt = sched.build_local_microbatch(toks, lbls, step_index=0)
        batches.append(b)
        routes.append(rt)

    # All ranks agree on groups & cost
    for r in range(1, 4):
        assert routes[r].relay["groups"] == routes[0].relay["groups"]
        assert routes[r].relay["cost"] == routes[0].relay["cost"]

    # Every original sample's tokens are fully reconstructed across its SP group
    for r0, sp, sids in routes[0].relay["groups"]:
        for idx, sid in enumerate(sids):
            recon = torch.cat(
                [
                    batches[r0 + lane].tokens[
                        sum(batches[r0 + lane].padded_lengths[:idx]) // sp :
                        sum(batches[r0 + lane].padded_lengths[: idx + 1]) // sp
                    ]
                    for lane in range(sp)
                ]
            )
            orig_len = len(toks[sid])
            assert torch.equal(recon[:orig_len], toks[sid])
