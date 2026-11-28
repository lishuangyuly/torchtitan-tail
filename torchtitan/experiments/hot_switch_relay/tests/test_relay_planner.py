# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for the pure-Python Layer Relay planner, packing & wire formats."""

from __future__ import annotations

import pytest
import torch

from torchtitan.experiments.hot_switch_relay.comm import (
    _from_wire,
    _wire_parts,
    _wire_specs,
    flat_nbytes,
    pack_flat,
    unpack_flat,
)
from torchtitan.experiments.hot_switch_relay.planner import (
    S0,
    attnres_layout_after,
    build_rank_schedule,
    choose_plan,
    lb_identical,
    make_plan,
    owner_table,
    plan_relay_class,
    plan_score,
    plan_stats,
    relay_search,
    sel_config,
)


def _sample_imbalanced_groups():
    # 4 groups of sp=1, heavily imbalanced: group 0 has 3 heavy samples, group 3 has 1 light
    groups = [
        (0, 1, [0, 1, 2]),
        (1, 1, [3, 4]),
        (2, 1, [5]),
        (3, 1, [6]),
    ]
    cost = {0: 6.0, 1: 4.0, 2: 3.0, 3: 3.0, 4: 2.0, 5: 1.5, 6: 0.5}
    tokens = {0: 600, 1: 400, 2: 300, 3: 300, 4: 200, 5: 150, 6: 50}
    return groups, cost, tokens


def test_lb_identical():
    assert lb_identical([], 4, 4) == 0.0
    assert lb_identical([10.0, 2.0, 2.0], 2, 4) == pytest.approx(40.0)
    assert lb_identical([4.0, 4.0, 4.0], 2, 4) == pytest.approx(24.0)


def test_plan_relay_reduces_makespan():
    groups, cost, _ = _sample_imbalanced_groups()
    cuts, owner, _ = make_plan(groups, cost, n_layers=4, total_layers=16, mode="relaym")
    st = plan_stats(groups, cost, owner)
    assert st["moving"] > 0
    assert st["delta_after"] < st["delta_before"]


@pytest.mark.parametrize("mode", ["static", "split", "relay", "relaym", "notransfer"])
@pytest.mark.parametrize("policy", ["sendfirst", "localfirst"])
def test_schedule_conservation_and_mirroring(mode: str, policy: str):
    groups = [
        (0, 2, [0, 1, 2]),
        (2, 2, [3]),
        (4, 1, [4, 5]),
        (5, 1, [6]),
        (6, 1, [7]),
        (7, 1, [8]),
    ]
    cost = {0: 8.0, 1: 5.0, 2: 4.0, 3: 1.0, 4: 6.0, 5: 4.0, 6: 1.0, 7: 1.0, 8: 1.0}
    n_layers, total = 4, 16
    cuts, owner, split = make_plan(groups, cost, n_layers, total, mode)
    assert len(owner) == total

    # Check relaym has zero boundary transfers between adjacent units
    if mode == "relaym":
        for u in range(1, total // n_layers):
            b_prev = u * n_layers - 1
            b_next = u * n_layers
            assert owner[b_prev] == owner[b_next], (
                f"relaym should mirror so unit boundary {b_prev}->{b_next} has zero transfers"
            )

    # Build schedules for every rank and verify send == recv matching at every layer
    scheds = {
        r: build_rank_schedule(groups, owner, r, n_layers, policy, split)
        for r in range(8)
    }
    for l in range(total):
        sends_at_l: set[tuple[int, int, int]] = set()
        recvs_at_l: set[tuple[int, int, int]] = set()
        for r, sc in scheds.items():
            for segid, dst in sc.sends[l]:
                sends_at_l.add((r, dst, segid))
            for segid, src in sc.recvs[l]:
                recvs_at_l.add((src, r, segid))
        assert sends_at_l == recvs_at_l, f"Send/recv mismatch at layer {l}"

        # Every sample runs on exactly one SP group at layer l
        computed_samples: dict[int, int] = {}
        for g_idx, (r0, sp, _sids) in enumerate(groups):
            sc = scheds[r0]
            for segid in sc.compute[l]:
                sids = sc.stationary if segid == S0 else [segid]
                for s in sids:
                    computed_samples[s] = computed_samples.get(s, 0) + 1
        assert computed_samples == {s: 1 for s in range(9)}


def test_topo_prefers_same_node_destination():
    # Two nodes of 4 ranks each; groups at ranks 0..7 (sp=1).
    # Heavy group 0 on node 0; equally light groups 1 (node 0) and 4 (node 1).
    groups = [(r, 1, [r, 10 + r] if r == 0 else [r]) for r in range(8)]
    cost = {0: 5.0, 10: 4.0, 1: 0.5, 2: 4.0, 3: 4.0, 4: 0.5, 5: 4.0, 6: 4.0, 7: 4.0}
    cuts_topo = relay_search(
        cost, groups, n_layers=4, topo=True, ranks_per_node=4
    )
    assert cuts_topo, "Expected at least one cut"
    for sid, (_home_g, segs) in cuts_topo.items():
        if sid in (0, 10):
            dsts = {dst for _l0, _l1, dst in segs}
            assert all(d < 4 for d in dsts), (
                f"topo=True should place all tails on same-node groups (<4), got {dsts}"
            )


def test_choose_plan_comm_overhead_tradeoff():
    groups, cost, tokens = _sample_imbalanced_groups()
    # Small comm penalty => prefers relay (win > 0)
    cfg_free = sel_config("win=2+4+8,s_per_gb=0.0,mu=0.0,t=0.0")
    win_free, _, scores_free = choose_plan(
        groups, cost, tokens, total=16, block_size=0, hidden=1024, cfg=cfg_free
    )
    assert win_free > 0
    assert scores_free[win_free][0] > 0

    # Huge comm cost => falls back to static (win == 0)
    cfg_exp = sel_config("win=2+4+8,s_per_gb=1e6,t=0.01")
    win_exp, cuts_exp, _ = choose_plan(
        groups, cost, tokens, total=16, block_size=0, hidden=1024, cfg=cfg_exp
    )
    assert win_exp == 0
    assert cuts_exp == {}


def test_attnres_layout_after():
    assert attnres_layout_after(0, 0) == (1, False)
    assert attnres_layout_after(4, 0) == (1, False)
    # block_size=2: every layer adds 2 sublayers => commits 1 history entry, no partial
    assert attnres_layout_after(0, 2) == (1, False)
    assert attnres_layout_after(1, 2) == (2, False)
    assert attnres_layout_after(3, 2) == (4, False)
    # block_size=3: layer 1 has 2 sublayers (partial=True), layer 3 has 6 sublayers (partial=False)
    assert attnres_layout_after(1, 3) == (1, True)
    assert attnres_layout_after(2, 3) == (2, True)
    assert attnres_layout_after(3, 3) == (3, False)


@pytest.mark.parametrize("wire", ["native", "bf16", "fp8"])
def test_pack_unpack_and_wire_formats(wire: str):
    if wire == "fp8" and not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("float8_e4m3fn not available")
    torch.manual_seed(0)
    t0 = torch.randn(17, 64, dtype=torch.bfloat16)
    t1 = torch.randn(17, 64, dtype=torch.float32)
    tag = torch.tensor(1005.0, dtype=torch.float64)
    specs = [(tuple(t0.shape), t0.dtype), (tuple(t1.shape), t1.dtype), ((), tag.dtype)]

    # Raw flat alignment test
    buf = pack_flat([t0, t1, tag])
    assert buf is not None and buf.numel() == flat_nbytes(specs)
    u0, u1, utag = unpack_flat(buf, specs)
    assert torch.equal(u0, t0)
    assert torch.equal(u1, t1)
    assert torch.equal(utag, tag)

    # Wire format round-trip
    wspecs = [ws for sh, dt in specs for ws in _wire_specs(sh, dt, wire)]
    wparts = [p for t in [t0, t1, tag] for p in _wire_parts(t, wire)]
    wbuf = pack_flat(wparts)
    assert wbuf is not None and wbuf.numel() == flat_nbytes(wspecs)
    unpacked = unpack_flat(wbuf, wspecs)
    r_list = []
    pos = 0
    for sh, dt in specs:
        n_parts = len(_wire_specs(sh, dt, wire))
        r_list.append(_from_wire(unpacked[pos : pos + n_parts], dt, wire))
        pos += n_parts
    r0, r1, rtag = r_list
    assert torch.equal(rtag, tag)
    if wire == "native":
        assert torch.equal(r0, t0)
        assert torch.equal(r1, t1)
    elif wire == "bf16":
        assert torch.equal(r0, t0)
        assert torch.allclose(r1, t1.bfloat16().float(), atol=1e-5)
    elif wire == "fp8":
        assert torch.allclose(r0.float(), t0.float(), rtol=0.15, atol=0.15)
        assert torch.allclose(r1, t1, rtol=0.15, atol=0.15)
