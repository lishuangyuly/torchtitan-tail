# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Unit tests for RUNBOOK_1201 experiment support and real ct_v6p6 workloads."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from torchtitan.experiments.hot_switch_relay.planner import make_plan, relay_search
from torchtitan.experiments.hot_switch_relay.train_h3 import _parse_arm_spec

WL_DIR = (
    Path(__file__).resolve().parent.parent
    / "configs"
    / "workloads"
    / "real_ct_v6p6"
)


def test_parse_arm_spec_all_runbook_variants():
    base = dict(base_sel=True, base_plan_n=5, base_no_swap=False, base_policy="sendfirst")

    scp = _parse_arm_spec("static_cp", **base)
    assert scp["is_static_cp"] is True
    assert scp["mode"] == "static"
    assert scp["sel"] is False

    st = _parse_arm_spec("static", **base)
    assert st["is_static_cp"] is False
    assert st["mode"] == "static"
    assert st["sel"] is False

    rm_sel = _parse_arm_spec("relaym@sel", **{**base, "base_sel": False})
    assert rm_sel["mode"] == "relaym" and rm_sel["sel"] is True

    rm_all = _parse_arm_spec("relaym@all", **base)
    assert rm_all["mode"] == "relaym" and rm_all["sel"] is False

    w2ns = _parse_arm_spec("relaym@w2ns", **base)
    assert w2ns["plan_n"] == 2 and w2ns["no_swap"] is True and w2ns["sel"] is False

    w8 = _parse_arm_spec("relaym@w8", **base)
    assert w8["plan_n"] == 8 and w8["no_swap"] is False and w8["sel"] is False

    comm_lf = _parse_arm_spec("relay@w4@localfirst", **base)
    assert comm_lf["mode"] == "relay" and comm_lf["plan_n"] == 4 and comm_lf["policy"] == "localfirst"

    nt = _parse_arm_spec("notransfer@w4", **base)
    assert nt["mode"] == "notransfer" and nt["plan_n"] == 4 and nt["sel"] is False

    with pytest.raises(ValueError):
        _parse_arm_spec("bogus_mode", **base)
    with pytest.raises(ValueError):
        _parse_arm_spec("relaym@unknown_tag", **base)


def test_relay_shard_size_enforces_hsdp_domain_locality():
    groups = [
        (0, 2, [0, 1]),
        (2, 2, [2, 3]),
        (4, 2, [4]),
        (6, 2, [5]),
    ]
    cost = {0: 100.0, 1: 80.0, 2: 20.0, 3: 20.0, 4: 10.0, 5: 10.0}

    cuts_global = relay_search(cost, groups, n_layers=4, shard_size=0)
    assert cuts_global, "global relay should find moves"

    cuts_sharded = relay_search(cost, groups, n_layers=4, shard_size=4)
    assert cuts_sharded, "sharded relay should still rebalance within domain 0"
    for sid, (home_gi, segs) in cuts_sharded.items():
        home_dom = groups[home_gi][0] // 4
        for _, _, dst_gi in segs:
            assert groups[dst_gi][0] // 4 == home_dom, (
                f"sample {sid} crossed HSDP shard domain: {home_gi} -> {dst_gi}"
            )

    _, owner, _ = make_plan(groups, cost, n_layers=4, total_layers=10, mode="relaym", shard_size=4)
    assert len(owner) == 10
    home_by_sid = {sid: gi for gi, (_, _, sids) in enumerate(groups) for sid in sids}
    for l_own in owner:
        for sid, g in l_own.items():
            assert groups[g][0] // 4 == groups[home_by_sid[sid]][0] // 4


def test_real_ct_v6p6_workloads_integrity():
    stats_path = WL_DIR / "ct_v6p6_distribution_stats.json"
    assert stats_path.is_file(), "ct_v6p6_distribution_stats.json missing"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    assert stats["num_samples"] == 131072
    assert len(stats["workloads"]) >= 11

    for name, meta in stats["workloads"].items():
        gbs_map = meta.get("gbs_by_scale", {"raw": meta["gbs"], "96g": meta["gbs"]})
        for scale in ("raw", "96g"):
            fpath = WL_DIR / meta["files"][scale]
            assert fpath.is_file(), f"missing workload file {fpath}"
            rows = json.loads(fpath.read_text(encoding="utf-8"))
            assert len(rows) == meta["total_rows"], f"{name}/{scale} row count mismatch"
            expected_gbs = gbs_map[scale]
            for r in rows:
                assert len(r) == expected_gbs, f"{name}/{scale} gbs mismatch"
                assert all(isinstance(x, int) and x > 0 and x % 16 == 0 for x in r)
            if scale == "96g" and "max_tokens_per_rank_dyncp" in meta["offline_eval"][scale]:
                assert meta["offline_eval"][scale]["max_tokens_per_rank_static_cp"] <= 40000
                assert meta["offline_eval"][scale]["max_tokens_per_rank_dyncp"] <= 48000

    # Verify main 32-step 96g hits 1 : 1.1-1.2 : 1.3-1.4 target after ~12% DynCP overhead
    main_96g = stats["workloads"]["ct_v6p6_main_s120_151_g40"]["offline_eval"]["96g"]
    assert main_96g["static_cp_sp"] == 4
    assert 1.12 <= main_96g["est_real_12pct_dyncp_vs_sp4"] <= 1.20
    assert 1.30 <= main_96g["est_real_12pct_relay_vs_sp4"] <= 1.40


def test_run_runbook_launcher_config_and_env_safety():
    pkg_dir = Path(__file__).resolve().parent.parent
    launcher = (pkg_dir / "scripts" / "run_runbook_1201.sh").read_text(encoding="utf-8")
    assert "minimax_h3_64gpu_h100_96g.toml" in launcher
    assert (pkg_dir / "configs" / "minimax_h3_64gpu_h100_96g.toml").is_file()
    assert "export PYTORCH_CUDA_ALLOC_CONF=" not in launcher
    # 96g defaults: Static CP=SP4, ot=1.28, prefetch=0, stride=2
    assert 'STATIC_CP_SP="${STATIC_CP_SP:-4}"' in launcher
    assert 'OUTLIER_THRESHOLD="${OUTLIER_THRESHOLD:-1.28}"' in launcher
    assert 'PREFETCH_DEPTH="${PREFETCH_DEPTH:-0}"' in launcher
    # raw (B300) defaults preserved: Static CP=SP8, ot=1.2, prefetch=1, stride=1
    assert 'STATIC_CP_SP="${STATIC_CP_SP:-8}"' in launcher
    assert 'OUTLIER_THRESHOLD="${OUTLIER_THRESHOLD:-1.2}"' in launcher
    assert 'PREFETCH_DEPTH="${PREFETCH_DEPTH:-1}"' in launcher
