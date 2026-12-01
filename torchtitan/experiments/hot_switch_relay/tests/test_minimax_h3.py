# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the portable MiniMax H3 configuration, model, and Layer Relay training."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchtitan.experiments.hot_switch_relay.comm import (
    COMM,
    RUNTIME,
    drain_backward_sends,
    reset_comm_state,
)
from torchtitan.experiments.hot_switch_relay.config import HotSwitchConfig, RelayConfig
from torchtitan.experiments.hot_switch_relay.gate import run_relay_gate
from torchtitan.experiments.hot_switch_relay.h3_model import (
    H3ArchConfig,
    H3OmniModel,
    apply_fsdp_to_h3_model,
    compute_hot_switch_mse_loss,
    generate_h3_multimodal_microbatch,
    h3_cost_ql,
    h3_step_flops,
    install_h3_relay,
    shard_h3_local_batch,
)
from torchtitan.experiments.hot_switch_relay.sp_groups import HotSwitchSPManager
from torchtitan.experiments.hot_switch_relay.train_h3 import (
    _build_h3_route,
    load_toml_config,
)


CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_minimax_h3_33b_arch_and_configs():
    arch = H3ArchConfig()
    assert arch.num_layers == 50
    assert arch.hidden_size == 5376
    assert arch.num_attention_heads == 56
    assert arch.attention_head_dim == 128
    assert arch.attn_inner == 7168
    assert arch.ffn_hidden_size == 14336
    assert arch.time_embed_dim == 2688
    assert arch.adaln_out_features == 3 * 6 * 5376
    # Released MiniMax H3 50-layer trunk is ~32.75B params (block_params ~ 655M)
    assert 32.0e9 < arch.trunk_params() < 33.5e9

    q, l = h3_cost_ql(arch)
    assert l == 1.0 and 1e-5 < q < 1e-4
    f_short = h3_step_flops(arch, 50, 1024, 1024 * 1024)
    f_long = h3_step_flops(arch, 50, 2048, 2048 * 2048)
    assert f_long > 2.0 * f_short

    for fname in ("minimax_h3_33b.toml", "minimax_h3_8gpu.toml", "minimax_h3_cpu_smoke.toml"):
        cfg = load_toml_config(CONFIG_DIR / fname)
        assert cfg["model"]["arch"] == "minimax_h3"
        assert cfg["relay"]["bwd"] == "v6"
        assert cfg["hot_switch"]["all_possible_sp_sizes"]


def _worker_h3_e2e_and_train(rank: int, world: int, port: int, unit_layers: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        reset_comm_state()
        HotSwitchSPManager([1, 2, 4], dp_world_size=world, backend="gloo")

        # 10 layers with unit_layers=4 exercises non-divisible tail unit (4+4+2, same as H3 50%4=2)
        arch = H3ArchConfig(
            num_layers=10,
            hidden_size=96,
            num_attention_heads=8,
            attention_head_dim=16,
            ffn_hidden_size=256,
            time_embed_dim=48,
            modality_num=3,
            in_channels=16,
            out_channels=16,
            is_causal=False,
        )
        torch.manual_seed(707)
        model = H3OmniModel(arch)
        model.enable_activation_checkpointing(True)
        rcfg = RelayConfig(
            enabled=True,
            mode="relaym",
            n_layers=unit_layers,
            bwd="v6",
            topo=True,
            ranks_per_node=4,
            fsdp_prefetch_depth=1,
            log_plan=False,
        )
        install_h3_relay(model, n_layers=unit_layers, config=rcfg)

        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (world,))
        apply_fsdp_to_h3_model(
            model,
            dp_mesh=mesh,
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            prefetch_depth=1,
            zero_missing_grads=True,
        )

        hs_cfg = HotSwitchConfig(
            all_possible_sp_sizes=[1, 2, 4],
            outlier_threshold=1.3,
            cost_model_type="h3_flops",
            skew_gain=0.9,
        )
        lats, tgts, mods, ts = generate_h3_multimodal_microbatch(
            num_samples=10,
            in_channels=16,
            out_channels=16,
            explicit_lengths=[48, 44, 40, 36, 20, 16, 12, 8, 8, 8],
            seed=123,
            align_multiple=4,
            modality_num=3,
        )
        lengths = [int(x.shape[0]) for x in lats]
        (my, sp_local_rank, _stats), rr = _build_h3_route(
            lengths, hs_cfg=hs_cfg, arch=arch, rank=rank, world=world, step_index=0
        )
        lb = shard_h3_local_batch(
            lats,
            tgts,
            mods,
            ts,
            local_indices=my.sample_indices,
            sp_size=my.sp_size,
            sp_local_rank=sp_local_rank,
        )

        def _zero():
            for p in model.parameters():
                p.grad = None

        def _fwd_bwd() -> float:
            preds = model(
                lb.latents,
                lb.positions,
                lb.modality_ids,
                lb.timesteps,
                sample_lengths=lb.sample_lengths,
                padded_lengths=lb.padded_lengths,
                sp_size=lb.sp_size,
                relay_route=rr,
            )
            bwd_loss, mean_loss = compute_hot_switch_mse_loss(
                preds, lb.targets, lb.valid_mask, fsdp_averages_grads=True
            )
            bwd_loss.backward()
            drain_backward_sends()
            return float(mean_loss.item())

        # 1. Verify 5-pass numerical gate PASSES with active transfers
        res = run_relay_gate(
            model=model,
            fwd_bwd_fn=_fwd_bwd,
            zero_grad_fn=_zero,
            verbose=False,
        )
        assert res.passed, f"MiniMax H3 gate failed (unit_layers={unit_layers}): {res.bad}"
        assert max(res.loss_rel.values()) < 1e-5
        assert max(res.total.values()) < 1e-3

        # Verify actual P2P traffic happened during relaym
        sent = torch.tensor([COMM.bytes_sent], dtype=torch.int64)
        dist.all_reduce(sent, op=dist.ReduceOp.SUM)
        assert int(sent.item()) > 0, "Expected non-zero P2P transfer in MiniMax H3 relaym"

        # 2. Verify real AdamW optimization steps decrease loss on fixed batch
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
        RUNTIME.mode = "relaym"
        RUNTIME.plan_cache.clear()
        losses = []
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            losses.append(_fwd_bwd())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        assert losses[-1] < losses[0], f"Expected AdamW loss decrease, got {losses}"
    finally:
        reset_comm_state()
        dist.destroy_process_group()


@pytest.mark.parametrize("unit_layers", [2, 4])
def test_minimax_h3_fsdp2_ac_gate_and_adamw(unit_layers: int):
    port = _find_free_port()
    mp.spawn(_worker_h3_e2e_and_train, args=(4, port, unit_layers), nprocs=4, join=True)


@pytest.mark.parametrize("preset", ["video_tiers", "discrete_pack", "long_tail_sp"])
def test_minimax_h3_constructed_workloads_improve_over_v1(preset: str):
    from torchtitan.experiments.hot_switch_relay.workload_gen import (
        analyze_workload,
        generate_workload,
    )

    rows = generate_workload(preset, world_size=8, steps=8, seed=2026)
    assert len(rows) == 8
    assert all(L % 8 == 0 and L >= 8 for row in rows for L in row)
    st = analyze_workload(
        rows, preset=preset, world_size=8, unit_layers=4, outlier_threshold=1.0
    )
    assert st.hs_v1_avg_pred_delta_pct > 5.0
    assert st.relay_avg_pred_delta_pct < st.hs_v1_avg_pred_delta_pct
    assert st.theo_speedup > 1.03
    assert st.avg_moving_samples > 0.0


def test_summarize_h3_results_markdown():
    from torchtitan.experiments.hot_switch_relay.summarize_h3_results import (
        build_markdown_report,
    )

    sample = {
        "world_size": 8,
        "gpu_name": "NVIDIA H100",
        "dtype": "bfloat16",
        "workload": "discrete_pack",
        "unit_layers": 4,
        "bwd": "v6",
        "outlier_threshold": 1.0,
        "warmup_steps": 2,
        "bench_steps": 14,
        "arch": {
            "num_layers": 16,
            "hidden_size": 5376,
            "num_attention_heads": 56,
            "attention_head_dim": 128,
            "ffn_hidden_size": 14336,
            "trunk_params_B": 10.48,
        },
        "workload_stats": {
            "avg_tokens_per_rank": 10568,
            "hs_v1_avg_pred_delta_pct": 28.05,
            "relay_avg_pred_delta_pct": 8.72,
            "imbal_reduction_pct": 68.9,
            "theo_speedup": 1.1796,
            "sp_size_hist": {1: 80, 2: 20, 4: 28},
        },
        "arms": {
            "static": {
                "avg_step_ms": 1000.0,
                "tflops_per_rank": 220.0,
                "comm_total_mb": 0.0,
                "peak_mem_gib": 42.0,
                "speedup_vs_v1": 1.0,
                "gain_vs_v1_pct": 0.0,
                "mem_overhead_gib": 0.0,
            },
            "relaym": {
                "avg_step_ms": 870.0,
                "tflops_per_rank": 252.9,
                "comm_total_mb": 140.0,
                "peak_mem_gib": 42.4,
                "speedup_vs_v1": 1.1494,
                "gain_vs_v1_pct": 14.94,
                "realization_vs_notransfer_pct": 88.2,
                "realization_vs_theo_pct": 83.2,
                "mem_overhead_gib": 0.4,
            },
            "notransfer": {
                "avg_step_ms": 855.0,
                "tflops_per_rank": 257.3,
                "comm_total_mb": 0.0,
                "peak_mem_gib": 42.1,
                "speedup_vs_v1": 1.1696,
                "gain_vs_v1_pct": 16.96,
                "mem_overhead_gib": 0.1,
            },
        },
        "gate": {"passed": True},
    }
    md = build_markdown_report([sample])
    assert "discrete_pack" in md
    assert "1.1494x (+14.94%)" in md
    assert "PASS" in md


def test_intra_node_only_and_cross_node_selector_fallback():
    from torchtitan.experiments.hot_switch_relay.planner import (
        choose_plan,
        make_plan,
        plan_stats,
        sel_config,
    )

    # 16 SP groups of 4 ranks each across 8 nodes (ranks_per_node=8 => 2 groups/node).
    groups = [(g * 4, 4, list(range(g * 4, (g + 1) * 4))) for g in range(16)]
    cfg = sel_config("win=5,s_per_gb=0.04,inter_mult=3.0,extra_call_s=0.004,min_theory=0.03,t=0.01")

    # Case A: already-balanced (~2.8% imbalance, like route4-pair-wide) -> must fall back to static.
    bal_cost: dict[int, float] = {}
    bal_toks: dict[int, int] = {}
    for g, (_r0, sp, sids) in enumerate(groups):
        base = 25000.0 + (750.0 if g == 0 else (-50.0 if g >= 12 else 0.0))
        for sid in sids:
            bal_cost[sid] = base * sp / len(sids)
            bal_toks[sid] = int(30000 * sp / len(sids))
    win_bal, plan_bal, _scores_bal = choose_plan(
        groups,
        bal_cost,
        bal_toks,
        total=50,
        block_size=0,
        hidden=5376,
        cfg=cfg,
        ranks_per_node=8,
    )
    assert win_bal == 0, f"expected static fallback on balanced step, got win={win_bal}"
    assert plan_bal == {}

    # Case B: genuinely imbalanced (~25% imbalance) -> selector activates relaym at N=5.
    imb_cost: dict[int, float] = {}
    imb_toks: dict[int, int] = {}
    for g, (_r0, sp, sids) in enumerate(groups):
        if g < 4:
            vals = [14000.0, 12000.0, 10000.0, 8000.0]
        elif g >= 12:
            vals = [6000.0, 5000.0, 5000.0, 4000.0]
        else:
            vals = [8000.0, 8000.0, 8000.0, 8000.0]
        for sid, v in zip(sids, vals):
            imb_cost[sid] = v * sp
            imb_toks[sid] = int(v * sp)
    win_imb, plan_imb, _scores_imb = choose_plan(
        groups,
        imb_cost,
        imb_toks,
        total=50,
        block_size=0,
        hidden=5376,
        cfg=cfg,
        ranks_per_node=8,
    )
    assert win_imb == 5, f"expected relaym N=5 on imbalanced step, got win={win_imb}"
    assert len(plan_imb) > 0

    # Case C: intra_node_only=True strictly forbids cross-node transfers (cross_node_frac == 0.0)
    # while still balancing heavy/light groups on the same node (even groups heavy, odd light).
    intra_cost: dict[int, float] = {}
    for g, (_r0, sp, sids) in enumerate(groups):
        vals = (
            [14000.0, 12000.0, 10000.0, 8000.0]
            if g % 2 == 0
            else [5000.0, 5000.0, 5000.0, 5000.0]
        )
        for sid, v in zip(sids, vals):
            intra_cost[sid] = v * sp
    cuts_intra, owner_intra, _split_intra = make_plan(
        groups,
        intra_cost,
        5,
        50,
        "relaym",
        ranks_per_node=8,
        intra_node_only=True,
    )
    st_intra = plan_stats(groups, intra_cost, owner_intra, ranks_per_node=8)
    assert len(cuts_intra) > 0
    assert st_intra["cross_node_frac"] == 0.0
    assert st_intra["handoffs_total"] <= len(cuts_intra) * (50 // 5 + 1)


def test_static_cp_and_ladder_3tier_64gpu():
    from torchtitan.experiments.hot_switch_relay.hot_switch_solver import (
        assignments_to_groups,
        build_static_cp_assignments,
        compute_per_sample_weight,
        hot_switch_solve,
    )
    from torchtitan.experiments.hot_switch_relay.planner import (
        choose_plan,
        make_plan,
        plan_stats,
        sel_config,
    )
    from torchtitan.experiments.hot_switch_relay.workload_gen import generate_workload

    rows = generate_workload(
        "ladder_3tier", world_size=64, steps=16, seed=2026, tok_scale=2.5
    )
    bench = rows[2:]
    cfg = sel_config(
        "win=5,s_per_unit=1.85e-5,s0=0.0,s_per_gb=0.04,inter_mult=3.0,extra_call_s=0.004,min_theory=0.03,t=0.01"
    )
    scp_c, dyn_c, rel_c = [], [], []
    on_cnt = 0
    for row in bench:
        flops = compute_per_sample_weight(row, cost_model_type="quadratic", q=2.083e-5, l=1.0)
        asgn_scp = build_static_cp_assignments(row, flops, dp_world_size=64, sp_size=4)
        assert len(asgn_scp) == 64
        scp_c.append(50.0 * max(a.fwd_flops for a in asgn_scp))

        asgn_dyn = hot_switch_solve(
            lengths=row,
            flops=flops,
            dp_world_size=64,
            all_possible_sp_sizes=[1, 2, 4, 8],
            num_heads=56,
            outlier_threshold=1.0,
            pack_shorts_into_long_buckets=True,
            solver_variant="shipping",
        )
        groups = assignments_to_groups(asgn_dyn)
        cost = {i: float(flops[i]) for i in range(len(row))}
        toks = {i: int(row[i]) for i in range(len(row))}
        win, _cuts, _sc = choose_plan(
            groups, cost, toks, 50, 0, 5376, cfg, topo=True, ranks_per_node=8
        )
        if win > 0:
            on_cnt += 1
            _, own, _ = make_plan(groups, cost, win, 50, "relaym", topo=True, ranks_per_node=8)
        else:
            _, own, _ = make_plan(groups, cost, 5, 50, "static", ranks_per_node=8)
        st = plan_stats(groups, cost, own, ranks_per_node=8)
        mean_l = sum(cost.values()) / 64.0
        dyn_c.append(50.0 * mean_l * (1.0 + st["delta_before"]))
        rel_c.append(50.0 * mean_l * (1.0 + st["delta_after"]))

    dyn_vs_scp = sum(scp_c) / sum(dyn_c)
    rel_vs_scp = sum(scp_c) / sum(rel_c)
    rel_vs_dyn = sum(dyn_c) / sum(rel_c)
    assert 1.10 <= dyn_vs_scp <= 1.22, f"DynCP/StaticCP={dyn_vs_scp:.3f}x out of [1.10, 1.22]"
    assert 1.32 <= rel_vs_scp <= 1.45, f"Relay/StaticCP={rel_vs_scp:.3f}x out of [1.32, 1.45]"
    assert rel_vs_dyn >= 1.15, f"Relay/DynCP={rel_vs_dyn:.3f}x too small"
    assert on_cnt == 12, f"expected 12/14 imbalanced ON and 2/14 balanced OFF, got {on_cnt}/14"



