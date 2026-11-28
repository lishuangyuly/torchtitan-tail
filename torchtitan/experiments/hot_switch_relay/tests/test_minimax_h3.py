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

