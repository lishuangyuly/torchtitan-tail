# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Multi-process CPU/Gloo end-to-end distributed tests for Hot-Switch + Layer Relay.

All tests execute strictly on CPU with the ``gloo`` backend (zero GPU usage).
"""

from __future__ import annotations

import os
import socket
import tempfile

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
from torchtitan.experiments.hot_switch_relay.decoder_adapter import (
    RelayTransformer,
    RelayTransformerConfig,
    apply_fsdp_to_relay_model,
    compute_hot_switch_lm_loss,
    install_relay,
)
from torchtitan.experiments.hot_switch_relay.gate import run_relay_gate
from torchtitan.experiments.hot_switch_relay.sampler import (
    HotSwitchMicrobatchScheduler,
    generate_variable_length_microbatch,
)
from torchtitan.experiments.hot_switch_relay.sp_groups import (
    HotSwitchSPManager,
    active_sp_context,
)
from torchtitan.experiments.hot_switch_relay.ulysses_sp import (
    HotSwitchUlyssesVarlenAttention,
    _build_ulysses_sample_permutations,
    shard_packed_samples,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _init_gloo(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)


def _spawn(world: int, fn, *args) -> None:
    port = _find_free_port()
    mp.spawn(fn, args=(world, port, *args), nprocs=world, join=True)


# =============================================================================
# 1. HotSwitchSPManager C5 alignment + Ulysses SP exact numerical parity
# =============================================================================
def _worker_sp_and_ulysses(rank: int, world: int, port: int) -> None:
    _init_gloo(rank, world, port)
    try:
        sp_mgr = HotSwitchSPManager(
            all_possible_sp_sizes=[1, 2, 4],
            dp_world_size=world,
            backend="gloo",
        )
        assert sp_mgr.get_local_rank(1) == 0
        assert sp_mgr.get_local_rank(2) == rank % 2
        assert sp_mgr.get_local_rank(4) == rank

        # Verify Ulysses varlen attention matches sp=1 baseline for sp=2 and sp=4
        torch.manual_seed(11)
        sample_lens = [12, 8, 20]
        H, H_kv, D = 8, 4, 16
        attn = HotSwitchUlyssesVarlenAttention(is_causal=True, scale=D**-0.5)

        q_full = torch.randn(sum(sample_lens), H, D, requires_grad=True)
        k_full = torch.randn(sum(sample_lens), H_kv, D, requires_grad=True)
        v_full = torch.randn(sum(sample_lens), H_kv, D, requires_grad=True)
        with active_sp_context(1):
            out_ref = attn(
                q_full, k_full, v_full, sample_lengths=sample_lens, sp_size=1
            )
        grad_out_full = torch.randn_like(out_ref)
        out_ref.backward(grad_out_full)
        gq_ref = q_full.grad.clone()
        gk_ref = k_full.grad.clone()
        gv_ref = v_full.grad.clone()

        for sp in (2, 4):
            local_r = sp_mgr.get_local_rank(sp)
            # Slice per-sample disjoint chunks identically to shard_packed_samples
            off = 0
            q_parts, k_parts, v_parts, go_parts = [], [], [], []
            for L in sample_lens:
                c = L // sp
                s0 = off + local_r * c
                q_parts.append(q_full.detach()[s0 : s0 + c])
                k_parts.append(k_full.detach()[s0 : s0 + c])
                v_parts.append(v_full.detach()[s0 : s0 + c])
                go_parts.append(grad_out_full[s0 : s0 + c])
                off += L

            q_loc = torch.cat(q_parts, dim=0).clone().requires_grad_(True)
            k_loc = torch.cat(k_parts, dim=0).clone().requires_grad_(True)
            v_loc = torch.cat(v_parts, dim=0).clone().requires_grad_(True)
            go_loc = torch.cat(go_parts, dim=0)
            perm, inv_perm = _build_ulysses_sample_permutations(
                sample_lens, sp, q_loc.device
            )
            with active_sp_context(sp):
                out_sp = attn(
                    q_loc,
                    k_loc,
                    v_loc,
                    sample_lengths=sample_lens,
                    padded_lengths=sample_lens,
                    sp_size=sp,
                    perm=perm,
                    inv_perm=inv_perm,
                )
            out_sp.backward(go_loc)

            # Check local shard matches corresponding slices of ref
            off_full, off_loc = 0, 0
            for L in sample_lens:
                c = L // sp
                s0 = off_full + local_r * c
                assert torch.allclose(
                    out_sp[off_loc : off_loc + c], out_ref[s0 : s0 + c], atol=1e-5, rtol=1e-5
                )
                assert torch.allclose(
                    q_loc.grad[off_loc : off_loc + c], gq_ref[s0 : s0 + c], atol=1e-5, rtol=1e-5
                )
                assert torch.allclose(
                    k_loc.grad[off_loc : off_loc + c], gk_ref[s0 : s0 + c], atol=1e-5, rtol=1e-5
                )
                assert torch.allclose(
                    v_loc.grad[off_loc : off_loc + c], gv_ref[s0 : s0 + c], atol=1e-5, rtol=1e-5
                )
                off_full += L
                off_loc += c
    finally:
        dist.destroy_process_group()


def test_sp_groups_and_ulysses_parity():
    _spawn(4, _worker_sp_and_ulysses)


# =============================================================================
# 2. All Relay modes + v5/v6 + sendfirst/localfirst exact gradient parity
# =============================================================================
def _worker_modes_and_bwd(rank: int, world: int, port: int) -> None:
    _init_gloo(rank, world, port)
    try:
        reset_comm_state()
        HotSwitchSPManager([1, 2, 4], dp_world_size=world, backend="gloo")

        torch.manual_seed(101)
        mcfg = RelayTransformerConfig(
            vocab_size=128, dim=64, n_layers=8, n_heads=4, n_kv_heads=2
        )
        model = RelayTransformer(mcfg)
        rcfg = RelayConfig(enabled=True, mode="relaym", n_layers=2, bwd="v6", log_plan=False)
        install_relay(model, n_layers=2, config=rcfg)

        hs_cfg = HotSwitchConfig(
            all_possible_sp_sizes=[1, 2, 4],
            outlier_threshold=1.3,
            skew_gain=0.9,
        )
        sched = HotSwitchMicrobatchScheduler(hs_cfg, dp_rank=rank, dp_world_size=world, num_heads=4)
        # Skewed lengths + skew_gain guarantees real cross-group relay transfers
        toks = [torch.randint(0, 128, (L,), generator=torch.Generator().manual_seed(100 + i)) for i, L in enumerate([48, 44, 40, 36, 20, 16, 12, 8, 8, 8])]
        lbls = [t.clone() for t in toks]
        batch, route = sched.build_local_microbatch(toks, lbls, step_index=0)

        def _run(mode: str, bwd: str, policy: str):
            for p in model.parameters():
                p.grad = None
            RUNTIME.mode = mode
            RUNTIME.bwd = bwd
            RUNTIME.policy = policy
            RUNTIME.plan_cache.clear()
            logits = model(
                batch.tokens,
                batch.positions,
                sample_lengths=batch.sample_lengths,
                padded_lengths=batch.padded_lengths,
                sp_size=route.sp_size,
                relay_route=route.relay,
            )
            bwd_loss, mean_loss = compute_hot_switch_lm_loss(
                logits, batch.labels, fsdp_averages_grads=False
            )
            bwd_loss.backward()
            drain_backward_sends()
            sent = torch.tensor([COMM.bytes_sent], dtype=torch.int64)
            dist.all_reduce(sent, op=dist.ReduceOp.SUM)
            # Sum gradients across ranks (simulating DP gradient reduction)
            grads = {}
            for name, p in model.named_parameters():
                g = p.grad.detach().clone()
                dist.all_reduce(g, op=dist.ReduceOp.SUM)
                grads[name] = g
            return float(mean_loss.item()), int(sent.item()), grads

        ref_loss, _, ref_grads = _run("static", "v6", "sendfirst")
        for mode in ("split", "relay", "relaym"):
            for bwd in ("v5", "v6"):
                for policy in ("sendfirst", "localfirst"):
                    loss, sent_bytes, grads = _run(mode, bwd, policy)
                    if mode in ("relay", "relaym"):
                        assert sent_bytes > 0, f"Expected real P2P transfer for mode={mode}"
                    assert abs(loss - ref_loss) < 1e-5, (
                        f"Loss mismatch mode={mode} bwd={bwd} policy={policy}: {loss} vs {ref_loss}"
                    )
                    # Verify every home segment passed through all 8 layers
                    if RUNTIME.last and "tags" in RUNTIME.last:
                        for segid, tag in RUNTIME.last["tags"].items():
                            expected = float((segid + 1) * 1000 + mcfg.n_layers)
                            assert abs(tag.item() - expected) < 1e-6
                    for name, rg in ref_grads.items():
                        assert torch.allclose(grads[name], rg, atol=1e-4, rtol=1e-4), (
                            f"Grad mismatch on {name} for mode={mode} bwd={bwd} policy={policy}"
                        )

        # Also exercise notransfer (zero & rand fill) — must run cleanly without hang
        for fill in ("zero", "rand"):
            COMM.nt_fill = fill
            _run("notransfer", "v6", "sendfirst")
    finally:
        reset_comm_state()
        dist.destroy_process_group()


def test_relay_modes_and_bwd_engines_exact_parity():
    _spawn(4, _worker_modes_and_bwd)


# =============================================================================
# 3. FSDP2 + Activation Checkpointing + 5-pass Numerical Gate + sel=True
# =============================================================================
def _worker_fsdp_ac_gate(rank: int, world: int, port: int) -> None:
    _init_gloo(rank, world, port)
    try:
        reset_comm_state()
        HotSwitchSPManager([1, 2, 4], dp_world_size=world, backend="gloo")

        torch.manual_seed(202)
        mcfg = RelayTransformerConfig(vocab_size=128, dim=64, n_layers=8, n_heads=4)
        model = RelayTransformer(mcfg)
        model.enable_activation_checkpointing(True)
        rcfg = RelayConfig(
            enabled=True,
            mode="relaym",
            n_layers=2,
            bwd="v6",
            fsdp_prefetch_depth=1,
            log_plan=False,
        )
        install_relay(model, n_layers=2, config=rcfg)

        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (world,))
        apply_fsdp_to_relay_model(
            model,
            dp_mesh=mesh,
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            prefetch_depth=1,
            zero_missing_grads=True,
        )

        hs_cfg = HotSwitchConfig(all_possible_sp_sizes=[1, 2, 4], outlier_threshold=1.3)
        sched = HotSwitchMicrobatchScheduler(hs_cfg, dp_rank=rank, dp_world_size=world, num_heads=4)
        toks, lbls = generate_variable_length_microbatch(
            num_samples=10,
            vocab_size=128,
            min_len=8,
            max_len=64,
            distribution="lognormal",
            seed=55,
            align_multiple=4,
        )
        batch, route = sched.build_local_microbatch(toks, lbls, step_index=0)

        def _zero():
            for p in model.parameters():
                p.grad = None

        def _fwd_bwd() -> float:
            logits = model(
                batch.tokens,
                batch.positions,
                sample_lengths=batch.sample_lengths,
                padded_lengths=batch.padded_lengths,
                sp_size=route.sp_size,
                relay_route=route.relay,
            )
            bwd_loss, mean_loss = compute_hot_switch_lm_loss(
                logits, batch.labels, fsdp_averages_grads=True
            )
            bwd_loss.backward()
            drain_backward_sends()
            return float(mean_loss.item())

        res = run_relay_gate(
            model=model,
            fwd_bwd_fn=_fwd_bwd,
            zero_grad_fn=_zero,
            verbose=False,
        )
        assert res.passed, f"5-pass Relay Gate failed with FSDP2+AC: {res.bad}"
        assert max(res.loss_rel.values()) < 1e-5
        assert max(res.total.values()) < 1e-3

        # Also test per-step comm-aware selector (sel=True)
        RUNTIME.sel = True
        RUNTIME.sel_cfg = "win=2+4,s_per_gb=0.0,mu=0.0,t=0.0"
        RUNTIME.plan_cache.clear()
        _zero()
        sel_loss = _fwd_bwd()
        assert abs(sel_loss - res.losses["static_a"]) < 1e-5
    finally:
        reset_comm_state()
        dist.destroy_process_group()


def test_fsdp2_ac_and_5pass_gate():
    _spawn(4, _worker_fsdp_ac_gate)


# =============================================================================
# 4. Incremental History Transfer (inc_hist) + AttnRes + bf16 wire + Delay Stress
# =============================================================================
def _worker_inc_hist_and_delay_stress(rank: int, world: int, port: int) -> None:
    _init_gloo(rank, world, port)
    try:
        reset_comm_state()
        HotSwitchSPManager([1, 2, 4], dp_world_size=world, backend="gloo")

        torch.manual_seed(303)
        mcfg = RelayTransformerConfig(
            vocab_size=96,
            dim=64,
            n_layers=8,
            n_heads=4,
            attnres_block_size=2,  # Multi-history residual stream!
        )
        model = RelayTransformer(mcfg)
        rcfg = RelayConfig(
            enabled=True,
            mode="relaym",
            n_layers=2,
            bwd="v6",
            inc_hist=False,
            log_plan=False,
        )
        install_relay(model, n_layers=2, config=rcfg)

        hs_cfg = HotSwitchConfig(
            all_possible_sp_sizes=[1, 2, 4],
            outlier_threshold=1.3,
            skew_gain=0.9,
        )
        sched = HotSwitchMicrobatchScheduler(hs_cfg, dp_rank=rank, dp_world_size=world, num_heads=4)
        # Explicit skewed batch guaranteeing cross-group transfers across all 4 units
        toks = [
            torch.randint(0, 96, (L,), generator=torch.Generator().manual_seed(300 + i))
            for i, L in enumerate([48, 44, 40, 36, 20, 16, 12, 8, 8, 8])
        ]
        lbls = [t.clone() for t in toks]
        batch, route = sched.build_local_microbatch(toks, lbls, step_index=0)

        def _run(mode: str, inc_hist: bool, xfer: str, inject_ms: float = 0.0, bwd: str = "v6"):
            for p in model.parameters():
                p.grad = None
            RUNTIME.mode = mode
            RUNTIME.inc_hist = inc_hist
            RUNTIME.xfer = xfer
            RUNTIME.bwd = bwd
            RUNTIME.inject_ms = inject_ms
            RUNTIME.plan_cache.clear()
            logits = model(
                batch.tokens,
                batch.positions,
                sample_lengths=batch.sample_lengths,
                padded_lengths=batch.padded_lengths,
                sp_size=route.sp_size,
                relay_route=route.relay,
            )
            bwd_loss, mean_loss = compute_hot_switch_lm_loss(
                logits, batch.labels, fsdp_averages_grads=False
            )
            bwd_loss.backward()
            drain_backward_sends()
            total_sent = torch.tensor([COMM.bytes_sent], dtype=torch.int64)
            dist.all_reduce(total_sent, op=dist.ReduceOp.SUM)
            grads = {}
            for name, p in model.named_parameters():
                g = p.grad.detach().clone()
                dist.all_reduce(g, op=dist.ReduceOp.SUM)
                grads[name] = g
            return float(mean_loss.item()), int(total_sent.item()), grads

        loss_static, _, grads_static = _run("static", False, "native")
        loss_full, bytes_full, grads_full = _run("relaym", False, "native")
        loss_inc, bytes_inc, grads_inc = _run("relaym", True, "native")

        assert abs(loss_full - loss_static) < 1e-5
        assert abs(loss_inc - loss_static) < 1e-5
        assert bytes_full > 0
        # inc_hist must strictly reduce transmitted bytes on multi-history AttnRes
        assert bytes_inc < bytes_full, f"Expected bytes_inc ({bytes_inc}) < bytes_full ({bytes_full})"
        for name, rg in grads_static.items():
            assert torch.allclose(grads_inc[name], rg, atol=1e-4, rtol=1e-4), (
                f"inc_hist grad mismatch on {name}"
            )

        # bf16 wire format reduces traffic further and stays numerically close
        loss_bf16, bytes_bf16, _ = _run("relaym", True, "bf16")
        assert bytes_bf16 < bytes_inc
        assert abs(loss_bf16 - loss_static) < 5e-3

        # Random delay injection stress test (verifies FIFO deadlock freedom for v6 & v5)
        for bwd in ("v6", "v5"):
            loss_jit, _, _ = _run("relaym", True, "native", inject_ms=5.0, bwd=bwd)
            assert abs(loss_jit - loss_static) < 1e-5
    finally:
        reset_comm_state()
        dist.destroy_process_group()


def test_inc_hist_bf16_and_delay_stress():
    _spawn(4, _worker_inc_hist_and_delay_stress)


# =============================================================================
# 5. 8-rank Heterogeneous SP Groups + topo + FSDP2 + Relay Gate
# =============================================================================
def _worker_8rank_hetero_sp_fsdp(rank: int, world: int, port: int) -> None:
    _init_gloo(rank, world, port)
    try:
        reset_comm_state()
        HotSwitchSPManager([1, 2, 4, 8], dp_world_size=world, backend="gloo")

        torch.manual_seed(404)
        mcfg = RelayTransformerConfig(vocab_size=96, dim=64, n_layers=8, n_heads=8)
        model = RelayTransformer(mcfg)
        rcfg = RelayConfig(
            enabled=True,
            mode="relaym",
            n_layers=2,
            bwd="v6",
            topo=True,
            ranks_per_node=4,
            log_plan=False,
        )
        install_relay(model, n_layers=2, config=rcfg)

        from torch.distributed.device_mesh import init_device_mesh

        mesh = init_device_mesh("cpu", (world,))
        apply_fsdp_to_relay_model(model, dp_mesh=mesh)

        hs_cfg = HotSwitchConfig(all_possible_sp_sizes=[1, 2, 4, 8], outlier_threshold=1.25)
        sched = HotSwitchMicrobatchScheduler(hs_cfg, dp_rank=rank, dp_world_size=world, num_heads=8)
        # Mix of very long and short samples => heterogeneous sp_sizes across 8 ranks
        toks, lbls = generate_variable_length_microbatch(
            num_samples=18,
            vocab_size=96,
            min_len=8,
            max_len=128,
            distribution="bimodal",
            seed=123,
            align_multiple=8,
        )
        batch, route = sched.build_local_microbatch(toks, lbls, step_index=0)
        # Ensure we actually exercise heterogeneous SP sizes
        sp_set = {sp for _, sp, _ in route.relay["groups"]}
        assert len(sp_set) >= 2, f"Expected heterogeneous SP groups, got {route.relay['groups']}"

        def _zero():
            for p in model.parameters():
                p.grad = None

        def _fwd_bwd() -> float:
            logits = model(
                batch.tokens,
                batch.positions,
                sample_lengths=batch.sample_lengths,
                padded_lengths=batch.padded_lengths,
                sp_size=route.sp_size,
                relay_route=route.relay,
            )
            bwd_loss, mean_loss = compute_hot_switch_lm_loss(
                logits, batch.labels, fsdp_averages_grads=True
            )
            bwd_loss.backward()
            drain_backward_sends()
            return float(mean_loss.item())

        res = run_relay_gate(
            model=model,
            fwd_bwd_fn=_fwd_bwd,
            zero_grad_fn=_zero,
            verbose=False,
        )
        assert res.passed, f"8-rank hetero SP + FSDP2 gate FAILED: {res.bad}"
    finally:
        reset_comm_state()
        dist.destroy_process_group()


def test_8rank_heterogeneous_sp_fsdp_gate():
    _spawn(8, _worker_8rank_hetero_sp_fsdp)
