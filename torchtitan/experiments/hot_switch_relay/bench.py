# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Standalone end-to-end benchmark & method experiment runner.

Example (CPU / Gloo smoke on 4 processes):
    torchrun --standalone --nproc_per_node=4 \
        -m torchtitan.experiments.hot_switch_relay.bench \
        --device cpu --backend gloo --sp-sizes 1,2,4 --num-layers 8 \
        --unit-layers 2 --modes static,split,relaym,relay,notransfer --gate

Example (GPU / NCCL 8-card experiment with FSDP2 + AC + v6):
    torchrun --standalone --nproc_per_node=8 \
        -m torchtitan.experiments.hot_switch_relay.bench \
        --device cuda --backend nccl --dtype bfloat16 --fsdp --ac \
        --sp-sizes 1,2,4,8 --num-layers 16 --unit-layers 4 \
        --dim 1024 --n-heads 16 --num-samples 24 --min-len 64 --max-len 2048 \
        --modes static,relaym,notransfer --bwd v6 --gate
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.distributed as dist

from .comm import COMM, RUNTIME, drain_backward_sends
from .config import HotSwitchConfig, RelayConfig, validate_hot_switch_config
from .decoder_adapter import (
    RelayTransformer,
    RelayTransformerConfig,
    apply_fsdp_to_relay_model,
    compute_hot_switch_lm_loss,
    install_relay,
)
from .gate import run_relay_gate
from .sampler import (
    HotSwitchMicrobatchScheduler,
    generate_variable_length_microbatch,
)
from .sp_groups import HotSwitchSPManager


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Hot-Switch v1 + Layer Relay experiment & benchmark runner"
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--backend", choices=("gloo", "nccl"), default="gloo")
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--num-layers", type=int, default=8)
    p.add_argument("--unit-layers", type=int, default=2)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--attnres-block-size", type=int, default=0)
    p.add_argument("--sp-sizes", type=str, default="1,2,4")
    p.add_argument("--outlier-threshold", type=float, default=1.3)
    p.add_argument("--num-samples", type=int, default=12)
    p.add_argument("--min-len", type=int, default=16)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument(
        "--dist",
        choices=("uniform", "lognormal", "bimodal"),
        default="lognormal",
    )
    p.add_argument("--modes", type=str, default="static,split,relaym,relay,notransfer")
    p.add_argument("--policy", choices=("sendfirst", "localfirst"), default="sendfirst")
    p.add_argument("--bwd", choices=("v5", "v6"), default="v6")
    p.add_argument("--xfer", choices=("native", "bf16", "fp8"), default="native")
    p.add_argument("--inc-hist", action="store_true")
    p.add_argument("--sel", action="store_true")
    p.add_argument("--fsdp", action="store_true")
    p.add_argument("--ac", action="store_true")
    p.add_argument("--prefetch-depth", type=int, default=0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--gate", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    args = parse_args()
    dist.init_process_group(backend=args.backend)
    try:
        rank = dist.get_rank()
        world = dist.get_world_size()
        if args.device == "cuda":
            local_rank = int(os.environ.get("LOCAL_RANK", rank))
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")

        sp_sizes = [int(x) for x in args.sp_sizes.split(",") if x.strip()]
        validate_hot_switch_config(
            use_packing=True,
            cp_degree=1,
            all_possible_sp_sizes=sp_sizes,
            dp_degree=world,
        )

        # Build Hot-Switch SP process groups.
        sp_mgr = HotSwitchSPManager(
            all_possible_sp_sizes=sp_sizes,
            dp_world_size=world,
            backend=args.backend,
        )

        # Build model identically on every rank.
        torch.manual_seed(args.seed)
        model_cfg = RelayTransformerConfig(
            vocab_size=args.vocab_size,
            dim=args.dim,
            n_layers=args.num_layers,
            n_heads=args.n_heads,
            attnres_block_size=args.attnres_block_size,
        )
        model = RelayTransformer(model_cfg).to(device=device)
        if args.dtype == "bfloat16" and not args.fsdp:
            model = model.to(dtype=torch.bfloat16)
        if args.ac:
            model.enable_activation_checkpointing(True)

        relay_cfg = RelayConfig(
            enabled=True,
            n_layers=args.unit_layers,
            policy=args.policy,
            bwd=args.bwd,
            xfer=args.xfer,
            inc_hist=args.inc_hist,
            sel=args.sel,
            fsdp_prefetch_depth=args.prefetch_depth,
            log_plan=True,
        )
        install_relay(model, n_layers=args.unit_layers, config=relay_cfg)

        if args.fsdp:
            from torch.distributed.device_mesh import init_device_mesh

            mesh = init_device_mesh(args.device, (world,))
            param_dt = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
            apply_fsdp_to_relay_model(
                model,
                dp_mesh=mesh,
                param_dtype=param_dt,
                reduce_dtype=torch.float32,
                prefetch_depth=args.prefetch_depth,
            )

        hs_cfg = HotSwitchConfig(
            all_possible_sp_sizes=sp_sizes,
            outlier_threshold=args.outlier_threshold,
        )
        scheduler = HotSwitchMicrobatchScheduler(
            hs_cfg,
            dp_rank=rank,
            dp_world_size=world,
            num_heads=args.n_heads,
        )

        # Pre-generate micro-batches identically on every rank.
        batches = []
        for s in range(args.warmup + args.steps):
            toks, lbls = generate_variable_length_microbatch(
                num_samples=args.num_samples,
                vocab_size=args.vocab_size,
                min_len=args.min_len,
                max_len=args.max_len,
                distribution=args.dist,
                seed=args.seed + s,
                device=device,
                align_multiple=max(sp_sizes),
            )
            batch, route = scheduler.build_local_microbatch(toks, lbls, step_index=s)
            batches.append((batch, route))
            if rank == 0 and s == 0:
                print(
                    f"[bench] step0 Hot-Switch stats: sp_dist={route.stats['sp_dist']} "
                    f"flops_imbal={route.stats['flops_imbalance_ratio']:.3f} "
                    f"tok_imbal={route.stats['tokens_imbalance_ratio']:.3f}",
                    flush=True,
                )

        def _zero():
            for p in model.parameters():
                p.grad = None

        def _run_one(batch, route) -> float:
            logits = model(
                batch.tokens,
                batch.positions,
                sample_lengths=batch.sample_lengths,
                padded_lengths=batch.padded_lengths,
                sp_size=route.sp_size,
                relay_route=route.relay,
            )
            bwd_loss, mean_loss = compute_hot_switch_lm_loss(
                logits, batch.labels, fsdp_averages_grads=args.fsdp
            )
            bwd_loss.backward()
            drain_backward_sends()
            return float(mean_loss.item())

        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for mode in modes:
            RUNTIME.mode = mode
            RUNTIME.plan_cache.clear()
            times_ms = []
            last_loss = 0.0
            last_bytes = 0
            for idx, (batch, route) in enumerate(batches):
                _zero()
                dist.barrier()
                _sync(device)
                t0 = time.perf_counter()
                last_loss = _run_one(batch, route)
                _sync(device)
                dt = (time.perf_counter() - t0) * 1e3
                if idx >= args.warmup:
                    times_ms.append(dt)
                    last_bytes = COMM.bytes_sent
            avg_ms = sum(times_ms) / max(1, len(times_ms))
            t_max = torch.tensor([avg_ms], device=device)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(
                    f"[bench] mode={mode:<10} bwd={args.bwd} xfer={args.xfer} "
                    f"max_step_ms={t_max.item():.2f} loss={last_loss:.6f} "
                    f"rank0_bytes_sent={last_bytes}",
                    flush=True,
                )

        if args.gate:
            RUNTIME.mode = "relaym"
            RUNTIME.plan_cache.clear()
            # Prefer a batch that actually triggers cross-group relay transfers.
            gate_batch, gate_route = batches[-1]
            for b, r in batches:
                if len(r.relay["groups"]) < world:
                    gate_batch, gate_route = b, r
                    break
            res = run_relay_gate(
                model=model,
                fwd_bwd_fn=lambda: _run_one(gate_batch, gate_route),
                zero_grad_fn=_zero,
            )
            if not res.passed:
                raise SystemExit(f"Relay numerical gate FAILED: {res.bad}")
        del sp_mgr
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
