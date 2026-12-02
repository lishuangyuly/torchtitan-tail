# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TOML-driven MiniMax H3 training & experiment runner (portable, zero internal deps).

Supports:
- Real AdamW + cosine/warmup training loop with gradient clipping and step metrics
  (``step_ms``, ``tokens/s``, ``TFLOP/s/GPU``, ``max_mem_gib``, ``comm_MB``)
- Multi-arm comparison on identical weights & batches (``--compare-modes static,split,relaym,notransfer``)
- Built-in 5-pass numerical gate (``--gate``)
- Synthetic multi-modal packed length distributions or custom length traces (``--lengths-file``)
- Both GPU/NCCL (BF16 + FSDP2 + AC) and CPU/Gloo smoke execution

Example (CPU/Gloo 4-rank smoke):
    CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc_per_node=4 \
      -m torchtitan.experiments.hot_switch_relay.train_h3 \
      --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_cpu_smoke.toml \
      --compare-modes static,split,relaym,notransfer --gate

Example (GPU/NCCL 8-card MiniMax H3):
    torchrun --standalone --nproc_per_node=8 \
      -m torchtitan.experiments.hot_switch_relay.train_h3 \
      --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_8gpu.toml \
      --compare-modes static,relaym,notransfer --gate
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
import tomllib
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .comm import COMM, RUNTIME, drain_backward_sends
from .config import HotSwitchConfig, RelayConfig, validate_hot_switch_config
from .gate import run_relay_gate
from .h3_model import (
    H3ArchConfig,
    H3OmniModel,
    apply_fsdp_to_h3_model,
    compile_h3_model,
    compute_hot_switch_mse_loss,
    generate_h3_multimodal_microbatch,
    h3_cost_ql,
    h3_step_flops,
    h3_step_flops_breakdown,
    install_h3_relay,
    shard_h3_local_batch,
)
from .hot_switch_solver import (
    assignments_to_groups,
    build_static_cp_assignments,
    compute_hot_switch_stats,
    compute_per_sample_weight,
    hot_switch_solve,
)
from .sp_groups import HotSwitchSPManager


def _detect_peak_tflops(gpu_name: str, dtype_str: str) -> float:
    """Return dense BF16/FP16 Tensor Core peak TFLOP/s for standard MFU calculation."""
    name = gpu_name.upper()
    if "B300" in name or "GB300" in name:
        return 2500.0
    if "B200" in name or "GB200" in name or "B100" in name:
        return 2250.0
    if "H200" in name:
        return 989.0
    if "H100" in name:
        return 756.0 if "PCIE" in name else 989.0
    if "A100" in name:
        return 312.0
    if "L40" in name or "4090" in name:
        return 330.0
    return 0.0 if dtype_str == "float32" else 0.0


def load_toml_config(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _load_lengths_file(path: str) -> list[list[int]]:
    """Load per-step sample length lists from a JSON or whitespace-separated text file."""
    p = Path(path)
    txt = p.read_text(encoding="utf-8").strip()
    if p.suffix == ".json" or txt.startswith("["):
        obj = json.loads(txt)
        if obj and isinstance(obj[0], int):
            return [[int(x) for x in obj]]
        return [[int(x) for x in row] for row in obj]
    rows: list[list[int]] = []
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append([int(x) for x in line.replace(",", " ").split()])
    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Portable MiniMax H3 + Hot-Switch v1 + Layer Relay Trainer & Benchmark"
    )
    p.add_argument(
        "--config",
        type=str,
        default=str(
            Path(__file__).resolve().parent / "configs" / "minimax_h3_cpu_smoke.toml"
        ),
        help="Path to MiniMax H3 TOML config file",
    )
    # Optional CLI overrides on top of TOML
    p.add_argument("--device", choices=("cpu", "cuda"), default=None)
    p.add_argument("--backend", choices=("gloo", "nccl"), default=None)
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--unit-layers", type=int, default=None)
    p.add_argument("--plan-n", type=int, default=None, help="Override planner window N (defaults to unit_layers)")
    p.add_argument("--sp-sizes", type=str, default=None, help="Comma-separated SP sizes, e.g. 1,2,4,8")
    p.add_argument(
        "--static-cp-sp",
        type=int,
        default=None,
        help="Fixed SP size for standard round-robin Static CP baseline arm (`static_cp` in --compare-modes)",
    )
    p.add_argument("--outlier-threshold", type=float, default=None, help="Override Hot-Switch outlier_threshold")
    p.add_argument("--solver-variant", choices=("pre", "shipping"), default=None, help="Hot-Switch packing solver variant")
    p.add_argument("--mode", choices=("static", "split", "relaym", "relay", "notransfer"), default=None)
    p.add_argument(
        "--compare-modes",
        type=str,
        default=None,
        help=(
            "Comma-separated arm specs to benchmark on identical steps (disables optimizer step between arms). "
            "Supports @-modifiers, e.g. static_cp,static,relaym@sel,relaym@w2ns,relay@w4@localfirst,notransfer@w4"
        ),
    )
    p.add_argument("--policy", choices=("sendfirst", "localfirst"), default=None)
    p.add_argument("--bwd", choices=("v5", "v6"), default=None)
    p.add_argument("--xfer", choices=("native", "bf16", "fp8"), default=None)
    p.add_argument("--topo", action="store_true", default=None)
    p.add_argument("--no-topo", dest="topo", action="store_false")
    p.add_argument("--intra-node-only", action="store_true", default=None)
    p.add_argument(
        "--relay-shard-size",
        type=int,
        default=None,
        help="Restrict relay transfers within each FSDP shard replica domain (e.g. 32 for 64G HSDP 2x32; 0 = global)",
    )
    p.add_argument("--no-swap", action="store_true", default=None, help="Disable planner two-sample tail-swap fallback")
    p.add_argument("--pack-coresident", action="store_true", default=None)
    p.add_argument("--no-pack-coresident", dest="pack_coresident", action="store_false")
    p.add_argument("--sel", action="store_true", default=None)
    p.add_argument("--no-sel", dest="sel", action="store_false")
    p.add_argument("--sel-cfg", type=str, default=None)
    p.add_argument(
        "--relay-start-step",
        type=int,
        default=None,
        help="In continuous AdamW mode, stay static for step < relay_start_step then enable relay_mode",
    )
    p.add_argument("--fsdp", action="store_true", default=None)
    p.add_argument("--no-fsdp", dest="fsdp", action="store_false")
    p.add_argument("--ac", action="store_true", default=None)
    p.add_argument("--no-ac", dest="ac", action="store_false")
    p.add_argument(
        "--ac-mode",
        choices=("none", "full", "selective"),
        default=None,
        help="Activation checkpointing mode (selective saves Attention/SDPA outputs)",
    )
    p.add_argument(
        "--ac-selective-stride",
        type=int,
        default=None,
        help="Apply selective AC every K layers and full AC on remaining layers (default 1 = all selective)",
    )
    p.add_argument("--compile", action="store_true", default=None, help="Compile SwiGLU & AdaLN with dynamic=True")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument(
        "--attn-backend",
        choices=("auto", "flash_attn", "varlen_sdpa", "sdpa"),
        default=None,
        help="Attention kernel backend (auto prefers FA3/FA2 varlen -> torch varlen -> SDPA)",
    )
    p.add_argument("--reduce-dtype", choices=("float32", "bfloat16"), default=None)
    p.add_argument(
        "--hsdp-shard",
        type=int,
        default=None,
        help="Optional 2D HSDP shard degree (e.g. 8 or 16 on 64 GPUs; 0 = 1D FSDP across world)",
    )
    p.add_argument("--peak-tflops", type=float, default=None, help="Override GPU BF16 peak TFLOP/s for MFU")
    p.add_argument("--prefetch-depth", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--num-samples", type=int, default=None)
    p.add_argument("--min-len", type=int, default=None)
    p.add_argument("--max-len", type=int, default=None)
    p.add_argument("--skew-gain", type=float, default=None)
    p.add_argument("--lengths-file", type=str, default=None, help="Replay custom sample lengths (JSON or lines)")
    p.add_argument(
        "--workload-preset",
        choices=("video_tiers", "discrete_pack", "long_tail_sp", "ladder_3tier"),
        default=None,
        help="Generate a built-in MiniMax H3 multimodal workload for the active world_size",
    )
    p.add_argument("--gate", action="store_true", default=None)
    p.add_argument("--no-gate", dest="gate", action="store_false")
    p.add_argument("--dump-json", type=str, default="", help="Write rank-0 summary metrics to JSON")
    p.add_argument("--seed", type=int, default=None)
    return p.parse_args(argv)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _parse_arm_spec(
    spec: str,
    *,
    base_sel: bool,
    base_plan_n: int | None,
    base_no_swap: bool,
    base_policy: str,
) -> dict[str, Any]:
    """Parse a compare-mode arm specification with optional ``@`` modifiers.

    Examples:
        - ``static_cp``              -> standard round-robin Static CP baseline
        - ``static``                 -> DynCP v1 (no relay)
        - ``relaym``                 -> inherits CLI/TOML sel/plan_n/no_swap/policy
        - ``relaym@sel``             -> forces selector enabled
        - ``relaym@all``             -> forces always-relay (sel=False)
        - ``relaym@w4``              -> fixed window N=4, sel=False
        - ``relaym@w2ns``            -> fixed window N=2, allow_swap=False, sel=False
        - ``relay@w4@localfirst``    -> non-mirrored relay, N=4, localfirst order
        - ``relaym@w4@sendfirst``    -> mirrored relay, N=4, sendfirst order
        - ``notransfer@w4``          -> zero-comm upper bound at N=4
    """
    parts = [p.strip() for p in spec.split("@") if p.strip()]
    if not parts:
        raise ValueError(f"Empty compare-modes arm spec: {spec!r}")
    base = parts[0]
    valid_bases = ("static_cp", "static", "split", "relay", "relaym", "notransfer")
    if base not in valid_bases:
        raise ValueError(f"Unknown arm base mode {base!r} in {spec!r} (expected one of {valid_bases})")
    is_scp = base == "static_cp"
    mode = "static" if is_scp else base
    sel = False if is_scp or base in ("static", "notransfer") else base_sel
    plan_n = base_plan_n
    no_swap = base_no_swap
    policy = base_policy
    for tag in parts[1:]:
        if tag == "sel":
            sel = True
        elif tag == "all":
            sel = False
        elif tag == "ns":
            no_swap = True
        elif tag in ("sendfirst", "localfirst"):
            policy = tag
        elif tag.startswith("w") and len(tag) >= 2:
            body = tag[1:]
            if body.endswith("ns"):
                no_swap = True
                body = body[:-2]
            if not body.isdigit() or int(body) < 1:
                raise ValueError(f"Invalid window modifier {tag!r} in arm spec {spec!r}")
            plan_n = int(body)
            sel = False
        else:
            raise ValueError(f"Unknown modifier {tag!r} in arm spec {spec!r}")
    return {
        "label": spec,
        "is_static_cp": is_scp,
        "mode": mode,
        "sel": sel,
        "plan_n": plan_n,
        "no_swap": no_swap,
        "policy": policy,
    }


def _build_h3_route(
    lengths: list[int],
    *,
    hs_cfg: HotSwitchConfig,
    arch: H3ArchConfig,
    rank: int,
    world: int,
    step_index: int,
    static_cp_sp: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    if hs_cfg.cost_model_type == "h3_flops":
        q, l = h3_cost_ql(arch)
        flops = compute_per_sample_weight(lengths, cost_model_type="quadratic", q=q, l=l)
        cost_meta = {"type": "quadratic", "q": q, "l": l}
    else:
        flops = compute_per_sample_weight(
            lengths,
            cost_model_type=hs_cfg.cost_model_type,
            q=hs_cfg.cost_q,
            l=hs_cfg.cost_l,
        )
        cost_meta = {
            "type": hs_cfg.cost_model_type,
            "q": hs_cfg.cost_q,
            "l": hs_cfg.cost_l,
        }

    if static_cp_sp is not None:
        assignments = build_static_cp_assignments(
            lengths=lengths,
            flops=flops,
            dp_world_size=world,
            sp_size=static_cp_sp,
        )
    else:
        assignments = hot_switch_solve(
            lengths=lengths,
            flops=flops,
            dp_world_size=world,
            all_possible_sp_sizes=hs_cfg.all_possible_sp_sizes,
            num_heads=arch.num_attention_heads,
            outlier_threshold=hs_cfg.outlier_threshold,
            pack_shorts_into_long_buckets=hs_cfg.pack_shorts_into_long_buckets,
            usp_ulysses_degree=hs_cfg.usp_ulysses_degree,
            solver_variant=hs_cfg.solver_variant,
            skew_gain=hs_cfg.skew_gain,
        )
    my = assignments[rank]
    groups = assignments_to_groups(assignments)
    stats = compute_hot_switch_stats(
        assignments, lengths, flops, outlier_threshold=hs_cfg.outlier_threshold
    )
    # Local SP rank within my C5-aligned group
    sp_local_rank = rank % my.sp_size
    relay_route = {
        "key": (step_index, 1 if static_cp_sp is not None else 0),
        "groups": groups,
        "cost": {i: float(flops[i]) for i in range(len(lengths))},
        "tokens": {i: int(lengths[i]) for i in range(len(lengths))},
        "local_order": list(my.sample_indices),
        "cost_model": cost_meta,
    }
    return (my, sp_local_rank, stats), relay_route


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_toml_config(args.config)

    job_c = cfg.get("job", {})
    mod_c = cfg.get("model", {})
    par_c = cfg.get("parallelism", {})
    hs_c = cfg.get("hot_switch", {})
    rel_c = cfg.get("relay", {})
    dat_c = cfg.get("data", {})
    trn_c = cfg.get("training", {})

    device_str = args.device or job_c.get("device", "cpu")
    backend = args.backend or job_c.get("backend", "gloo" if device_str == "cpu" else "nccl")
    dtype_str = args.dtype or job_c.get("dtype", "bfloat16" if device_str == "cuda" else "float32")
    seed = int(args.seed if args.seed is not None else job_c.get("seed", 42))

    dist.init_process_group(backend=backend)
    try:
        rank = dist.get_rank()
        world = dist.get_world_size()
        if device_str == "cuda":
            local_rank = int(os.environ.get("LOCAL_RANK", rank % max(1, torch.cuda.device_count())))
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")

        input_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float32

        # ── Build MiniMax H3 architecture config ──────────────────────────
        arch = H3ArchConfig(
            num_layers=int(args.num_layers if args.num_layers is not None else mod_c.get("num_layers", 50)),
            hidden_size=int(mod_c.get("hidden_size", 5376)),
            num_attention_heads=int(mod_c.get("num_attention_heads", 56)),
            attention_head_dim=int(mod_c.get("attention_head_dim", 128)),
            ffn_hidden_size=int(mod_c.get("ffn_hidden_size", 14336)),
            time_embed_dim=int(mod_c.get("time_embed_dim", 2688)),
            modality_num=int(mod_c.get("modality_num", 3)),
            norm_eps=float(mod_c.get("norm_eps", 1e-5)),
            qk_norm_eps=float(mod_c.get("qk_norm_eps", 1e-5)),
            rope_theta=float(mod_c.get("rope_theta", 10000.0)),
            in_channels=int(mod_c.get("in_channels", 64)),
            out_channels=int(mod_c.get("out_channels", 64)),
            is_causal=bool(mod_c.get("is_causal", False)),
        )

        # ── Hot-Switch config & SP ProcessGroup manager ───────────────────
        compare_mode_list = (
            [m.strip() for m in args.compare_modes.split(",") if m.strip()]
            if args.compare_modes
            else []
        )
        need_static_cp = "static_cp" in compare_mode_list

        if args.sp_sizes is not None:
            sp_sizes = [int(x) for x in args.sp_sizes.split(",") if x.strip()]
        else:
            sp_sizes = [int(x) for x in hs_c.get("all_possible_sp_sizes", [1, 2, 4, 8])]
        # Clamp to world_size so a single config works seamlessly on smaller clusters
        sp_sizes = sorted({s for s in sp_sizes if s <= world and world % s == 0 and arch.num_attention_heads % s == 0})
        if not sp_sizes:
            sp_sizes = [1]

        req_scp = int(
            args.static_cp_sp
            if args.static_cp_sp is not None
            else hs_c.get("static_cp_sp", min(4, max(sp_sizes)))
        )
        # Clamp static_cp_sp to a valid divisor of world & num_attention_heads
        static_cp_sp = req_scp
        while static_cp_sp > 1 and (
            static_cp_sp > world
            or world % static_cp_sp != 0
            or arch.num_attention_heads % static_cp_sp != 0
        ):
            static_cp_sp //= 2
        if need_static_cp and static_cp_sp not in sp_sizes:
            sp_sizes = sorted(set(sp_sizes) | {static_cp_sp})

        validate_hot_switch_config(
            use_packing=True,
            cp_degree=1,
            all_possible_sp_sizes=sp_sizes,
            dp_degree=world,
        )
        sp_mgr = HotSwitchSPManager(
            all_possible_sp_sizes=sp_sizes,
            dp_world_size=world,
            backend=backend,
        )
        sp_mgr.warmup_groups(device)

        hs_cfg = HotSwitchConfig(
            all_possible_sp_sizes=sp_sizes,
            outlier_threshold=float(
                args.outlier_threshold
                if args.outlier_threshold is not None
                else hs_c.get("outlier_threshold", 1.3)
            ),
            pack_shorts_into_long_buckets=bool(hs_c.get("pack_shorts_into_long_buckets", True)),
            solver_variant=str(
                args.solver_variant
                if args.solver_variant is not None
                else hs_c.get("solver_variant", "shipping")
            ),
            cost_model_type=str(hs_c.get("cost_model_type", "h3_flops")),
            skew_gain=float(args.skew_gain if args.skew_gain is not None else hs_c.get("skew_gain", 0.0)),
        )

        # ── Build model & install Layer Relay + FSDP2 + AC ────────────────
        use_fsdp = bool(args.fsdp if args.fsdp is not None else par_c.get("fsdp", True))
        use_ac = bool(args.ac if args.ac is not None else par_c.get("activation_checkpointing", True))
        ac_mode = str(
            args.ac_mode
            if args.ac_mode is not None
            else par_c.get("ac_mode", "full" if use_ac else "none")
        )
        if args.ac is False:
            ac_mode = "none"
        ac_selective_stride = int(
            args.ac_selective_stride
            if args.ac_selective_stride is not None
            else par_c.get("ac_selective_stride", 1)
        )
        use_compile = bool(args.compile if args.compile is not None else par_c.get("compile", False))
        attn_backend = str(
            args.attn_backend if args.attn_backend is not None else par_c.get("attn_backend", "auto")
        )
        reduce_dtype_str = str(
            args.reduce_dtype
            if args.reduce_dtype is not None
            else par_c.get("reduce_dtype", "float32")
        )
        reduce_dtype = torch.bfloat16 if reduce_dtype_str == "bfloat16" else torch.float32
        hsdp_shard = int(
            args.hsdp_shard if args.hsdp_shard is not None else par_c.get("hsdp_shard", 0)
        )
        prefetch_depth = int(
            args.prefetch_depth
            if args.prefetch_depth is not None
            else par_c.get("fsdp_prefetch_depth", 1)
        )
        zero_missing = bool(par_c.get("zero_missing_grads", True))
        ranks_per_node = int(par_c.get("ranks_per_node", min(world, 8)))

        unit_layers = int(args.unit_layers if args.unit_layers is not None else rel_c.get("n_layers", 2))
        plan_n = args.plan_n if args.plan_n is not None else rel_c.get("plan_n", None)
        if plan_n is not None:
            plan_n = int(plan_n)
        relay_shard_size = int(
            args.relay_shard_size
            if args.relay_shard_size is not None
            else rel_c.get("shard_size", 0)
        )
        relay_mode = args.mode or str(rel_c.get("mode", "relaym"))
        relay_cfg = RelayConfig(
            enabled=bool(rel_c.get("enabled", True)),
            mode=relay_mode,
            n_layers=unit_layers,
            plan_n=plan_n,
            policy=args.policy or str(rel_c.get("policy", "sendfirst")),
            bwd=args.bwd or str(rel_c.get("bwd", "v6")),
            xfer=args.xfer or str(rel_c.get("xfer", "native")),
            topo=bool(args.topo if args.topo is not None else rel_c.get("topo", True)),
            ranks_per_node=ranks_per_node,
            intra_node_only=bool(
                args.intra_node_only
                if args.intra_node_only is not None
                else rel_c.get("intra_node_only", False)
            ),
            shard_size=relay_shard_size,
            no_swap=bool(args.no_swap if args.no_swap is not None else rel_c.get("no_swap", False)),
            pack_coresident=bool(
                args.pack_coresident
                if args.pack_coresident is not None
                else rel_c.get("pack_coresident", True)
            ),
            sel=bool(args.sel if args.sel is not None else rel_c.get("sel", False)),
            sel_cfg=args.sel_cfg if args.sel_cfg is not None else str(rel_c.get("sel_cfg", "")),
            inc_hist=bool(rel_c.get("inc_hist", False)),
            nccl_ctas=str(rel_c.get("nccl_ctas", "0")),
            fsdp_prefetch_depth=prefetch_depth,
            log_plan=bool(rel_c.get("log_plan", True)),
        )

        torch.manual_seed(seed)
        model = H3OmniModel(arch).to(device=device)
        model.set_attention_backend(attn_backend)
        if not use_fsdp and input_dtype == torch.bfloat16:
            model = model.to(dtype=torch.bfloat16)
        model.enable_activation_checkpointing(
            ac_mode != "none", mode=ac_mode, selective_stride=ac_selective_stride
        )

        install_h3_relay(model, n_layers=unit_layers, config=relay_cfg)

        mesh_desc = "none"
        if use_fsdp:
            from torch.distributed.device_mesh import init_device_mesh

            if hsdp_shard > 0 and hsdp_shard < world and world % hsdp_shard == 0:
                dp_rep = world // hsdp_shard
                mesh = init_device_mesh(
                    device_str, (dp_rep, hsdp_shard), mesh_dim_names=("dp_replicate", "dp_shard")
                )
                mesh_desc = f"hsdp({dp_rep}x{hsdp_shard})"
            else:
                mesh = init_device_mesh(device_str, (world,))
                mesh_desc = f"fsdp({world})"
            apply_fsdp_to_h3_model(
                model,
                dp_mesh=mesh,
                param_dtype=input_dtype,
                reduce_dtype=reduce_dtype,
                reshard_after_forward=bool(par_c.get("reshard_after_forward", True)),
                prefetch_depth=prefetch_depth,
                zero_missing_grads=zero_missing,
            )

        if use_compile:
            compile_h3_model(model)

        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        peak_tflops = (
            float(args.peak_tflops)
            if args.peak_tflops is not None
            else _detect_peak_tflops(gpu_name, dtype_str)
        )

        if rank == 0:
            q_c, l_c = h3_cost_ql(arch)
            print(
                f"[h3] config={Path(args.config).name} world={world} device={device_str} ({gpu_name}) "
                f"dtype={dtype_str} reduce={reduce_dtype_str} fsdp={mesh_desc} "
                f"ac={ac_mode}(stride={ac_selective_stride}) compile={use_compile} "
                f"attn={attn_backend} prefetch={prefetch_depth} peak_tflops={peak_tflops:.1f}\n"
                f"[h3] arch: L={arch.num_layers} (unit N={unit_layers}) H={arch.hidden_size} "
                f"attn={arch.num_attention_heads}x{arch.attention_head_dim} (inner={arch.attn_inner}) "
                f"ffn={arch.ffn_hidden_size} time_dim={arch.time_embed_dim} mod={arch.modality_num} "
                f"trunk_params={arch.trunk_params() / 1e9:.3f}B cost_ql=({q_c:.3e}, {l_c:.1f}) "
                f"sp_sizes={sp_sizes}",
                flush=True,
            )

        # ── Prepare deterministic micro-batches ───────────────────────────
        warmup_steps = int(args.warmup if args.warmup is not None else trn_c.get("warmup_steps", 1))
        train_steps = int(args.steps if args.steps is not None else trn_c.get("steps", 5))
        total_steps = warmup_steps + train_steps
        num_samples = int(args.num_samples if args.num_samples is not None else dat_c.get("num_samples", 16))
        min_len = int(args.min_len if args.min_len is not None else dat_c.get("min_len", 64))
        max_len = int(args.max_len if args.max_len is not None else dat_c.get("max_len", 1024))
        dist_name = str(dat_c.get("distribution", "lognormal"))
        align_mult = int(dat_c.get("align_multiple", max(sp_sizes)))
        align_mult = max(align_mult, max(sp_sizes))

        custom_lengths = _load_lengths_file(args.lengths_file) if args.lengths_file else None
        if custom_lengths is None and args.workload_preset is not None:
            from .workload_gen import generate_workload

            _presets = ("video_tiers", "discrete_pack", "long_tail_sp", "ladder_3tier")
            custom_lengths = generate_workload(
                args.workload_preset,
                world_size=world,
                steps=total_steps,
                seed=2026 + _presets.index(args.workload_preset) * 101,
                align_multiple=align_mult,
            )

        prepared = []
        prepared_static_cp = []
        step_lengths_log: list[list[int]] = []
        for s in range(total_steps):
            exp_lens = custom_lengths[s % len(custom_lengths)] if custom_lengths else None
            lats, tgts, mods, ts = generate_h3_multimodal_microbatch(
                num_samples=len(exp_lens) if exp_lens else num_samples,
                in_channels=arch.in_channels,
                out_channels=arch.out_channels,
                min_len=min_len,
                max_len=max_len,
                distribution=dist_name,
                explicit_lengths=exp_lens,
                seed=seed + s,
                device=device,
                dtype=input_dtype,
                align_multiple=align_mult,
                modality_num=arch.modality_num,
            )
            lengths = [int(x.shape[0]) for x in lats]
            step_lengths_log.append(lengths)
            (my, sp_local_rank, hs_stats), relay_route = _build_h3_route(
                lengths, hs_cfg=hs_cfg, arch=arch, rank=rank, world=world, step_index=s
            )
            local_batch = shard_h3_local_batch(
                lats,
                tgts,
                mods,
                ts,
                local_indices=my.sample_indices,
                sp_size=my.sp_size,
                sp_local_rank=sp_local_rank,
            )
            s_total = sum(lengths)
            s2 = sum(L * L for L in lengths)
            gemm_fwd, attn_fwd = h3_step_flops_breakdown(arch, arch.num_layers, s_total, s2)
            # Standard PaLM MFU numerator: always 3x forward model FLOPs (no AC recompute)
            model_flops = 3.0 * (gemm_fwd + attn_fwd)
            # Hardware FLOPs (HFU) includes AC recomputation work
            if ac_mode == "none":
                hw_flops = model_flops
            elif ac_mode == "selective":
                # 1/stride layers save Attention (recompute GEMMs only); rest recompute all
                frac_full = float(max(0, ac_selective_stride - 1)) / max(1, ac_selective_stride)
                hw_flops = model_flops + gemm_fwd + frac_full * attn_fwd
            else:
                hw_flops = 4.0 * (gemm_fwd + attn_fwd)
            prepared.append((local_batch, relay_route, hs_stats, s_total, model_flops, hw_flops))
            if need_static_cp:
                (my_scp, sp_lr_scp, hs_scp), rr_scp = _build_h3_route(
                    lengths,
                    hs_cfg=hs_cfg,
                    arch=arch,
                    rank=rank,
                    world=world,
                    step_index=s,
                    static_cp_sp=static_cp_sp,
                )
                lb_scp = shard_h3_local_batch(
                    lats,
                    tgts,
                    mods,
                    ts,
                    local_indices=my_scp.sample_indices,
                    sp_size=my_scp.sp_size,
                    sp_local_rank=sp_lr_scp,
                )
                prepared_static_cp.append(
                    (lb_scp, rr_scp, hs_scp, s_total, model_flops, hw_flops)
                )

        def _zero_grads():
            for p in model.parameters():
                p.grad = None

        def _fwd_bwd(local_batch, relay_route) -> float:
            preds = model(
                local_batch.latents,
                local_batch.positions,
                local_batch.modality_ids,
                local_batch.timesteps,
                sample_lengths=local_batch.sample_lengths,
                padded_lengths=local_batch.padded_lengths,
                sp_size=local_batch.sp_size,
                relay_route=relay_route,
            )
            bwd_loss, mean_loss = compute_hot_switch_mse_loss(
                preds,
                local_batch.targets,
                local_batch.valid_mask,
                fsdp_averages_grads=use_fsdp,
            )
            bwd_loss.backward()
            drain_backward_sends()
            return float(mean_loss.item())

        # ── Compute pre-flight v1 Hot-Switch vs Layer Relay workload stats ─
        from .workload_gen import analyze_workload

        bench_rows = step_lengths_log[warmup_steps:] if warmup_steps < len(step_lengths_log) else step_lengths_log
        wl_label = (
            args.workload_preset
            or (Path(args.lengths_file).stem if args.lengths_file else dist_name)
        )
        wl_stats = analyze_workload(
            bench_rows,
            preset=wl_label,
            world_size=world,
            unit_layers=unit_layers,
            total_layers=arch.num_layers,
            outlier_threshold=hs_cfg.outlier_threshold,
            sp_sizes=sp_sizes,
            arch=arch,
            topo=relay_cfg.topo,
            ranks_per_node=ranks_per_node,
        )
        if rank == 0:
            print(
                f"[h3-workload] name={wl_stats.preset} bench_steps={wl_stats.steps} "
                f"tok/rank={wl_stats.avg_tokens_per_rank:.0f} "
                f"len=[{wl_stats.min_sample_len}, {wl_stats.max_sample_len}] "
                f"v1_pred_delta={wl_stats.hs_v1_avg_pred_delta_pct:.2f}% -> "
                f"relay_pred_delta={wl_stats.relay_avg_pred_delta_pct:.2f}% "
                f"(-{wl_stats.imbal_reduction_pct:.1f}%) "
                f"theo_speedup={wl_stats.theo_speedup:.4f}x "
                f"mov={wl_stats.avg_moving_samples:.1f} off={wl_stats.avg_off_home_pct:.1f}% "
                f"sp_hist={wl_stats.sp_size_hist}",
                flush=True,
            )

        summary: dict[str, Any] = {
            "config": str(args.config),
            "workload": wl_label,
            "world_size": world,
            "device": device_str,
            "gpu_name": gpu_name,
            "peak_tflops": peak_tflops,
            "dtype": dtype_str,
            "reduce_dtype": reduce_dtype_str,
            "fsdp": mesh_desc,
            "ac_mode": ac_mode,
            "ac_selective_stride": ac_selective_stride,
            "compile": use_compile,
            "attn_backend": attn_backend,
            "unit_layers": unit_layers,
            "bwd": relay_cfg.bwd,
            "outlier_threshold": hs_cfg.outlier_threshold,
            "warmup_steps": warmup_steps,
            "bench_steps": len(bench_rows),
            "arch": {
                "num_layers": arch.num_layers,
                "hidden_size": arch.hidden_size,
                "num_attention_heads": arch.num_attention_heads,
                "attention_head_dim": arch.attention_head_dim,
                "ffn_hidden_size": arch.ffn_hidden_size,
                "trunk_params_B": round(arch.trunk_params() / 1e9, 4),
            },
            "workload_stats": wl_stats.__dict__,
        }

        if args.compare_modes:
            # Multi-arm benchmark on identical weights & batches (no optimizer update between arms)
            modes = compare_mode_list
            arm_results: dict[str, Any] = {}
            base_sel = RUNTIME.sel
            base_plan_n = RUNTIME.plan_n
            base_no_swap = RUNTIME.no_swap
            base_policy = RUNTIME.policy
            for arm_str in modes:
                arm = _parse_arm_spec(
                    arm_str,
                    base_sel=base_sel,
                    base_plan_n=base_plan_n,
                    base_no_swap=base_no_swap,
                    base_policy=base_policy,
                )
                is_scp = arm["is_static_cp"]
                arm_mode = arm["mode"]
                arm_sel = arm["sel"]
                RUNTIME.mode = arm_mode
                RUNTIME.sel = arm_sel
                RUNTIME.plan_n = arm["plan_n"]
                RUNTIME.no_swap = arm["no_swap"]
                RUNTIME.policy = arm["policy"]
                RUNTIME.plan_cache.clear()
                _zero_grads()
                if device.type == "cuda":
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                step_ms_list, tflops_list, hw_tflops_list, bytes_list = [], [], [], []
                calls_list, gpu_imbal_list = [], []
                last_loss = 0.0
                arm_prepared = prepared_static_cp if is_scp else prepared
                for s, (lb, rr, _hs, s_tok, m_flops, h_flops) in enumerate(arm_prepared):
                    # During warmup of any relay arm, force sel=False so NCCL P2P channels,
                    # relay send/recv buffers, and packed block shapes are always warmed up
                    # before timed steps begin (avoiding first-selected-step cold-start spikes).
                    if not is_scp and arm_mode not in ("static", "notransfer") and arm_sel:
                        if s < warmup_steps:
                            RUNTIME.sel = False
                        elif s == warmup_steps:
                            RUNTIME.sel = arm_sel
                            RUNTIME.plan_cache.clear()
                    _zero_grads()
                    dist.barrier()
                    _sync(device)
                    t0 = time.perf_counter()
                    last_loss = _fwd_bwd(lb, rr)
                    _sync(device)
                    dt_s = time.perf_counter() - t0
                    t_local = torch.tensor([dt_s], device=device, dtype=torch.float64)
                    t_all = [torch.zeros_like(t_local) for _ in range(world)]
                    dist.all_gather(t_all, t_local)
                    rank_dts = [float(x.item()) for x in t_all]
                    dt_max = max(rank_dts)
                    dt_mean = sum(rank_dts) / max(1, len(rank_dts))
                    gpu_imbal = (dt_max / max(dt_mean, 1e-12) - 1.0) * 100.0
                    b_sum = torch.tensor([COMM.bytes_sent], device=device, dtype=torch.int64)
                    dist.all_reduce(b_sum, op=dist.ReduceOp.SUM)
                    c_sum = torch.tensor(
                        [float(COMM.block_calls) / max(1, lb.sp_size)],
                        device=device,
                        dtype=torch.float64,
                    )
                    dist.all_reduce(c_sum, op=dist.ReduceOp.SUM)
                    if s >= warmup_steps:
                        step_ms_list.append(dt_max * 1e3)
                        tflops_list.append(m_flops / max(dt_max, 1e-9) / 1e12 / world)
                        hw_tflops_list.append(h_flops / max(dt_max, 1e-9) / 1e12 / world)
                        bytes_list.append(int(b_sum.item()))
                        calls_list.append(float(c_sum.item()))
                        gpu_imbal_list.append(gpu_imbal)
                RUNTIME.sel = base_sel
                RUNTIME.plan_n = base_plan_n
                RUNTIME.no_swap = base_no_swap
                RUNTIME.policy = base_policy
                avg_ms = sum(step_ms_list) / max(1, len(step_ms_list))
                # Auto-calibrate selector's s_per_unit from the measured static arm step time
                # (all ranks use the identical all_gathered dt_max average -> collective-safe).
                if arm_str == "static" and step_ms_list:
                    bench_prep = prepared[warmup_steps:] if warmup_steps < len(prepared) else prepared
                    crit_vals = [
                        arch.num_layers
                        * max(
                            (
                                sum(rr_i["cost"][sid] for sid in sids) / sp
                                for _, sp, sids in rr_i["groups"]
                            ),
                            default=0.0,
                        )
                        for _lb_i, rr_i, *_ in bench_prep
                    ]
                    mean_crit = sum(crit_vals) / max(1, len(crit_vals))
                    if mean_crit > 0.0 and avg_ms > 0.0:
                        RUNTIME.auto_s_per_unit = (avg_ms / 1000.0) / mean_crit
                        if rank == 0:
                            print(
                                f"[h3-sel-calib] auto_s_per_unit={RUNTIME.auto_s_per_unit:.4e} "
                                f"(static_avg={avg_ms / 1000.0:.2f}s, mean_crit={mean_crit:.1f})",
                                flush=True,
                            )
                sorted_ms = sorted(step_ms_list) if step_ms_list else [0.0]
                p50_ms = sorted_ms[len(sorted_ms) // 2]
                p90_ms = sorted_ms[min(len(sorted_ms) - 1, int(0.9 * len(sorted_ms)))]
                min_ms = sorted_ms[0]
                avg_tflops = sum(tflops_list) / max(1, len(tflops_list))
                avg_hw_tflops = sum(hw_tflops_list) / max(1, len(hw_tflops_list))
                mfu_pct = (100.0 * avg_tflops / peak_tflops) if peak_tflops > 0 else 0.0
                hfu_pct = (100.0 * avg_hw_tflops / peak_tflops) if peak_tflops > 0 else 0.0
                avg_mb = (sum(bytes_list) / max(1, len(bytes_list))) / (1024.0 * 1024.0)
                avg_calls = sum(calls_list) / max(1, len(calls_list))
                avg_gpu_imbal = sum(gpu_imbal_list) / max(1, len(gpu_imbal_list))
                mem_gib = (
                    torch.cuda.max_memory_allocated(device) / (1024.0**3)
                    if device.type == "cuda"
                    else 0.0
                )
                arm_results[arm_str] = {
                    "avg_step_ms": round(avg_ms, 3),
                    "p50_step_ms": round(p50_ms, 3),
                    "p90_step_ms": round(p90_ms, 3),
                    "min_step_ms": round(min_ms, 3),
                    "step_ms_list": [round(x, 3) for x in step_ms_list],
                    "tflops_per_rank": round(avg_tflops, 3),
                    "hw_tflops_per_rank": round(avg_hw_tflops, 3),
                    "mfu_pct": round(mfu_pct, 2),
                    "hfu_pct": round(hfu_pct, 2),
                    "comm_total_mb": round(avg_mb, 3),
                    "avg_block_calls": round(avg_calls, 1),
                    "gpu_time_imbal_pct": round(avg_gpu_imbal, 2),
                    "peak_mem_gib": round(mem_gib, 3),
                    "last_loss": round(last_loss, 6),
                }
                if rank == 0:
                    print(
                        f"[h3-arm] mode={arm_str:<16} bwd={relay_cfg.bwd} xfer={relay_cfg.xfer} "
                        f"pack={int(relay_cfg.pack_coresident)} "
                        f"avg_step_ms={avg_ms:.2f} (p50={p50_ms:.2f} p90={p90_ms:.2f}) "
                        f"gpu_imbal={avg_gpu_imbal:.2f}% blk_calls={avg_calls:.0f} "
                        f"tflops_3x/rk={avg_tflops:.2f} MFU={mfu_pct:.2f}% HFU={hfu_pct:.2f}% "
                        f"comm_MB={avg_mb:.3f} peak_mem_GiB={mem_gib:.2f} loss={last_loss:.6f}",
                        flush=True,
                    )
            if "static" in arm_results:
                base_ms = arm_results["static"]["avg_step_ms"]
                base_mem = arm_results["static"]["peak_mem_gib"]
                nt_key = next(
                    (k for k in arm_results if k == "notransfer" or k.startswith("notransfer@")),
                    None,
                )
                nt_spd = (
                    base_ms / max(arm_results[nt_key]["avg_step_ms"], 1e-9)
                    if nt_key is not None
                    else None
                )
                theo_spd = float(wl_stats.theo_speedup)
                for m, rec in arm_results.items():
                    spd = base_ms / max(rec["avg_step_ms"], 1e-9)
                    gain_pct = (spd - 1.0) * 100.0
                    rec["speedup_vs_v1"] = round(spd, 4)
                    rec["gain_vs_v1_pct"] = round(gain_pct, 2)
                    rec["mem_overhead_gib"] = round(rec["peak_mem_gib"] - base_mem, 3)
                    if theo_spd > 1.0005:
                        rec["realization_vs_theo_pct"] = round(
                            ((spd - 1.0) / (theo_spd - 1.0)) * 100.0, 1
                        )
                    if nt_spd is not None and nt_spd > 1.0005:
                        rec["realization_vs_notransfer_pct"] = round(
                            ((spd - 1.0) / (nt_spd - 1.0)) * 100.0, 1
                        )
                if rank == 0:
                    print(
                        f"[h3-summary] Layer Relay vs v1 Hot-Switch (static) | "
                        f"workload={wl_label} | theo_speedup={theo_spd:.4f}x:",
                        flush=True,
                    )
                    for m, rec in arm_results.items():
                        rz_nt = rec.get("realization_vs_notransfer_pct")
                        rz_th = rec.get("realization_vs_theo_pct")
                        rz_str = ""
                        if rz_nt is not None:
                            rz_str += f" | real/nt={rz_nt:5.1f}%"
                        if rz_th is not None:
                            rz_str += f" | real/theo={rz_th:5.1f}%"
                        print(
                            f"  {m:<16}: {rec['avg_step_ms']:8.2f} ms | "
                            f"speedup={rec['speedup_vs_v1']:.4f}x ({rec['gain_vs_v1_pct']:+.2f}%)"
                            f"{rz_str} | "
                            f"MFU={rec['mfu_pct']:5.2f}% ({rec['tflops_per_rank']:.1f} TF/s) | "
                            f"comm={rec['comm_total_mb']:.2f} MB | "
                            f"mem={rec['peak_mem_gib']:.2f} GiB ({rec['mem_overhead_gib']:+.2f})",
                            flush=True,
                        )
            if "static_cp" in arm_results:
                scp_ms = arm_results["static_cp"]["avg_step_ms"]
                for m, rec in arm_results.items():
                    s_scp = scp_ms / max(rec["avg_step_ms"], 1e-9)
                    rec["speedup_vs_static_cp"] = round(s_scp, 4)
                    rec["gain_vs_static_cp_pct"] = round((s_scp - 1.0) * 100.0, 2)
                if rank == 0:
                    parts = [f"Static CP (SP={static_cp_sp}) 1.0000x"]
                    if "static" in arm_results:
                        parts.append(
                            f"DynCP v1 (static) {arm_results['static']['speedup_vs_static_cp']:.4f}x"
                        )
                    rm_key = next(
                        (
                            k
                            for k in arm_results
                            if k in ("relaym", "relay")
                            or k.startswith("relaym@")
                            or k.startswith("relay@")
                        ),
                        None,
                    )
                    if rm_key is not None:
                        extra = (
                            f" | Relay/DynCP={arm_results[rm_key]['speedup_vs_v1']:.4f}x"
                            if "speedup_vs_v1" in arm_results[rm_key]
                            else ""
                        )
                        parts.append(
                            f"+TailRelay ({rm_key}) {arm_results[rm_key]['speedup_vs_static_cp']:.4f}x{extra}"
                        )
                    print(f"[h3-ladder] {' -> '.join(parts)}", flush=True)
            summary["arms"] = arm_results
        else:
            # Real AdamW training loop with cosine/linear LR schedule & grad clipping
            lr = float(trn_c.get("lr", 1e-5))
            wd = float(trn_c.get("weight_decay", 1e-2))
            beta1 = float(trn_c.get("beta1", 0.9))
            beta2 = float(trn_c.get("beta2", 0.95))
            max_grad_norm = float(trn_c.get("max_grad_norm", 1.0))
            relay_start_step = int(
                args.relay_start_step
                if args.relay_start_step is not None
                else trn_c.get("relay_start_step", 0)
            )

            optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, betas=(beta1, beta2), weight_decay=wd
            )
            RUNTIME.mode = "static" if relay_start_step > 0 else relay_mode
            RUNTIME.plan_cache.clear()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            train_log = []
            for s, (lb, rr, hs_stats, s_tok, m_flops, h_flops) in enumerate(prepared):
                if relay_start_step > 0 and s == relay_start_step:
                    RUNTIME.mode = relay_mode
                    RUNTIME.plan_cache.clear()
                # Linear warmup then cosine decay
                if s < warmup_steps:
                    cur_lr = lr * float(s + 1) / max(1, warmup_steps)
                else:
                    prog = float(s - warmup_steps) / max(1, train_steps)
                    cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

                optimizer.zero_grad(set_to_none=True)
                dist.barrier()
                _sync(device)
                t0 = time.perf_counter()
                loss_val = _fwd_bwd(lb, rr)
                if max_grad_norm > 0:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    )
                else:
                    grad_norm = 0.0
                optimizer.step()
                _sync(device)
                dt_s = time.perf_counter() - t0
                t_max = torch.tensor([dt_s], device=device, dtype=torch.float64)
                dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                b_sum = torch.tensor([COMM.bytes_sent], device=device, dtype=torch.int64)
                dist.all_reduce(b_sum, op=dist.ReduceOp.SUM)
                dt_max = float(t_max.item())
                tflops_r = m_flops / max(dt_max, 1e-9) / 1e12 / world
                hw_tflops_r = h_flops / max(dt_max, 1e-9) / 1e12 / world
                mfu_r = (100.0 * tflops_r / peak_tflops) if peak_tflops > 0 else 0.0
                hfu_r = (100.0 * hw_tflops_r / peak_tflops) if peak_tflops > 0 else 0.0
                tok_s = s_tok / max(dt_max, 1e-9)
                rec = {
                    "step": s,
                    "loss": round(loss_val, 6),
                    "grad_norm": round(grad_norm, 4),
                    "lr": cur_lr,
                    "step_ms": round(dt_max * 1e3, 2),
                    "tok_per_s": round(tok_s, 1),
                    "tflops_per_rank": round(tflops_r, 3),
                    "mfu_pct": round(mfu_r, 2),
                    "hfu_pct": round(hfu_r, 2),
                    "comm_mb": round(float(b_sum.item()) / (1024.0 * 1024.0), 4),
                    "hs_flops_imbal": round(float(hs_stats.get("flops_imbalance_ratio", 1.0)), 3),
                    "sp_dist": hs_stats.get("sp_dist", {}),
                }
                train_log.append(rec)
                if rank == 0:
                    print(
                        f"[h3-train] step={s:03d} mode={relay_mode} loss={loss_val:.6f} "
                        f"gnorm={grad_norm:.3f} lr={cur_lr:.2e} ms={dt_max * 1e3:.2f} "
                        f"tok/s={tok_s:.0f} MFU={mfu_r:.2f}% ({tflops_r:.1f} TF/s) "
                        f"comm_MB={rec['comm_mb']:.3f} hs_imbal={rec['hs_flops_imbal']:.3f} "
                        f"sp={rec['sp_dist']}",
                        flush=True,
                    )
            summary["train_steps"] = train_log

        # ── Optional 5-pass numerical gate ────────────────────────────────
        run_gate = bool(args.gate if args.gate is not None else trn_c.get("run_gate", False))
        if run_gate:
            prev_sel = RUNTIME.sel
            RUNTIME.sel = False
            RUNTIME.mode = relay_mode if relay_mode not in ("static", "notransfer") else "relaym"
            RUNTIME.plan_cache.clear()
            try:
                # Prefer a step where the relay planner actually moves samples across groups.
                from .planner import relay_search as _relay_search

                gate_lb, gate_rr = prepared[-1][0], prepared[-1][1]
                best_score = (-1, -1.0)
                for lb, rr, hs_st, _, _, _ in prepared:
                    n_mov = len(
                        _relay_search(
                            rr["cost"],
                            rr["groups"],
                            unit_layers,
                            topo=relay_cfg.topo,
                            allow_swap=not relay_cfg.no_swap,
                            ranks_per_node=relay_cfg.ranks_per_node,
                            intra_node_only=relay_cfg.intra_node_only,
                            shard_size=relay_cfg.shard_size,
                        )
                    )
                    cand = (n_mov, float(hs_st.get("flops_imbalance_ratio", 1.0)))
                    if cand > best_score:
                        best_score = cand
                        gate_lb, gate_rr = lb, rr
                res = run_relay_gate(
                    model=model,
                    fwd_bwd_fn=lambda: _fwd_bwd(gate_lb, gate_rr),
                    zero_grad_fn=_zero_grads,
                )
            finally:
                RUNTIME.sel = prev_sel
            summary["gate"] = {
                "passed": res.passed,
                "bad": res.bad,
                "losses": res.losses,
                "max_loss_rel": max(res.loss_rel.values()) if res.loss_rel else 0.0,
                "max_total": max(res.total.values()) if res.total else 0.0,
                "max_transfer": max(res.transfer.values()) if res.transfer else 0.0,
            }
            if not res.passed:
                raise SystemExit(f"MiniMax H3 5-pass Relay Gate FAILED: {res.bad}")

        if rank == 0 and args.dump_json:
            Path(args.dump_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.dump_json).write_text(
                json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
            )
            print(f"[h3] summary written to {args.dump_json}", flush=True)

        del sp_mgr
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
