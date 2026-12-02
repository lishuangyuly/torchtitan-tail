# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration dataclasses and validation for Hot-Switch SP & Layer Relay."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal


def validate_hot_switch_config(
    *,
    use_packing: bool,
    cp_degree: int,
    all_possible_sp_sizes: list[int],
    dp_degree: int,
) -> None:
    """Validate Hot-Switch parallelism invariants.

    Hot-Switch dynamically borrows DP ranks to form aligned SP groups per
    micro-batch, so static ``cp_degree`` must be 1 and every candidate SP size
    must be a power of two dividing ``dp_degree``.
    """
    assert use_packing, "Hot-Switch requires use_packing=True"
    assert cp_degree == 1, "Hot-Switch requires context_parallel_degree=1"
    assert all_possible_sp_sizes, "all_possible_sp_sizes must be non-empty"
    assert all(s > 0 and (s & (s - 1)) == 0 for s in all_possible_sp_sizes), (
        f"All SP sizes must be powers of 2, got {all_possible_sp_sizes}"
    )
    max_sp = max(all_possible_sp_sizes)
    assert dp_degree % max_sp == 0, (
        f"dp_degree ({dp_degree}) must be divisible by max sp_size ({max_sp})"
    )


@dataclass
class HotSwitchConfig:
    """Configuration for the v1 (legacy) Hot-Switch dynamic SP scheduler."""

    enabled: bool = True
    all_possible_sp_sizes: list[int] = field(default_factory=lambda: [1, 2, 4])
    outlier_threshold: float = 1.3
    pack_shorts_into_long_buckets: bool = True
    usp_ulysses_degree: int = 0
    cost_model_type: Literal["quadratic", "length", "empirical_fwd"] = "quadratic"
    # Default quadratic cost: q * L^2 + l * L (attention + per-token MLP/proj).
    cost_q: float = 1.0e-5
    cost_l: float = 1.0
    # Empty-rank safeguard ablation knob ("shipping" | "nores" | "pre").
    solver_variant: Literal["shipping", "nores", "pre"] = "shipping"
    # Optional synthetic imbalance injection (0.0 = disabled / balanced).
    skew_gain: float = 0.0


@dataclass
class RelayConfig:
    """Configuration for cross-group Layer Relay and its optimizations."""

    enabled: bool = True
    # Number of transformer blocks grouped into one FSDP2 RelayUnit.
    n_layers: int = 2
    # Relay execution mode:
    # - static:     no relay, original forward path
    # - split:      segment moving samples at home (no P2P; numerical baseline)
    # - relay:      same unit plan every unit (samples return home at unit end)
    # - relaym:     time-mirrored odd units (zero transfer at unit boundaries)
    # - notransfer: same compute/buffers as relaym, skips actual P2P
    mode: Literal["static", "split", "relay", "relaym", "notransfer"] = "relaym"
    policy: Literal["sendfirst", "localfirst"] = "sendfirst"
    # Planner window in layers (None defaults to n_layers).
    plan_n: int | None = None
    # Prefer same-node receivers when capacity ties.
    topo: bool = False
    ranks_per_node: int = 8
    # Restrict relay transfers to same-node peers only (zero cross-node IB traffic).
    intra_node_only: bool = False
    # Restrict relay transfers to groups inside the same FSDP shard replica domain
    # (e.g. 32 for 64G HSDP dp_replicate=2 x dp_shard=32; 0 = global).
    shard_size: int = 0
    # Disable the two-sample tail-swap fallback in the planner.
    no_swap: bool = False
    # Repack co-resident segments on non-handoff layers into a single block() call.
    pack_coresident: bool = True
    # Per-microbatch plan selection with communication-overhead term.
    sel: bool = False
    sel_cfg: str = ""
    # Forward state wire format ("native" | "bf16" | "fp8").
    xfer: Literal["native", "bf16", "fp8"] = "native"
    # Backward engine: "v6" (_EarlyPost + _WaitGrad, recommended) or "v5".
    bwd: Literal["v5", "v6"] = "v6"
    # v5 backward knobs:
    bwd_lag: int = 2
    bwd_early: bool = True
    bwd_leaf: bool = True
    bwd_ahead: int = 2
    # v6 backward knobs:
    bwd_prepost: bool = False
    unit_flush: bool = True
    # Incremental history transfer for multi-tensor residual states (e.g. AttnRes).
    inc_hist: bool = False
    # Diagnostic: skip backward P2P transfers (for upper-bound timing only).
    bwd_noxfer: bool = False
    # No-transfer buffer fill: "zero" or "rand".
    nt_fill: Literal["zero", "rand"] = "zero"
    # Optional explicit planner quadratic/linear cost override "q,l".
    cost_ql: str = ""
    # Explicit FSDP2 forward/backward prefetch depth (0 = FSDP2 default).
    fsdp_prefetch_depth: int = 0
    # Zero-fill parameters missing gradients before FSDP2 reduce-scatter.
    fsdp_zero_missing_grads: bool = False
    fsdp_rs_debug: int = 0
    # Optional NCCL CTA cap list for relay P2P communicators (e.g. "0,2").
    nccl_ctas: str = "0"
    # Instrumentation & diagnostics (all off by default).
    timing: bool = False
    trace: bool = False
    trace_dir: str = ""
    p2p_log_dir: str = ""
    hang_dump_s: float = 0.0
    hang_fault: bool = False
    log_plan: bool = True
    # Stress-test host-side delay injection (ms).
    inject_ms: float = 0.0
    inject_p: float = 0.5
    inject_seed: int = 0

    @classmethod
    def from_env(cls, prefix: str = "TT_RELAY_", **overrides) -> "RelayConfig":
        """Build RelayConfig reading optional environment overrides."""

        def _env(key: str, default: str | None = None) -> str | None:
            for p in (prefix, "MVB4_RELAY_"):
                val = os.environ.get(f"{p}{key}")
                if val is not None and val != "":
                    return val
            return default

        cfg = cls()
        if (v := _env("MODE")) is not None:
            cfg.mode = v  # type: ignore[assignment]
        if (v := _env("POLICY")) is not None:
            cfg.policy = v  # type: ignore[assignment]
        if (v := _env("PLAN_N")) is not None:
            cfg.plan_n = int(v)
        if (v := _env("TOPO")) is not None:
            cfg.topo = v == "1"
        if (v := _env("INTRA_NODE_ONLY")) is not None:
            cfg.intra_node_only = v == "1"
        if (v := _env("NO_SWAP")) is not None:
            cfg.no_swap = v == "1"
        if (v := _env("PACK_CORESIDENT")) is not None:
            cfg.pack_coresident = v == "1"
        if (v := _env("SEL")) is not None:
            cfg.sel = v == "1"
        if (v := _env("SEL_CFG")) is not None:
            cfg.sel_cfg = v
        if (v := _env("XFER")) is not None:
            cfg.xfer = v  # type: ignore[assignment]
        if (v := _env("BWD")) is not None:
            cfg.bwd = v  # type: ignore[assignment]
        if (v := _env("BWD_LAG")) is not None:
            cfg.bwd_lag = int(v)
        if (v := _env("BWD_EARLY")) is not None:
            cfg.bwd_early = v == "1"
        if (v := _env("BWD_LEAF")) is not None:
            cfg.bwd_leaf = v == "1"
        if (v := _env("BWD_AHEAD")) is not None:
            cfg.bwd_ahead = int(v)
        if (v := _env("BWD_PREPOST")) is not None:
            cfg.bwd_prepost = v == "1"
        if (v := _env("UNIT_FLUSH")) is not None:
            cfg.unit_flush = v == "1"
        if (v := _env("INC_HIST")) is not None:
            cfg.inc_hist = v == "1"
        if (v := _env("NT_FILL")) is not None:
            cfg.nt_fill = v.strip().lower()  # type: ignore[assignment]
        if (v := _env("COST_QL")) is not None:
            cfg.cost_ql = v
        if (v := _env("NCCL_CTAS")) is not None:
            cfg.nccl_ctas = v
        if (v := _env("TIMING")) is not None:
            cfg.timing = v == "1"
        if (v := _env("TRACE_DIR")) is not None:
            cfg.trace_dir = v
            cfg.trace = True
        if (v := _env("P2P_LOG_DIR")) is not None:
            cfg.p2p_log_dir = v
        if (v := _env("HANG_DUMP_S")) is not None:
            cfg.hang_dump_s = float(v)
        if (v := _env("HANG_FAULT")) is not None:
            cfg.hang_fault = v == "1"
        if (v := _env("INJECT_MS")) is not None:
            cfg.inject_ms = float(v)
        if (v := _env("LOG")) is not None:
            cfg.log_plan = v == "1"
        for k, val in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown RelayConfig field: {k!r}")
            setattr(cfg, k, val)
        return cfg
