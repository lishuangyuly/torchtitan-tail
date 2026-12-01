# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Kuaishou Technology and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Aggregate MiniMax H3 benchmark JSONs into a Layer Relay vs v1 Hot-Switch report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt_pct(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val:+.2f}%" if signed else f"{val:.1f}%"


def build_markdown_report(records: list[dict[str, Any]]) -> str:
    if not records:
        return "# MiniMax H3: Layer Relay vs v1 Hot-Switch Report\n\nNo JSON result files found.\n"

    first = records[0]
    arch = first.get("arch", {})
    lines = [
        "# MiniMax H3: Layer Relay (`relaym`, `v6`) vs v1 Hot-Switch (`static`)",
        "",
        f"- **Hardware**: `{first.get('world_size', '?')}x {first.get('gpu_name', first.get('device', '?'))}` "
        f"(`{first.get('dtype', '?')}`, peak `{first.get('peak_tflops', 0):.0f} TF/s`)",
        f"- **Model**: MiniMax H3 (`L={arch.get('num_layers', '?')}`, `H={arch.get('hidden_size', '?')}`, "
        f"`{arch.get('num_attention_heads', '?')}x{arch.get('attention_head_dim', '?')}`, "
        f"`FFN={arch.get('ffn_hidden_size', '?')}`, `{arch.get('trunk_params_B', '?')}B` trunk)",
        f"- **Parallel/Opt**: `fsdp={first.get('fsdp', '?')}`, `reduce={first.get('reduce_dtype', '?')}`, "
        f"`ac={first.get('ac_mode', '?')}(stride={first.get('ac_selective_stride', 1)})`, "
        f"`compile={first.get('compile', False)}`, `attn={first.get('attn_backend', 'auto')}`",
        f"- **Schedule**: `unit_layers={first.get('unit_layers', '?')}`, `bwd={first.get('bwd', 'v6')}`, "
        f"`outlier_threshold={first.get('outlier_threshold', '?')}`, "
        f"`warmup={first.get('warmup_steps', '?')}`, `bench={first.get('bench_steps', '?')}`",
        "",
        "## End-to-End Speedup & Imbalance Reduction",
        "",
        "| Workload | tok/rank | v1 `pred_delta` | Relay `pred_delta` | Imbal Red. | v1 `static` (ms) | Relay `relaym` (ms) | `notransfer` (ms) | **Speedup vs v1** | Theo. Speedup | Realization (vs NT / Theo) | Comm (MB) | Mem Δ (GiB) | 5-Pass Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for rec in records:
        wl = rec.get("workload", "unknown")
        ws = rec.get("workload_stats", {})
        arms = rec.get("arms", {})
        st = arms.get("static", {})
        rm = arms.get("relaym", arms.get("relay", {}))
        nt = arms.get("notransfer", {})
        gate = rec.get("gate", {})

        v1_ms = st.get("avg_step_ms")
        rm_ms = rm.get("avg_step_ms")
        nt_ms = nt.get("avg_step_ms")
        spd = rm.get("speedup_vs_v1")
        gain = rm.get("gain_vs_v1_pct")
        rz_nt = rm.get("realization_vs_notransfer_pct")
        rz_th = rm.get("realization_vs_theo_pct")
        comm_mb = rm.get("comm_total_mb")
        mem_d = rm.get("mem_overhead_gib")

        spd_str = f"**{spd:.4f}x ({gain:+.2f}%)**" if spd is not None and gain is not None else "—"
        rz_str = f"{_fmt_pct(rz_nt)} / {_fmt_pct(rz_th)}"
        gate_str = (
            "PASS"
            if gate.get("passed") is True
            else ("FAIL" if gate.get("passed") is False else "skipped")
        )

        lines.append(
            f"| `{wl}` "
            f"| {ws.get('avg_tokens_per_rank', 0):.0f} "
            f"| {ws.get('hs_v1_avg_pred_delta_pct', 0):.2f}% "
            f"| {ws.get('relay_avg_pred_delta_pct', 0):.2f}% "
            f"| -{ws.get('imbal_reduction_pct', 0):.1f}% "
            f"| {f'{v1_ms:.2f}' if v1_ms is not None else '—'} "
            f"| {f'{rm_ms:.2f}' if rm_ms is not None else '—'} "
            f"| {f'{nt_ms:.2f}' if nt_ms is not None else '—'} "
            f"| {spd_str} "
            f"| {ws.get('theo_speedup', 1.0):.4f}x "
            f"| {rz_str} "
            f"| {f'{comm_mb:.2f}' if comm_mb is not None else '—'} "
            f"| {f'{mem_d:+.2f}' if mem_d is not None else '—'} "
            f"| {gate_str} |"
        )

    lines.extend(
        [
            "",
            "## Standard 3x MFU (%) / Throughput / Packing Calls & Per-Rank GPU Imbalance",
            "",
            "| Workload | v1 MFU (%) | Relay MFU (%) | NT MFU (%) | Relay HFU (%) | v1 Blk Calls | Relay Blk Calls | v1 GPU Imbal | Relay GPU Imbal | v1 Peak Mem (GiB) | Relay Peak Mem (GiB) | SP Sizes Used |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for rec in records:
        wl = rec.get("workload", "unknown")
        ws = rec.get("workload_stats", {})
        arms = rec.get("arms", {})
        st = arms.get("static", {})
        rm = arms.get("relaym", arms.get("relay", {}))
        nt = arms.get("notransfer", {})
        lines.append(
            f"| `{wl}` "
            f"| {st.get('mfu_pct', 0):.2f}% "
            f"| **{rm.get('mfu_pct', 0):.2f}%** "
            f"| {nt.get('mfu_pct', 0):.2f}% "
            f"| {rm.get('hfu_pct', 0):.2f}% "
            f"| {st.get('avg_block_calls', 0):.0f} "
            f"| {rm.get('avg_block_calls', 0):.0f} "
            f"| {st.get('gpu_time_imbal_pct', 0):.2f}% "
            f"| {rm.get('gpu_time_imbal_pct', 0):.2f}% "
            f"| {st.get('peak_mem_gib', 0):.2f} "
            f"| {rm.get('peak_mem_gib', 0):.2f} "
            f"| `{ws.get('sp_size_hist', {})}` |"
        )

    scp_recs = [r for r in records if "static_cp" in r.get("arms", {})]
    if scp_recs:
        lines.extend(
            [
                "",
                "## 3-Tier Ladder: Static CP (`1.00x`) -> Dynamic CP v1 (`static`) -> +TailRelay (`relaym`)",
                "",
                "| Workload | Static CP (ms / MFU) | DynCP v1 (ms / MFU) | +TailRelay (ms / MFU) | **DynCP / Static CP** | **+TailRelay / Static CP** | Relay / DynCP |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for rec in scp_recs:
            wl = rec.get("workload", "unknown")
            arms = rec.get("arms", {})
            scp = arms.get("static_cp", {})
            st = arms.get("static", {})
            rm = arms.get("relaym", arms.get("relay", {}))
            dyn_s = st.get("speedup_vs_static_cp")
            rel_s = rm.get("speedup_vs_static_cp")
            rd_s = rm.get("speedup_vs_v1")
            lines.append(
                f"| `{wl}` "
                f"| {scp.get('avg_step_ms', 0):.1f} ms / {scp.get('mfu_pct', 0):.2f}% "
                f"| {st.get('avg_step_ms', 0):.1f} ms / {st.get('mfu_pct', 0):.2f}% "
                f"| {rm.get('avg_step_ms', 0):.1f} ms / {rm.get('mfu_pct', 0):.2f}% "
                f"| **{f'{dyn_s:.4f}x' if dyn_s is not None else '—'}** "
                f"| **{f'{rel_s:.4f}x' if rel_s is not None else '—'}** "
                f"| {f'{rd_s:.4f}x' if rd_s is not None else '—'} |"
            )

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Summarize MiniMax H3 Layer Relay vs v1 Hot-Switch benchmark JSONs"
    )
    p.add_argument("files", nargs="+", help="One or more JSON files written by train_h3 --dump-json")
    p.add_argument("--out-md", type=str, default="", help="Optional path to write Markdown report")
    args = p.parse_args(argv)

    records = [json.loads(Path(f).read_text(encoding="utf-8")) for f in args.files]
    md = build_markdown_report(records)
    print(md)
    if args.out_md:
        out = Path(args.out_md)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"[h3-report] written to {out}")


if __name__ == "__main__":
    main()
