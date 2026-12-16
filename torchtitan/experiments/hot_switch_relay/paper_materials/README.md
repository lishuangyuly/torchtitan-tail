# TailRelay Paper Materials & Cross-Platform Handoff Bundle

> **Purpose**: Self-contained final-version context, experimental results, system design notes, and the **Dual Open-Source Model × Dual 2025 Single Open-Source Dataset** multi-node scaling plan (`64G → 128G → 256G → 512G`), organized for seamless continuation on another GPU cluster/platform.
>
> **Scope Rule**: Only final-version documents, reports, and compact summary JSONs are included here (no images, no report-generator scripts, no raw logs, no legacy drafts).

## Directory Index

| File | Contents & Role |
|---|---|
| [DESIGN_AND_METHODOLOGY.md](DESIGN_AND_METHODOLOGY.md) | Final TailRelay algorithm, system optimizations (`relaym@sel`, Relay-Aware FA-Cache, Tail-Swap, SendFirst, `v6` backward, Plan A zero-retry memory surgery), and hard-won cluster engineering pitfalls (including the cross-rack `w2 156GB vs w3 41GB` IB lesson). |
| [FINAL_EXPERIMENT_SUMMARY.md](FINAL_EXPERIMENT_SUMMARY.md) | Complete locked `VALID` experimental results from the B300 platform (through `2026-12-16`): Main Table (H3 + MAGI-2), E1–E6 (`16G–128G` weak scaling & HSDP), E5 (`R0→R6` progressive ablation), **E7 200-step real convergence**, and **2×2 64G Open-Dataset validation** (`UltraVideo` + `Koala-36M`). |
| [OPEN_DATA_DUAL_MODEL_PLAN.md](OPEN_DATA_DUAL_MODEL_PLAN.md) | Actionable experiment & migration plan for replacing the Main Table completely with **2 open-source models (`MiniMax-H3 33B`, `MAGI-2 Preview 114B MoE`) × 2 newest 2025 single open-source datasets (`UltraVideo [Jul 2025]`, `Koala-36M [CVPR 2025]`)** and scaling to `128G / 256G / 512G` on external platforms, plus release-compliance rules. |
| [reports/TAILRELAY_V2_DATA_REPORT.html](reports/TAILRELAY_V2_DATA_REPORT.html) | Final **internal** full HTML experiment report (contains absolute MFU, PFLOP/s, GiB, 16–128G details, E7 200-step curves, and open-dataset validation; **internal analysis only — do NOT distribute externally**). |
| [reports/TAILRELAY_PUBLIC_COMPLIANT_REPORT.html](reports/TAILRELAY_PUBLIC_COMPLIANT_REPORT.html) | Final **public-compliant sanitized** HTML report (auto-verified 0 hits across 56 forbidden compliance rules: relative speedups, normalized scaling `1×S..8×S`, dimensionless efficiency `E(k)`, relative memory delta `%`, E7 relative loss diff, and 2025 open-source datasets). |
| [data/open_datasets_summary.json](data/open_datasets_summary.json) | Exact quantile statistics, H3/MAGI-2 offline predictions, E1 density phase-boundary curve, and E6 weak-scaling curve for `UltraVideo (Jul 2025)` and `Koala-36M (CVPR 2025)`. |
| [data/e7_h3_200st_summary.json](data/e7_h3_200st_summary.json) | Summary statistics of the completed 200-step paired real-training convergence run (DynCP vs +TailRelay). |
| `../configs/workloads/open_2025/` | 36 ready-to-run workload JSONs (`16G / 32G / 64G / 128G / 256G`, 6-step & 12-step Main Table, both `raw` and `96g` profiles) derived strictly from public `UltraVideo` and `Koala-36M` metadata. |

## Recommended Reading Order for the Next Platform / Agent
1. Read `OPEN_DATA_DUAL_MODEL_PLAN.md` to understand the immediate continuation priorities (swapping Main Table to 100% open-source datasets, porting MAGI-2 Preview to `torchtitan-official`, and extending weak scaling to `128G / 256G+`).
2. Read `DESIGN_AND_METHODOLOGY.md` for all architectural details and proven failure modes to avoid.
3. Cross-check `FINAL_EXPERIMENT_SUMMARY.md` and the two HTML reports in `reports/` as reference baselines when validating reproduced speedups on the target cluster.
