# TailRelay (`RUNBOOK_1201`) Experiment Matrix & Real `ct_v6p6` Workload Bundle

This document maps every experiment in `RUNBOOK_1201.md` to the portable
`torchtitan-official` MiniMax H3 (`50L`, 33B dense multimodal DiT) implementation,
records the real production `ct_v6p6` sample-length distribution, and provides
ready-to-run commands for external GPU clusters (64× H100/PPU-ZW810 96GB or
64× B300 288GB).

---

## 1. Capability Audit vs. `RUNBOOK_1201.md`

| Runbook ID | Paper Experiment | Model in Runbook | Status in `torchtitan-official` | Portable Launcher `EXP` ID |
|---|---|---|---|---|
| **S1-1** (`val05`) | 4L numerical gate + 50L 8-step (`steps 24..31`) `static` vs `relaym@sel` | H3 50L (33B) | **Supported (native)** | `S1-1-gate`, `S1-1` |
| **S1-2** (`val06`) | MoE 4L numerical gate + 24L smoke | MVB4-MoE 24L (110B) | **Not supported** (internal SonicMoE/QuACK not in portable repo) | — |
| **S1-3** (`val06b`) | MoE 24L 8-step anchor | MVB4-MoE 24L (110B) | **Not supported** | — |
| **S1-4** (`val07/07b`) | H3 50L 8-step anchor (`steps 120..127`), 3-tier ladder + gate | H3 50L (33B) | **Supported (native)** | `S1-4` |
| **S1-5** (`val08`) | MoE 24L 8-step full 3-tier ladder | MVB4-MoE 24L (110B) | **Not supported** | — |
| **S2-1..4** (`E2` Main) | H3 50L 32-step Main Table (`120..151`, split `p1: 120..135` & `p2: 136..151`) | H3 50L (33B) | **Supported (native)** | `S2-E2-p1`, `S2-E2-p2`, `S2-E2-full` |
| **S2-5** (`E4/E5-Gate`) | Selector gate ablation (`static`, `relaym@all`, `relaym@sel`) on `120..135` | H3 50L (33B) | **Supported (native)** | `S2-5-gate` |
| **S2-6..8** (`E2/E4` MoE) | MoE 24L 32-step Main Table & Selector ablation | MVB4-MoE 24L (110B) | **Not supported** | — |
| **S2-9** (`E5-Win`) | Window size sweep `N=1(static), 2, 4, 8` + `notransfer@w4` on `SEG_PICK=[120,159,2,72,227,19,45]` | H3 50L (33B) | **Supported (native)** | `S2-9-win` |
| **S2-10** (`E5-Swap`) | Tail-Swap ablation `static`, `relaym@w2ns`, `relaym@w2` on `SEG_PICK=[120,86,243,143,59,192,197]` | H3 50L (33B) | **Supported (native)** | `S2-10-swap` |
| **S2-11** (`E5-Comm`) | Comm schedule ablation (`localfirst` vs `sendfirst`, `relay` vs `relaym`, `notransfer`) | MoE 24L in runbook | **Supported on H3 50L** (portable dense substitute on `120..135`) | `S2-11-comm` |
| **S2-12** (`E6` Weak Scaling) | Weak scaling `16G (gbs=10)` / `32G (gbs=20)` / `64G (gbs=40)` on `120..131` | H3 50L (33B) | **Supported (native)** | `S2-12-w16`, `S2-12-w32`, `S2-12-w64` |
| **S2-13** (`E6-HSDP64`) | 64G HSDP (`dp_replicate=2 × dp_shard=32`, `--relay-shard-size 32`) on `120..131` | H3 50L (33B) | **Supported (native)** | `S2-13-hsdp64` |
| **Stage 2E** (`E7`) | 500-step continuous AdamW convergence (`gbs=32`, `steps 0..499`), `static` vs `relaym@sel` | H3 50L (33B) | **Supported (native)** | `S2-E7-base`, `S2-E7-relay` |

---

## 2. Recorded Real Production Workload (`ct_v6p6`)

All workload JSONs in `configs/workloads/real_ct_v6p6/` are extracted verbatim from
the production multimodal length stream `ct_v6p6` (`streamlens_v6p6_m131072.npz`,
131,072 samples × 3 modalities). Full percentile statistics and per-window metadata
are recorded in `configs/workloads/real_ct_v6p6/ct_v6p6_distribution_stats.json`.

### Stream Distribution Summary (131,072 samples)

- **Total per-sample length (`sum` across 3 modalities)**:
  - `min (p0)` = `21,970` | `p10` = `75,580` | `p25` = `102,424` | **`p50` = `141,348`** | `p75` = `182,812` | **`p90` = `232,976`** | **`p99` = `290,009`** | **`max (p100)` = `520,285`**
  - `mean` = `144,242`, `std` = `64,002` (`CV = 0.4437`)
- **Two exported hardware-matched scales (identical relative distribution)**:
  - **`raw` (`1.00×`, aligned to 16)**: Unmodified real `ct_v6p6` lengths (`maxTk/rank ~ 146k–164k`). Use on **B300 288GB** or multi-node H200 with high HBM.
  - **`96g` (`0.28×`, aligned to 16)**: Exact same real `ct_v6p6` sample-length ratios scaled proportionally by `0.28×` (`maxTk/rank <= ~46k` with `--outlier-threshold 1.2`). **OOM-safe on 80GB/96GB H100 & PPU-ZW810** while reproducing the exact 3-tier speedup ladder.

### Offline Predicted 3-Tier Speedups (`Static CP (SP=8)` : `DynCP v1` : `+TailRelay`, `ot=1.2`)

| Workload File Stem | Runbook IDs | Scale | `avgTk/rk` | `maxTk/rk (S/D)` | `Static CP` | `DynCP v1` | `+TailRelay` | `Relay / DynCP` |
|---|---|---|---|---|---|---|---|---|
| `ct_v6p6_val05_s24_31_g40` | S1-1 | `raw` / `96g` | 87.3k / 24.4k | 142k/149k \| 40k/42k | 1.000× | 1.215× / 1.101× | **1.441× / 1.343×** | **1.186× / 1.220×** |
| `ct_v6p6_val07_s120_127_g40` | S1-4 | `raw` / `96g` | 92.2k / 25.8k | 146k/143k \| 41k/46k | 1.000× | 1.211× / 1.013× | **1.406× / 1.270×** | **1.161× / 1.254×** |
| `ct_v6p6_main_s120_135_g40` | S2-1..4 p1, S2-5, S2-11 | `raw` / `96g` | 90.6k / 25.4k | 146k/158k \| 41k/46k | 1.000× | 1.230× / 1.097× | **1.441× / 1.357×** | **1.171× / 1.237×** |
| `ct_v6p6_main_s136_151_g40` | S2-1..4 p2 | `raw` / `96g` | 89.6k / 25.1k | 134k/163k \| 38k/45k | 1.000× | 1.183× / 1.107× | **1.428× / 1.334×** | **1.207× / 1.204×** |
| `ct_v6p6_main_s120_151_g40` | S2-1..4 full 32-step | `raw` / `96g` | 90.1k / 25.2k | 146k/163k \| 41k/46k | 1.000× | 1.207× / 1.102× | **1.435× / 1.345×** | **1.188× / 1.221×** |
| `ct_v6p6_e5_win_g40` | S2-9 (`E5-Win`, `N=4`) | `raw` / `96g` | 92.6k / 25.9k | 126k/164k \| 35k/46k | 1.000× | 1.094× / 0.984× | **1.357× / 1.292×** | **1.240× / 1.313×** |
| `ct_v6p6_e5_swap_g40` | S2-10 (`E5-Swap`, `N=2`) | `raw` / `96g` | 89.4k / 25.0k | 130k/160k \| 36k/45k | 1.000× | 1.163× / 1.133× | **1.298× / 1.309×** | **1.116× / 1.155×** |
| `ct_v6p6_e6_w16_s120_131_g10` | S2-12 (`16G`) | `raw` / `96g` | 88.6k / 24.8k | 131k/161k \| 37k/45k | 1.000× | 0.969× / 0.940× | **1.075× / 1.065×** | **1.109× / 1.134×** |
| `ct_v6p6_e6_w32_s120_131_g20` | S2-12 (`32G`) | `raw` / `96g` | 93.5k / 26.2k | 131k/183k \| 37k/51k | 1.000× | 1.120× / 1.007× | **1.336× / 1.268×** | **1.194× / 1.258×** |
| `ct_v6p6_e6_w64_s120_131_g40` | S2-12/13 (`64G` / `HSDP64`) | `raw` / `96g` | 91.7k / 25.7k | 146k/158k \| 41k/46k | 1.000× | 1.229× / 1.066× | **1.429× / 1.336×** | **1.163× / 1.254×** |
| `ct_v6p6_e7_long500_g32` | Stage 2E (`E7`, 500 steps) | `raw` / `96g` | 72.1k / 20.2k | — | — | continuous AdamW | continuous AdamW | loss/grad parity |

> **Why `--outlier-threshold 1.2` matters**: On the real `ct_v6p6` stream, `1.2`
> prevents single-rank `SP=1` outlier assignment, cutting DynCP peak tokens/rank
> by nearly `2×` (`45.6k` vs `89.8k` on `96g`; `163.5k` vs `305.8k` on `raw`) so
> 96GB GPUs stay OOM-free while delivering clean 3-tier speedups.

---

## 3. Running on External GPU Platforms

Use the self-contained launcher `scripts/run_runbook_1201.sh` from the repository root
(`torchtitan-official/`):

```bash
# Example: 8-node × 8-GPU (64 GPUs) on 96GB H100 / PPU-ZW810
# Run on every node with its own NODE_RANK (0..7):
NNODES=8 NODE_RANK=${NODE_RANK} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=29500 \
  SCALE=96g EXP=S1-4 OUT_DIR=./runbook_outputs \
  bash torchtitan/experiments/hot_switch_relay/scripts/run_runbook_1201.sh
```

On **288GB B300** (or H200 with high HBM), set `SCALE=raw` to run the 100%
unmodified raw `ct_v6p6` sequence lengths.

> **High-MFU defaults & 96GB HBM tuning** (`scripts/run_runbook_1201.sh`):
> - Uses `configs/minimax_h3_64gpu_h100_96g.toml` with `--ac-mode selective`
>   (saves FlashAttention / SDPA outputs, avoiding ~64% Attention recomputation),
>   `--compile` (`torch.compile(dynamic=True)` on SwiGLU & AdaLN), and
>   `--reduce-dtype bfloat16`.
> - Does **not** enable `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` by
>   default (incompatible with PPU-ZW810 VMM allocation).
> - On clean 96 GiB GPUs, `AC_STRIDE=1` fits compare-modes runs (`maxTk <= 46k`)
>   and lifts DynCP MFU above 25% (and TailRelay > 32%). If nodes share memory
>   with external jobs or run `E7` AdamW, set `AC_STRIDE=2` (auto-selected for
>   `S2-E7-*`) to keep peak HBM ~62–65 GiB.

### Available `EXP` Targets

- **Stage 1 Validation Gates**:
  - `S1-1-gate`: 4-layer 5-pass numerical equivalence gate (`--gate`, `static` vs `relaym`)
  - `S1-1`: 50L `val05` (`steps 24..31`, `static,relaym@sel`)
  - `S1-4`: 50L `val07` anchor (`steps 120..127`, `static_cp,static,relaym@sel` + `--gate`)
- **Stage 2 Main Table & Ablations (64 GPUs)**:
  - `S2-E2-p1`: Main Table part 1 (`steps 120..135`, `static_cp,static,relaym@sel`)
  - `S2-E2-p2`: Main Table part 2 (`steps 136..151`, `static_cp,static,relaym@sel`)
  - `S2-E2-full`: Main Table full 32 steps (`steps 120..151`, `static_cp,static,relaym@sel`)
  - `S2-5-gate`: Selector Gate ablation (`steps 120..135`, `static,relaym@all,relaym@sel`)
  - `S2-9-win`: Window sweep (`E5-Win`, `static,relaym@w2,relaym@w4,relaym@w8,notransfer@w4`)
  - `S2-10-swap`: Tail-Swap ablation (`E5-Swap`, `static,relaym@w2ns,relaym@w2`)
  - `S2-11-comm`: Comm schedule ablation on H3 (`static,relay@w4@localfirst,relay@w4@sendfirst,relaym@w4@sendfirst,notransfer@w4`)
- **Stage 2D Weak Scaling & HSDP**:
  - `S2-12-w16`: 16 GPUs (`NNODES=2`, `gbs=10`, `steps 120..131`)
  - `S2-12-w32`: 32 GPUs (`NNODES=4`, `gbs=20`, `steps 120..131`)
  - `S2-12-w64`: 64 GPUs (`NNODES=8`, `gbs=40`, `steps 120..131`)
  - `S2-13-hsdp64`: 64 GPUs HSDP (`--hsdp-shard 32 --relay-shard-size 32`, `gbs=40`, `steps 120..131`)
- **Stage 2E 500-Step Convergence (`E7`)**:
  - `S2-E7-base`: 500-step continuous AdamW `static` (`gbs=32`, `steps 0..499`)
  - `S2-E7-relay`: 500-step continuous AdamW `relaym` with `--sel --relay-start-step 2` (`gbs=32`, `steps 0..499`)

Every run writes a structured JSON summary into `${OUT_DIR}/${EXP}_${SCALE}.json`
containing per-arm step times (`avg/p50/p90/min/step_ms_list`), MFU/HFU, P2P comm
volume, peak HBM, 3-tier ladder speedups, and gate residuals.
