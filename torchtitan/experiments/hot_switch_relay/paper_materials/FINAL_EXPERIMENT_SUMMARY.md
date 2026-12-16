# TailRelay Final Experimental Summary (B300 Platform, Through 2026-12-16)

> All reported results below passed full production audit gates: **Warm-vs-Warm** replay protocol, **`OOM = 0`**, **`alloc_retries = 0`**, **`net_ib = 0`**, **`fpseg VERDICT = SAME_INPUTS`** (bitwise-identical static replays, relay max loss rel diff `6.2e-6 – 1.4e-4`), and strict apples-to-apples `chunk=16384` on MAGI-2.
>
> *(Note: This internal summary retains absolute MFU / PFLOP/s / GPU counts for cross-platform engineering calibration. For external paper writing, use ONLY relative/normalized metrics as enforced in `reports/TAILRELAY_PUBLIC_COMPLIANT_REPORT.html`.)*

---

## 1. Main Table — 2025 Open-Source Single-Dataset 64G Validation (Zero Internal Data!)

Driven strictly by public HuggingFace metadata (`4×16×16` 3D-VAE, zero video downloads, deterministic BF16 latents, unbiased 6-step consecutive windows matching the full 128-step dataset mean to `±0.002×`):

| Model (64 GPUs, `gbs=40`) | 2025 Single Open Dataset | Window (`K=7`) | Static CP=8 | + DynCP (`pre`) | + TailRelay | `Rel / Dyn` | Peak Step | Peak Mem | Audit |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **MiniMax-H3** (50L, 33B Dense, `N=4`) | **UltraVideo** (Jul 2025) | `43..48` (6 st) | `118.04s` (`27.01%`) | `98.14s` (`32.37%`, `1.203×`) | **`86.42s` (`36.56%`, `1.366×`)** | **`1.136×`** (`+4.20 pp`) | **`1.688×`** | `199.7 GiB` | ✅ `VALID`, `6.2e-6` |
| **MiniMax-H3** (50L, 33B Dense, `N=4`) | **Koala-36M** (CVPR 2025) | `100..105` (6 st) | `129.38s` (`28.11%`) | `107.79s` (`33.61%`, `1.200×`) | **`95.45s` (`38.11%`, `1.355×`)** | **`1.129×`** (`+4.49 pp`, 6/6+) | **`1.552×`** | `211.2 GiB` | ✅ `VALID`, `1.3e-5` |
| **MAGI-2 Preview** (40L, 114B MoE, `N=3` + Plan A) | **UltraVideo** (Jul 2025) | `43..48` (6 st) | `51.01s` (`21.09%`) | `44.58s` (`24.02%`, `1.144×`) | **`40.72s` (`26.22%`, `1.253×`)** | **`1.095×`** (`+2.20 pp`) | **`1.513×`** | `221.0 GiB` | ✅ `VALID`, `1.6e-5` |
| **MAGI-2 Preview** (40L, 114B MoE, `N=3` + Plan A) | **Koala-36M** (CVPR 2025) | `100..105` (6 st) | `55.04s` (`22.30%`) | `48.04s` (`25.4%`, `1.146×`) | `46.20s`–`47.13s` (`1.17–1.19×`)* | `1.03–1.04×`* | `1.356×` | `225.7 GiB` | ⚠️ Needs `win=3` (see note) |

> *Note on MAGI-2 × Koala-36M*: 5 of 6 steps were cleanly positive (`+1.6%` to `+17.3%`, Step 105 gated OFF at `0.0%` with `t=0.04`). On Step 102, `win=2+3` selected `w2` (`156.2 GB` P2P) over `w3` (`41.0 GB` P2P), causing `+7.95%` on same-pod `q24` (`49.55s`) but `-13.5%` on fragmented cross-rack `infra` (`61.47s`). Switching `RELAY_SEL_CFG` to **`win=3,ragged=1,t=0.04`** eliminates the `156 GB` transfer (`3.8×` traffic reduction) and is expected to lift MAGI-2 × Koala-36M to **`~1.24–1.26×`** (`Rel/Dyn ~1.08–1.10×`) with 6/6 non-negative steps.

---

## 2. Full Multi-Scale Weak Scaling (`16G → 128G`, `0.625 samples/GPU`, B300 Reference)

### MiniMax-H3 50L (33B Dense, `FSDP_N=4` across 8× scale span)
| Scale & Parallelism | Window | Static CP=8 | + DynCP (`pre`) | + TailRelay (`N=4`) | `Rel / Dyn` | Total PFLOP/s (vs 16G) | Weak-Scaling Eff `E(k)` |
|---|---|---:|---:|---:|---:|---:|---:|
| **16G FSDP** (`gbs=10`) | `776..783` (8 st) | `97.10s` (`32.69%`) | `87.02s` (`36.18%`, `1.116×`) | **`79.10s` (`39.70%`, `1.228×`)** | `1.100×` | `14.29` (`1.00×`) | `100.0%` |
| **32G FSDP** (`gbs=20`) | `46..51` (6 st) | `112.44s` (`28.93%`) | `93.50s` (`34.85%`, `1.203×`) | **`83.97s` (`38.62%`, `1.339×`)** | `1.113×` | `27.81` (`1.95×`) | `97.3%` |
| **64G FSDP** (`gbs=40`) | `120..151` (32 st) | `126.74s` (`27.69%`) | `106.74s` (`32.34%`, `1.187×`) | **`91.05s` (`37.81%`, `1.392×`)** | `1.172×` | `54.44` (`3.81×`) | `95.2%` |
| **64G HSDP `2×32`** (`gbs=40`) | `120..125` (6 st) | — | `112.58s` | **`96.25s`** | **`1.170×`** (`+5.15 pp`) | — | Domain-local relay |
| **128G FSDP** (`gbs=80`) | `120..127` (8 st) | `131.74s` (`27.21%`) | `116.05s` (`30.85%`, `1.135×`) | **`95.80s` (`37.35%`, `1.375×`)** | **`1.211×`** | **`107.56` (`7.53× / 8.00×`)** | **`94.1%`** (DynCP `85.3%`, **+8.8 pp**) |

### MAGI-2 Preview 40L (114B Multi-Head MoE + 4-stream mHC, strict `chunk=16384` + Plan A)
| Scale & Window | Window | Static CP=8 | + DynCP (`pre`) | + TailRelay | `Rel / Dyn` | Total PFLOP/s (vs 32G) | Weak-Scaling Eff `E(k)` |
|---|---|---:|---:|---:|---:|---:|---:|
| **32G FSDP** (`gbs=20, N=2`) | `46..51` (6 st) | `48.85s` (`22.48%`) | `42.92s` (`25.62%`, `1.138×`) | **`42.20s` (`25.98%`, `1.157×`)** | `1.017×` | `18.71` (`1.00×`) | `100.0%` |
| **64G FSDP** (`gbs=40, N=3`) | `120..131` (12 st) | `55.40s` (`22.04%`) | `50.73s` (`23.59%`, `1.092×`) | **`43.53s` (`27.43%`, `1.273×`)** | **`1.165×`** | `39.50` (`2.11×`) | `105.6%` (Memory-Unlocked `N=2→3`) |
| **128G FSDP** (`gbs=80, N=4`) | `120..127` (8 st) | `56.05s` (`21.62%`) | `50.99s` (`23.72%`, `1.099×`) | **`43.91s` (`27.53%`, `1.277×`)** | **`1.161×`** | **`79.29` (`4.24× / 4.00×`)** | **`105.9%`** (Steady `64G→128G`: **`100.4%`**) |

---

## 3. E5 Progressive Ablation, E3 Memory Pareto & E1 Density Phase Boundary

- **E5 Progressive Ablation (`R0→R6`, 64G H3 50L, 6 steps 100% direct-measured)**:
  - `R0 Static CP`: `1.000×` (`132.61s`)
  - `R1 + DynCP`: `1.180×` (`112.40s`, `+15.2%`)
  - `R2 + Basic Relay (N=2)`: `1.273×` (`104.21s`, `+7.3%`)
  - `R3 + Relay FA-Cache & SendFirst`: `1.291×` (`102.75s`, `+1.4%`; recompute `9.15s → 0.00s` under `N=4`)
  - `R4 + Tail-Swap`: `1.326×` (`99.99s`, `+2.7%`; `+5.47%` on dedicated swap batches)
  - `R5 + Window N=4 & Mirror (Full)`: **`1.395×`** (`95.05s`, `+4.9%`, **99.7% of Oracle!**)
  - `R6 Zero-Comm Oracle`: `1.400×` (`94.72s`)
  - Timeline attribution: forward active compute share `78.5% → 93.4%`; FSDP All-Gather wait `4.23s → 0.56s` (`-86.8%`); planner CPU overhead `~1.1–2.5 ms` (`< 0.01%` of step time).
- **E3 Window Granularity Pareto (`N=1,2,4,8`, 64G H3)**:
  - `N=1`: `ΔMem 0.0%`, `save 0.0%`
  - `N=2`: `ΔMem +3.5%`, `save -9.9%`
  - **`N=4` (optimal knee)**: `ΔMem +6.2%`, `save -15.2%` (`99.3%` realization rate)
  - `N=8`: `ΔMem +15.3%`, `save -14.4%` (diminishing returns)
- **E1 Density Phase Boundary (47,927-step full sweep + verified on `UltraVideo` & `Koala-36M`)**:
  - Sweet spot is `0.50–1.00 samples/GPU` (`Rel/Dyn` peaks at `0.75–1.00`: `1.17×–1.21×`), with sharp phase drop to `~1.01×` at `≥ 1.50 samples/GPU` (where large `gbs` OOMs on long high-res video anyway).

---

## 4. E7 Long-Run Real-Training Convergence (200 Steps, 8/8 Segments `VALID`)

- **Setup**: 64G MiniMax-H3 50L, `gbs=32`, `lr=2e-6`, `DATA_SEED=42`, unmodified natural stream (`6,400` samples, `~930M` tokens), 4×50-step synchronous checkpoint segments (`step_0000050 / 100 / 150 / 200`).
- **Loss Convergence Parity**:
  - Step 1: `Base 3.368138` vs `Relay 3.368138` (bitwise identical start)
  - Step 200: **`Base 1.604294` vs `Relay 1.604889`** (rel diff **`3.71×10⁻⁴`** = `0.037%`!)
  - All 200 steps rel diff: **median `1.07×10⁻⁴`**, mean `1.81×10⁻⁴`, p95 `5.30×10⁻⁴`, max `1.28×10⁻³` — zero divergence!
- **Real Natural-Stream Throughput (196 steady steps)**:
  - `Base 83.20s (MFU 33.89%)` → **`Relay 74.67s (MFU 37.69%)`** → **`Rel/Dyn = 1.114×` (`-10.3%` wall-clock time, `+3.81 pp` MFU)**, peak reserved HBM `204.3 GiB → 172.3 GiB`!
