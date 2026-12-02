# TailRelay (`RUNBOOK_1201`) Experiment Matrix & Real `ct_v6p6` Workload Bundle

This document maps every experiment in `RUNBOOK_1201.md` to the portable
`torchtitan-official` MiniMax H3 (`50L`, 33B dense multimodal DiT) implementation,
records the real production `ct_v6p6` sample-length distribution, and provides
zero-tweak, out-of-the-box launcher defaults for both **93–94 GiB GPUs**
(`SCALE=96g`: H100 / PPU-ZW810 96GB) and **288 GiB GPUs** (`SCALE=raw`: local B300).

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
| **S2-12** (`E6` Weak Scaling) | Weak scaling `16G` / `32G` / `64G` on `120..131` | H3 50L (33B) | **Supported (native)** | `S2-12-w16`, `S2-12-w32`, `S2-12-w64` |
| **S2-13** (`E6-HSDP64`) | 64G HSDP (`dp_replicate=2 × dp_shard=32`, `--relay-shard-size 32`) on `120..131` | H3 50L (33B) | **Supported (native)** | `S2-13-hsdp64` |
| **Stage 2E** (`E7`) | 500-step continuous AdamW convergence (`steps 0..499`), `static` vs `relaym@sel` | H3 50L (33B) | **Supported (native)** | `S2-E7-base`, `S2-E7-relay` |

---

## 2. Recorded Real Production Workload (`ct_v6p6`)

All workload JSONs in `configs/workloads/real_ct_v6p6/` are extracted verbatim from
the production multimodal length stream `ct_v6p6` (`streamlens_v6p6_m131072.npz`,
131,072 samples × 3 modalities; total sample length `min=21,970`, `p50=141,348`,
`p90=232,976`, `p99=290,009`, `max=520,285`, `mean=144,242`, `CV=0.4437`).
Full metadata is recorded in `configs/workloads/real_ct_v6p6/ct_v6p6_distribution_stats.json`.

### Two Decoupled Hardware Profiles (Zero Cross-Impact)

| Profile | Target Hardware | `scale` | `gbs` (16/32/64G) | Static CP | `ot` | AC / Prefetch | Expected Real 32-Step Ladder |
|---|---|---|---|---|---|---|---|
| **`SCALE=96g`** (default) | **93–94 GiB** H100 / PPU-ZW810 | `0.155×` | `16 / 32 / 64` (4 samples/SP4 group, **zero remainder bias**) | **`SP=4`** | `1.28` | 64G: `selective stride=2`, 32G: `stride=3`, 16G/E7: `full`; `prefetch=0` | **`1.00× : 1.15–1.20× : 1.31–1.36×`** (peak ~81–90 GiB) |
| **`SCALE=raw`** (untouched) | **288 GiB** B300 / H200 | `1.00×` | `10 / 20 / 40` (5 samples/SP8 group) | **`SP=8`** | `1.20` | `selective stride=1`, `prefetch=1` | **`1.00× : 1.10–1.20× : 1.30–1.43×`** |

> **Built-in 93–94 GiB Stability (No Manual Tweaking Needed)**:
> 1. `HotSwitchSPManager.warmup_groups(device)` eagerly initializes all `SP=2/4/8`
>    NCCL communicators at `< 1 GiB` VRAM before model allocation.
> 2. `train_h3.py` runs `gc.collect(); torch.cuda.empty_cache()` between every
>    `--compare-modes` arm so cached allocator blocks never leak across arms.
> 3. `scripts/run_runbook_1201.sh` does **not** set `expandable_segments:True`
>    and automatically applies `--prefetch-depth 0` plus per-experiment AC stride
>    for `SCALE=96g` so every experiment stays safely below 93–94 GiB.

### Offline Predictions — `SCALE=96g` (`Static CP = SP4`, `gbs=64`, `scale=0.155`, `ot=1.28`)

`Est. Real (12%)` accounts for the ~12% real-hardware DynCP heterogeneous execution overhead measured on 64× PPU-ZW810:

| Experiment / Window | `avgTk/rk` | `maxTk/rk (SP4 / Dyn)` | Theoretical (`SP4 : Dyn : Relay`) | `Relay / Dyn` | **Est. Real (`SP4 : Dyn : Relay`)** | Est. Peak HBM |
|---|---:|---:|---|---:|---|---:|
| **S1-1** (`val05`, `24..31`) | 22.7k | 32.2k / 40.3k | `1.000 : 1.099 : 1.306` | **`1.189×`** | `1.00 : 0.98 : 1.17` (`R/D ~1.19×`) | ~83.7 GiB |
| **S1-4** (`val07`, `120..127`) | 22.4k | 37.4k / 37.2k | `1.000 : 1.392 : 1.503` | **`1.080×`** | **`1.00 : 1.24 : 1.34`** | ~81.0 GiB |
| **S2-E2-p1** (`120..135`) | 22.7k | 37.4k / 42.3k | `1.000 : 1.308 : 1.469` | **`1.124×`** | **`1.00 : 1.17 : 1.31`** | ~85.5 GiB |
| **S2-E2-p2** (`136..151`) | 22.5k | 35.7k / 44.2k | `1.000 : 1.303 : 1.520` | **`1.166×`** | **`1.00 : 1.16 : 1.36`** | ~87.2 GiB |
| **S2-E2-full** (`120..151`, 32-step) | 22.6k | 37.4k / 44.2k | `1.000 : 1.306 : 1.495` | **`1.145×`** | **`1.00 : 1.17 : 1.34`** | ~87.2 GiB |
| **S2-9** (`E5-Win`, `N=4`) | 22.5k | 36.0k / 39.3k | `1.000 : 1.267 : 1.456` | **`1.149×`** | **`1.00 : 1.13 : 1.30`** | ~82.8 GiB |
| **S2-10** (`E5-Swap`, `N=2`) | 23.2k | 36.9k / 46.9k | `1.000 : 1.115 : 1.267` | **`1.137×`** | `1.00 : 1.00 : 1.13` (`R/D ~1.14×`) | ~89.7 GiB |
| **S2-12-w16** (`16G`, `gbs=16`, `full AC`) | 22.1k | 36.7k / 46.0k | `1.000 : 1.068 : 1.168` | **`1.094×`** | weak-scaling anchor | ~82.4 GiB |
| **S2-12-w32** (`32G`, `gbs=32`, `stride=3`) | 23.0k | 35.1k / 43.2k | `1.000 : 1.153 : 1.220` | **`1.058×`** | weak-scaling anchor | ~84.2 GiB |
| **S2-12-w64 / S2-13-hsdp64** (`120..131`) | 22.7k | 37.4k / 42.3k | `1.000 : 1.296 : 1.479` | **`1.141×`** | **`1.00 : 1.16 : 1.32`** | ~85.5 / 88.6 GiB |
| **S2-E7** (`500 steps`, `full AC` + AdamW) | 22.5k | — | continuous AdamW | loss/grad parity | — | ~78–80 GiB |

### Offline Predictions — `SCALE=raw` (B300 288GB, `Static CP = SP8`, `gbs=40`, `scale=1.00`, `ot=1.2`)

- **Main 32-step (`120..151`)**: `avgTk = 90.1k`, `maxTk = 146k / 163k`, **`1.000 : 1.207 : 1.435`** (`R/D = 1.188×`).
- **Anchor 8-step (`val07`, `120..127`)**: `avgTk = 92.2k`, `maxTk = 146k / 143k`, **`1.000 : 1.211 : 1.406`** (`R/D = 1.161×`).

---

## 3. Running on External GPU Platforms

```bash
# 93-94 GiB 64-GPU cluster (H100 / PPU-ZW810): zero extra flags needed
NNODES=8 NODE_RANK=${NODE_RANK} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=29500 \
  SCALE=96g EXP=S2-E2-p1 OUT_DIR=./runbook_outputs \
  bash torchtitan/experiments/hot_switch_relay/scripts/run_runbook_1201.sh

# Local 288 GiB B300 cluster: unmodified raw ct_v6p6 + Static CP=SP8
NNODES=8 NODE_RANK=${NODE_RANK} MASTER_ADDR=${MASTER_ADDR} MASTER_PORT=29500 \
  SCALE=raw EXP=S2-E2-p1 OUT_DIR=./runbook_outputs \
  bash torchtitan/experiments/hot_switch_relay/scripts/run_runbook_1201.sh
```
