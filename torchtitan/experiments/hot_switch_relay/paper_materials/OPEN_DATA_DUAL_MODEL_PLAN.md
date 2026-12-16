# Dual Open-Source Model × Dual 2025 Open-Source Dataset Migration & Scaling Plan

> **Goal**: Transition the paper's **entire Main Table (Table 1) and large-scale weak-scaling suite (`64G → 128G → 256G → 512G`)** to **100% open-source models + 100% open-source 2025 datasets** on the target GPU platform via `torchtitan-official`, eliminating all internal dataset/model dependencies while proving linear/near-linear scaling to larger clusters.

---

## 1. Selected Benchmarks (2 Open Models × 2 Newest 2025 Single Open Datasets)

### A. Two Open-Source Full-Depth Video DiT Models
1. **MiniMax-H3 (50L, 33B Dense Multimodal DiT)** — **Already implemented in `torchtitan-official`** (`h3_model.py`, `train_h3.py`, `configs/minimax_h3_*.toml`).
2. **MAGI-2 Preview (40L, 114B Multi-Head MoE + 4-Stream mHC)** — **To be ported to `torchtitan-official`** (next engineering milestone on the target platform):
   - Core architecture: 40 layers, `hidden_size=4096`, 4-stream Manifold-Constrained Hyper-Connections (`mHC`), Multi-Head MoE (`512` routed experts / `top_k=32` / shared expert), 3-modality AdaLN, Q/K RMSNorm.
   - Pure-PyTorch / TorchTitan portable implementation strategy (zero internal dependencies):
     - Replace internal `SonicMoE` / `QuACK` with standard `torch._grouped_mm` (PyTorch ≥ 2.6) or clean grouped GEMM / Triton kernel; keep chunked MoE token dispatch (`chunk=16384`).
     - Keep `FSDP_N=3` (64G) / `FSDP_N=4` (128G–512G) with **`RELAY_SEL_CFG="win=3,ragged=1,t=0.04"`** (64G) or **`win=4,ragged=1,t=0.04`** (128G+), **never `win=2+3` on cross-rack topologies** (prevents the `156 GB vs 41 GB` cross-switch IB saturation observed on Koala-36M Step 102).
     - Enable Plan A memory optimizations (`FSDP_RESHARD_LAST=1`, per-pass relayed-sample 4-stream CPU offload) if GPU HBM ≤ 141 GiB (or use standard FSDP2+EP+AC on 128G–512G 96 GiB H100/PPU clusters).

### B. Two Newest 2025 Single Open-Source Video Datasets (Zero Video Downloads!)
Both datasets require **only lightweight public HuggingFace metadata CSVs** (~15 MB each), tokenized with standard open-source Video-DiT 3D-VAE + 2×2 patchify (`stride = 4×16×16`, zero per-sample reweighting). Pre-extracted ready-to-run workload JSONs are already committed in `configs/workloads/open_2025/`:

| Single Open Dataset | Source & Venue | Standard Tokenization Recipe | Valid Clips | Mean / CV | `p10 / p50 / p90 / p95` | B300 64G Verified (`H3` / `MAGI-2`) |
|---|---|---|---:|---:|---|---|
| **UltraVideo** | `APRIL-AIGC/UltraVideo` (Jul 2025) | Native aspect ratio, area cap ≤ 720p, `20 fps`, `[2s, 15s]`, `4×16×16` | `4,405` | `136.5k` / `0.495` | `62 / 116 / 238 / 256k` | H3 **`1.366×`** (`R/D 1.136×`), MAGI-2 **`1.253×`** (`R/D 1.095×`) |
| **Koala-36M** | `Koala-36M/Koala-36M-v1` (CVPR 2025) | 720p (`1280×720`), `20 fps`, `[2s, 18s]`, `4×16×16` | `9,753` | `140.6k` / `0.441` | `80 / 119 / 238 / 274k` | H3 **`1.355×`** (`R/D 1.129×`), MAGI-2 target **`~1.25×`** (with `win=3`) |

---

## 2. Target-Platform Experiment Plan (Priority Order)

### Phase 1 — Verify `torchtitan-official` on Target Hardware & Finish Main Table (64G)
1. **CPU / 8-GPU Smoke & 5-Pass Numerical Gate**:
   ```bash
   pytest torchtitan/experiments/hot_switch_relay/tests/ -v
   ```
2. **MiniMax-H3 (50L, 33B) Open-Dataset Main Table (`64G`, 12 steps per dataset = 24 steps total)**:
   - Use `configs/workloads/open_2025/ultravideo_2025_main_12st_g64_96g.json` (for 96 GiB GPUs, `SCALE=96g`, `Static CP=SP4`) or `ultravideo_2025_main_12st_g40_raw.json` (for ≥ 141/288 GiB GPUs, `SCALE=raw`, `Static CP=SP8`), and the matching `koala36m_2025_main_12st_*.json`.
   - Arms: `static_cp` (round-robin) vs `static` (v1 DynCP) vs `relaym@sel` (`N=4`, `t=0.05`).
   - Target ladder: `1.00× : 1.16–1.20× : 1.32–1.39×` (`Rel/Dyn ~1.13–1.17×`), `0` OOM / `0` retries.
3. **MAGI-2 Preview (40L, 114B MoE) Port + Open-Dataset Main Table (`64G`, 12 steps per dataset)**:
   - Port `magi2_model.py` + `train_magi2.py` alongside `h3_model.py` (reusing `hot_switch_solver.py`, `planner.py`, `comm.py`, `engine.py`, `gate.py`).
   - Run 4L 5-pass numerical gate (`gate.py`) first, then 40L full 12-step Main Table on `UltraVideo` and `Koala-36M` using **`win=3, t=0.04`** (64G) or **`win=4, t=0.04`** (128G+).

### Phase 2 — Large-Scale Weak Scaling (`16G → 32G → 64G → 128G → 256G → 512G`)
Run weak scaling on **pure open-source `UltraVideo` (and/or `Koala-36M`)** using the pre-generated workloads in `configs/workloads/open_2025/*_e6_w{16,32,64,128,256}_*.json` (for `512G`, extend by slicing `gbs = 320` [`raw`] or `gbs = 512` [`96g`] from the same deterministic stream):

| Scale (`k×S`) | `raw` `gbs` (`0.625/GPU`) | `96g` `gbs` (`1.0/GPU`) | H3 Window | MAGI-2 Window | Key Scientific Claim to Prove |
|---|---:|---:|---|---|---|
| `16G` (`1×S`) | `10` | `16` | `N=4` | — | Weak-scaling origin |
| `32G` (`2×S`) | `20` | `32` | `N=4` | `N=2` | Moderate scale |
| `64G` (`4×S`) | `40` | `64` | `N=4` | `N=3` | Main Table anchor |
| `128G` (`8×S`) | `80` | `128` | `N=4` | `N=4` | Confirm B300 `94.1%` (H3) / `100.4%` steady (MAGI-2) |
| **`256G` (`16×S`)** | `160` | `256` | `N=4` (test `TOPO=1`!) | `N=4` (FSDP or HSDP `2×128`) | **NEW**: Prove near-linear efficiency `E(16) > 90%` while DynCP degrades further |
| **`512G` (`32×S`)** | `320` | `512` | `N=4` (HSDP `2×256` or `4×128`) | `N=4` (HSDP `2×256` or `4×128`) | **NEW**: Prove domain-local HSDP + TailRelay scales smoothly to 512 GPUs without cross-pod P2P congestion |

> **Multi-Pod (`256G / 512G`) Engineering Advice**:
> - Test `HSDP` (e.g., `dp_replicate=2 × dp_shard=128` or `4 × 128` with `--relay-shard-size 128`) so TailRelay P2P stays strictly inside each 128-GPU high-bandwidth pod/rail while preserving the full `~1.17×` `Rel/Dyn` speedup (already verified at `64G HSDP 2×32: 1.170×`).
> - Re-evaluate `topo=True` (same-node/same-rack receiver preference in `planner.py`) and byte-penalty tuning in `plan_score` at `256G–512G` to prevent cross-spine IB saturation.

### Phase 3 — Paper Table Finalization & Compliance Gate
Once the target platform completes the `64G` 12-step open-dataset Main Table and `128G / 256G / 512G` open-dataset weak scaling:
1. Replace Table 1, Fig 1, and Fig 2 completely with the **2 Open Models × 2 Open Datasets (`UltraVideo` + `Koala-36M`)** measurements.
2. Keep E5 progressive ablation (`R0→R6`), E3 memory Pareto, and E7 200-step real convergence (or optionally re-verify E5 on `UltraVideo` if full single-dataset uniformity across every section is desired).

---

## 3. Mandatory External Release Compliance Checklist (Summary)

Before publishing any paper text, figures, tables, appendices, or public repos derived from these results, enforce all rules from `KlingAI Research 对外发布自查准则 (2026-12)`:
- **ZERO absolute efficiency metrics (Rule 1.3)**: No absolute `MFU %`, `TFLOP/s`, `PFLOP/s`, or absolute step seconds paired with model FLOPs. Report **relative speedups (`×`)**, **step-time reduction (`%`)**, **normalized aggregate throughput `Throughput(kS)/Throughput(1×S)`**, and **weak-scaling efficiency `E(k)`**.
- **ZERO hardware/cluster identifiers (Rules 3.1, 4.1–4.3)**: No GPU model names (`B300`, `H100`, `SM100`), no specific GPU counts/cluster size/HBM capacity/training cost (unless an explicit Release Review waiver is granted for small experimental device counts), no vendor/interconnect names (`NVIDIA`, `AMD`, `NVLink`, `NVSwitch`, `InfiniBand`), and no domestic hardware/stack names.
- **ZERO internal assets (Rules 1.3, 2.3, 5.1, 5.5)**: No internal models (`MVB4-Pro`, `OmniDiT`), no internal dataset codenames (`ct_v6p6`), no internal systems/paths (`KCCL`, `KML`, `KForge`, `SonicMoE`, `QuACK`, `/ytech_*`), and no crawling platform names (`YouTube`, `bilibili`). Cite only published open-source datasets (`UltraVideo`, `Koala-36M`) and open models (`MiniMax-H3`, `MAGI-2 Preview`).
- **Standard Branding (Rule 6.1)**: `KlingAI Research` (paper/tech report) / `KlingAI` (no space).
