# TailRelay: System Design, Optimizations & Cluster Engineering Lessons

> Final technical synthesis of the **TailRelay** pure inter-layer tail relay system (excluding sample-cut `b1032/cut`), distilled for cross-platform migration onto `torchtitan-official` and larger GPU clusters (`128G / 256G+`).

---

## 1. Problem & Core Insight

Variable-length multimodal video DiT training suffers from a **two-level straggler problem**:
1. **Static CP (`CP=const`, round-robin DP)**: Long and short videos are randomly mixed across fixed-CP groups, creating severe load imbalance (`δ ≈ 50–70%` on 64–128 GPUs).
2. **Dynamic CP / Hot-Switch (`v1` solver, power-of-2 SP degrees `1,2,4,8,16,32`)**: Assigning per-sample SP sizes mitigates extreme outliers, **but** under low-to-moderate batch density (`0.5–1.0 samples/GPU`, typical of long high-res video training where larger `gbs` OOMs), whole-sample packing with power-of-2 SP degrees still leaves **`δ ≈ 25–35%` irreducible residual imbalance** across SP/DP groups because an indivisible long sample cannot be fractionally split across groups.

**TailRelay** eliminates this irreducible whole-sample barrier **without changing model math or gradient semantics**:
- Instead of holding a sample on its home SP group for all `L` Transformer layers, TailRelay **transfers the activation tensor of a tail sample between two same-SP-size groups at an inter-layer boundary** (`layer k → layer k+1`) so the heavy group runs the first `k` layers and an underloaded peer group finishes the remaining `L - k` layers.
- Because `k` is chosen at the **FSDP2 unit granularity `N`** (grouping `N` consecutive layers per FSDP2 `all_gather` / `reduce_scatter` unit), **every rank still participates in the exact same FSDP2 parameter collectives at the exact same unit boundaries** — no dynamic weight movement, no extra FSDP communication, and exact numerical equivalence (`max loss rel diff ~10⁻⁵`).

---

## 2. Core System Components (All Validated in E5 Progressive Ablation)

| Component | Module (`hot_switch_relay`) | Mechanism & Measured Contribution |
|---|---|---|
| **1. `hot_switch_solve` (`pre`)** | `hot_switch_solver.py` | v1 Dynamic SP assignment (power-of-2 SP groups, short-sample reserve + LPT). Baseline `R0 → R1`: `1.000× → 1.180×`. |
| **2. Inter-Layer Tail Relay (`relaym`)** | `planner.py`, `engine.py` | Greedy load-balance planner (`relay_search`) splits layers of tail samples across same-SP-size donor/receiver groups with odd-unit mirroring (`relaym`) so both halves of a step stay balanced. Basic `N=2` (`R1 → R2`): `+7.28%`. |
| **3. Relay-Aware FA-Cache + SendFirst** | `comm.py`, `engine.py` | Dedicates independent CPU/GPU attention cache slots per relayed sample (keyed by sample/unit so receiver never collides with local samples), eliminating backward FlashAttention recomputation (`9.15s → 0.00s`, `-100%` recompute); `sendfirst` posts P2P transfers ahead of local compute to overlap transfer with heavy-group attention. |
| **4. Bidirectional Tail-Swap (`_best_swap`)** | `planner.py` | When direct one-way tail offloading hits donor/receiver symmetry or capacity walls, swaps unequal tail segments between pairs of groups (`+2.69%` in Wave 1 progressive ablation; `+5.47%` on dedicated swap-heavy batches). |
| **5. Window Depth `N` & Comm-Aware Selector (`relaym@sel`)** | `planner.py` (`choose_plan`) | Per-step online planner (`~1–3 ms` CPU overhead, `< 0.01%` of step time) scores candidate windows (`N=2, 3, 4`) minus a byte-proportional communication overhead term and gates OFF (`static`) on balanced batches (`< t`, typically `t = 0.04–0.05`) for zero regression (`0.996×–1.000×` worst balanced step). |
| **6. Deadlock-Free `v6` Backward Engine** | `comm.py` | `_EarlyPost` + `_WaitGrad` + `_v6_unit_out_hook` with `bwd_prepost=False` overlaps activation-gradient return P2P with preceding unit backward while guaranteeing zero NCCL deadlock under arbitrary multi-hop schedules. |
| **7. Zero-Retry Memory Surgery (Plan A for 114B MoE / mHC)** | Production `torchtitan` (`parallelize.py`, `activation_checkpoint.py`) | For huge 114B MoE + 4-stream mHC architectures (MAGI-2 Preview): (a) `FSDP_RESHARD_LAST=1` frees last-unit full weights before loss/backward; (b) offload up to `n_blocks - 1` layers of mHC residual streams; (c) per-pass `begin_pass(pass_id)` + `_carve_spare` CPU offload for relayed samples' 4-stream activations (`-10.7 GiB` HBM, bitwise `0.000e+00` diff, `0` allocator retries). |

---

## 3. Calibrated Cost Models

TailRelay's planner uses a two-parameter quadratic+linear per-sample cost law `c(L) = q · L² + l · L` (attention quadratic + FFN/MoE linear):
- **MiniMax-H3 50L (33B Dense)**: `q = 2.8672e-05`, `l = 1.43`
- **MAGI-2 Preview 40L (114B Multi-Head MoE)**: `q = 1.0578e-05`, `l = 1.0` (MoE linear FFN weight is larger relative to attention, lowering `q/l` by ~2×).

---

## 4. Hard-Won Engineering Lessons & Rejected Paths (Do NOT Repeat!)

1. **Cross-Rack IB Traffic Trap (`win=3` vs `win=2+3` on 64G MAGI-2 — Critical 2026-12-16 Finding!)**:
   - On `Koala-36M` Step 102 (`key=(102, 3)`), `win=2+3` selected `w2` (`+15.5%` theoretical, **`156.17 GB`** P2P traffic) over `w3` (`+12.7%` theoretical, **`41.00 GB`** P2P traffic — **3.8× fewer bytes!**).
   - On same-pod fast IB (`q24`), `156 GB` was hidden (`+7.95%`), but on 3 separate fragmented cross-rack allocations (`infra`), `156 GB` saturated cross-switch IB and caused `-12.5%` to `-24.7%` regression.
   - **Rule**: Lock **`win=3` when `FSDP_N=3`** (just as H3 locks `win=4` for `FSDP_N=4`) and/or increase the byte-overhead penalty in `plan_score` when scaling across multiple leaf switches (`128G–512G`).
2. **Memory-Unlocked Window Scaling on 114B MoE**:
   - On 288 GiB GPUs, MAGI-2 40L (114B) cannot safely run `FSDP_N=4` at 64G (`~259 GiB` live FSDP2 buffer floor → `retries=7–24`). Safe zero-retry window scales naturally with FSDP sharding: **32G → `N=2`**, **64G → `N=3`**, **128G+ → `N=4`**.
   - On 96 GiB GPUs (`SCALE=96g`), use `selective AC` + `prefetch=0` (and for 114B MoE, 128G–256G+ FSDP sharding or HSDP/EP + Plan A offload).
3. **Host Pinned RAM vs. `pinned-grow` Trade-Off**:
   - Pre-allocating too many pinned buffers (`34L × 200k tokens × 8 ranks/node ≈ 1.72 TB` on a `1.91 TB` host) caused `NCCL include/alloc.h:73 out of memory` on 128G (fixed by `maxtok=160k` on 128G `scp`, saving `-540 GB` host RAM).
   - Conversely, undersizing `FA_CACHE_MAX_TOKENS` below peak receiver tokens (`200k < 207.9k`) triggers runtime `cudaHostAlloc [pinned-grow]` stalls (`+12s`). With gate `t = 0.04–0.05`, marginal relays stay OFF and `offload=34 + maxtok=200k` achieves **`0 pinned-grow`** and **`0` retries**.
4. **Abandoned Directions**:
   - `MVB4_RELAY_XFER=fp8`: Failed the 5-pass numerical gate on 4-stream mHC (quantization error amplified across residual streams). Keep BF16 wire transfers.
   - `MVB4_RELAY_TOPO=1` (same-node affinity preference): Shifted only 1 transfer out of 12 steps on 64G (`< 0.2%` gain), though worth revisiting at `256G–512G` multi-pod scale.
   - `MVB4-Pro 24L` (internal 110B MoE): Excluded from all public paper tables/figures per release compliance rules (1.3 & 2.3).
