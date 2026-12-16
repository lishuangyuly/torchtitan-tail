# Hot-Switch v1 Scheduler & Cross-Group Layer Relay (Official TorchTitan)

This experimental package migrates the **v1 (initial) Hot-Switch dynamic SP scheduler** and the full **Cross-Group Layer Relay** implementation & optimizations onto the latest official upstream `torchtitan`, with **zero dependency on internal TorchTitan forks** (no KCCL, no SonicMoE, no stage-2 e2e solver, no b1032 sample-cut, no internal model hacks).

## Architecture Overview

| Module | Responsibility |
|---|---|
| `config.py` | `HotSwitchConfig`, `RelayConfig` (plus `from_env()`), `validate_hot_switch_config` |
| `hot_switch_solver.py` | v1 Hot-Switch solver (`hot_switch_solve`): outlier identification, C5-aligned DP borrowing, two-pass short-sample reserve & greedy pre-packing (`solver_variant`: `shipping`/`nores`/`pre`), LPT heap assignment, empty-rank rebalance safety net, optional skew sweeps |
| `sp_groups.py` | `HotSwitchSPManager`: pre-built C5-aligned `ProcessGroup`s for all power-of-2 SP sizes, `_self_check` consistency verification, O(1) `active_sp_context(sp_size)` |
| `ulysses_sp.py` | Pure-PyTorch Ulysses All-to-All (`dist.all_to_all_single`), sample-balanced packed sequence sharding (`shard_packed_samples`), `HotSwitchUlyssesVarlenAttention`, and lazy official `VarlenInnerAttention` adapter |
| `sampler.py` | `HotSwitchMicrobatchScheduler` producing `BatchRoute` (local packed shard + `relay` metadata) and synthetic variable-length micro-batch generator |
| `planner.py` | Pure-Python Layer Relay planner: `lb_identical`, `plan_relay_class`, `_place_tail` (with `topo` same-node preference), `_best_swap`, `relay_search`, `owner_table` (`static`/`split`/`relay`/`relaym`/`notransfer`), `build_rank_schedule` (`sendfirst`/`localfirst`), `plan_score` + `choose_plan` (comm-aware per-step window selector) |
| `comm.py` | 256-byte aligned flat packing, wire formats (`native`/`bf16`/`fp8`), dedicated P2P communicator with eager all-pair warm-up & optional NCCL CTA cap, deferred forward send release, backward engines **`v5`** (`bwd_lag`/`bwd_early`/`bwd_leaf`/`bwd_ahead`) & **`v6`** (`_EarlyPost` + `_WaitGrad` + `_v6_unit_out_hook` + deadlock-free `bwd_prepost=False`), trace/delay-injection/hang-watchdog diagnostics |
| `engine.py` | `RelayUnit` (wraps `N` blocks behind one FSDP2 unit), `run_unit`, `StepState`, incremental history transfer (`inc_hist`), `set_fsdp_prefetch_depth`, `install_fsdp_zero_missing_grads_guard` |
| `decoder_adapter.py` | Standalone Llama3-style `RelayTransformer` (with optional Block AttnRes multi-history for `inc_hist` testing), official TorchTitan `Decoder` (`Llama3Model`/`Qwen3Model`) adapter, `install_relay`, `apply_fsdp_to_relay_model`, `compute_hot_switch_lm_loss` |
| `gate.py` | 5-pass numerical verification gate (`relay_a`, `static_a`, `static_b`, `split`, `relay_b`) using random gradient sketches (`floor`/`segment`/`transfer`/`total`) |
| `h3_model.py` | Portable pure-PyTorch **MiniMax H3 (33B)** model (50L, H=5376, 56×128, FFN=14336, 3-modality AdaLN, Q/K RMSNorm) + Layer Relay & FSDP2 adapter |
| `train_h3.py` | TOML-driven MiniMax H3 training, multi-arm benchmark & 5-pass gate runner (`configs/minimax_h3_{33b,8gpu,cpu_smoke}.toml`) |
| `bench.py` | End-to-end CLI experiment & benchmark runner (CPU/Gloo and GPU/NCCL) |
| `REPRODUCE_MINIMAX_H3.md` | Cross-platform migration, training, and reproduction guide for MiniMax H3 |
| `paper_materials/` | Final-version experimental reports (internal & public-compliant), consolidated B300 results, system design notes, and the **Dual Open-Source Model × Dual 2025 Open-Source Dataset (`UltraVideo`, `Koala-36M`)** multi-node scaling plan (`64G → 128G → 256G → 512G`) |
| `configs/workloads/open_2025/` | Ready-to-run 2025 single open-source dataset workload JSONs (`UltraVideo` & `Koala-36M`, `16G–256G`, `raw` & `96g` profiles) |

## Quick Start

### 1. Run Unit & Distributed E2E Tests (CPU / Gloo)

```bash
cd torchtitan-official
pytest torchtitan/experiments/hot_switch_relay/tests/ -v
```

### 2. Run Multi-Mode Experiment + 5-Pass Numerical Gate (CPU / Gloo)

```bash
torchrun --standalone --nproc_per_node=4 \
  -m torchtitan.experiments.hot_switch_relay.bench \
  --device cpu --backend gloo \
  --sp-sizes 1,2,4 --num-layers 8 --unit-layers 2 \
  --modes static,split,relaym,relay,notransfer \
  --bwd v6 --fsdp --ac --gate
```

### 3. Run GPU / NCCL Experiment (e.g., 8× GPU with FSDP2 + AC + v6)

```bash
torchrun --standalone --nproc_per_node=8 \
  -m torchtitan.experiments.hot_switch_relay.bench \
  --device cuda --backend nccl --dtype bfloat16 \
  --fsdp --ac --prefetch-depth 1 \
  --sp-sizes 1,2,4,8 --num-layers 16 --unit-layers 4 \
  --dim 1024 --n-heads 16 --num-samples 24 --min-len 64 --max-len 2048 \
  --modes static,relaym,notransfer --bwd v6 --gate
```

### 4. Integrating with Official TorchTitan `Decoder` (`Llama3Model`, `Qwen3Model`, etc.)

```python
from torchtitan.experiments.hot_switch_relay import (
    HotSwitchConfig,
    HotSwitchMicrobatchScheduler,
    HotSwitchSPManager,
    RelayConfig,
    apply_fsdp_to_relay_model,
    install_relay,
)

sp_mgr = HotSwitchSPManager(all_possible_sp_sizes=[1, 2, 4, 8], dp_world_size=dp_world)
relay_cfg = RelayConfig(enabled=True, mode="relaym", n_layers=4, bwd="v6")
install_relay(model, n_layers=4, config=relay_cfg)
apply_fsdp_to_relay_model(model, dp_mesh=dp_mesh, prefetch_depth=1)
```
