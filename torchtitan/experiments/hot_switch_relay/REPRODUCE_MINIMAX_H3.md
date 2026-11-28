# MiniMax H3 + Hot-Switch v1 + Layer Relay 跨平台迁移与复现指南

本文档面向将本仓库迁移到**任意外部计算平台**（单机 8 卡、多机 Slurm / MPI / Kubernetes、或无 GPU CPU 机器）进行 **MiniMax H3（33B）** 训练测试、数值校验与性能复现。

本实验模块位于 `torchtitan/experiments/hot_switch_relay/`，遵循官方 TorchTitan 单向依赖约定，**不修改官方核心代码，不依赖任何内部算子（KCCL / SonicMoE / QuACK）、内部数据集或私有 checkpoint**，仅依赖标准 Python + PyTorch。

---

## 一、跨平台环境要求与迁移步骤

### 1.1 运行环境要求

| 依赖 | 最低要求 | 说明 |
|---|---|---|
| Python | ≥ 3.11 | 使用标准库 `tomllib` 解析 TOML，无需第三方配置库 |
| PyTorch | ≥ 2.5（建议 ≥ 2.6 / 2.11） | 需包含 `torch.distributed.fsdp.fully_shard` (FSDP2) 与 `scaled_dot_product_attention` |
| CUDA / NCCL | GPU 训练时需要 | CPU 冒烟仅需 `gloo` 后端 |
| `pytest` | 仅跑单元测试时需要 | 训练与基准脚本不需要 |

### 1.2 将仓库打包迁移到其他平台

**方式 A：迁移整个官方 TorchTitan 仓库（推荐）**

```bash
# 在当前机器打包（排除缓存）
cd /path/to/torchtitan-official
git archive --format=tar.gz -o torchtitan-hot-switch-relay.tar.gz HEAD
# 若存在未提交的新增目录，可直接打包整个分支：
tar --exclude='.git' --exclude='__pycache__' --exclude='.pytest_cache' \
    -czf torchtitan-hot-switch-relay.tar.gz .

# 在目标平台解压并运行
mkdir -p torchtitan-official && tar -xzf torchtitan-hot-switch-relay.tar.gz -C torchtitan-official
cd torchtitan-official
export PYTHONPATH=$PWD:$PYTHONPATH
```

**方式 B：仅拷贝实验子包到已有官方 TorchTitan**

只需将 `torchtitan/experiments/hot_switch_relay/` 整个目录复制到目标机器的官方 `torchtitan/experiments/` 下即可直接使用。

---

## 二、MiniMax H3 架构与预置配置说明

`h3_model.py` 按开源 **MiniMax-AI/MiniMax-H3（H3-Omni-Transformer，33B Trunk）** 的精确结构实现（无内部依赖）：

| 结构参数 | 完整 33B (`minimax_h3_33b.toml`) | 单机 8 卡 (`minimax_h3_8gpu.toml`) | CPU 冒烟 (`minimax_h3_cpu_smoke.toml`) |
|---|---|---|---|
| `num_layers` | 50 | 16（可 `--num-layers 50` 覆盖） | 10 |
| `hidden_size` | 5376 | 5376 | 96 |
| `num_attention_heads × head_dim` | 56 × 128 (`attn_inner=7168 ≠ 5376`) | 56 × 128 (`attn_inner=7168`) | 8 × 16 (`attn_inner=128 ≠ 96`) |
| `ffn_hidden_size` (SwiGLU, 无 bias) | 14336 | 14336 | 256 |
| `time_embed_dim` / `modality_num` | 2688 / 3 (`vid/txt/aud`) | 2688 / 3 | 48 / 3 |
| AdaLN 投影 | `Linear(2688 -> 3×6×5376)`，gate=1 初始化 | 同左 | `Linear(48 -> 3×6×96)`，gate=1 初始化 |
| Q/K 归一化 | Per-head RMSNorm (`1e-5`) | Per-head RMSNorm | Per-head RMSNorm |
| 残差协议 | Single-stream (`attnres_block_size=0`) | Single-stream | Single-stream |
| Trunk 参数量 | **~32.76B**（每层 ~655M） | **~10.48B** | ~2.3M |
| 合法动态 SP 尺寸 | `[1, 2, 4, 8]`（整除 56 heads） | `[1, 2, 4, 8]` | `[1, 2, 4]` |
| 默认 FSDP2 Unit 深度 | `n_layers = 2`（25 units，也支持 `N=4`） | `n_layers = 2` | `n_layers = 2`（亦支持 `N=4`） |

**代价模型自动推导（`cost_model_type = "h3_flops"`）**：
基于 H3 单层前向 FLOPs 公式自动计算归一化系数 \((q, l)\)：
\[
\text{FLOPs}_{\text{layer}} = 2(4 H A + 3 H F) \sum_i L_i + 4 A \sum_i L_i^2
\]
其中 \(H=5376, A=7168, F=14336\)，给出 \(q = 4A / [2(4HA+3HF)] \approx 3.72 \times 10^{-5},\ l = 1.0\)，直接驱动 Hot-Switch 求解器与 Layer Relay 规划器。

**显存估算参考（BF16 + FSDP2 + AC + AdamW）**：
- 完整 50 层 33B：
  - **8× B200/B300（180–288 GB/GPU）**：单机 8 卡即可直接跑完 50 层训练与对比实验。
  - **8× H100/A100（80 GB/GPU）**：建议使用 `minimax_h3_8gpu.toml`（16 层 ~10.5B）做单机实验；或用 **2 机 16 卡 / 4 机 32 卡** 跑完整 50 层 33B。

---

## 三、分阶段运行与复现流程

以下命令均在 `torchtitan-official/` 根目录执行，首先设置：

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
```

### Stage 0：目标平台无 GPU 快速验证（< 2 分钟）

在申请 GPU 之前，先在登录节点 / CPU 上确认环境、分布式 P2P、FSDP2、AC、Hot-Switch、Layer Relay `v6` 和 5-pass 数值门控全部正常：

```bash
# 1. 运行全部单元与 4/8 进程 CPU/Gloo 分布式测试（含 MiniMax H3 专项测试）
CUDA_VISIBLE_DEVICES="" python3 -m pytest \
  torchtitan/experiments/hot_switch_relay/tests/ -v

# 2. 运行 MiniMax H3 CPU 冒烟：5 种模式对比 + 5-pass 数值门控
CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc_per_node=4 \
  -m torchtitan.experiments.hot_switch_relay.train_h3 \
  --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_cpu_smoke.toml \
  --compare-modes static,split,relaym,relay,notransfer --gate

# 3. 运行 MiniMax H3 真实 AdamW 训练循环冒烟
CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc_per_node=4 \
  -m torchtitan.experiments.hot_switch_relay.train_h3 \
  --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_cpu_smoke.toml \
  --mode relaym --steps 4 --no-gate
```

**预期结果**：
- `pytest` 全量通过（无 skip / 无报错）；
- `relaym`、`split`、`relay` 与 `static` 的 `loss` 在浮点精度内完全一致，且 `relaym` 通信量约为 `relay` 的 50%；
- `[relay-gate] VERDICT=PASS`；
- 训练模式中 `loss` 随步数单调下降，梯度范数正常。

---

### Stage 1：单机 8 卡 GPU 数值门控与方法对比复现

#### 1.1 8 卡 MiniMax H3（16L，适配 8×80GB GPU）多模式对比 + 5-Pass 门控

```bash
torchrun --standalone --nproc_per_node=8 \
  -m torchtitan.experiments.hot_switch_relay.train_h3 \
  --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_8gpu.toml \
  --compare-modes static,split,relaym,notransfer \
  --bwd v6 --gate --dump-json results/h3_8gpu_compare.json
```

#### 1.2 8 卡完整 33B MiniMax H3（50L，适配 8×180GB+ B200/B300）训练与对比

```bash
# 多模式性能对比（static vs relaym vs notransfer 上界）
torchrun --standalone --nproc_per_node=8 \
  -m torchtitan.experiments.hot_switch_relay.train_h3 \
  --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_33b.toml \
  --compare-modes static,relaym,notransfer \
  --gate --dump-json results/h3_33b_8gpu_compare.json

# 真实 AdamW 训练（带 warmup + cosine LR + grad clip + TFLOP/s 统计）
torchrun --standalone --nproc_per_node=8 \
  -m torchtitan.experiments.hot_switch_relay.train_h3 \
  --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_33b.toml \
  --mode relaym --warmup 2 --steps 20 --dump-json results/h3_33b_train.json
```

---

### Stage 2：多机多卡部署（Slurm / torchrun / MPI）

#### 2.1 标准 `torchrun` 多机启动（例：4 节点 × 8 卡 = 32 卡）

在每个节点上执行（`MASTER_ADDR` 为 node 0 IP，`NODE_RANK` 为 `0..3`）：

```bash
export PYTHONPATH=$PWD:$PYTHONPATH
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

torchrun \
  --nnodes=4 \
  --nproc_per_node=8 \
  --node_rank=${NODE_RANK} \
  --master_addr=${MASTER_ADDR} \
  --master_port=29500 \
  -m torchtitan.experiments.hot_switch_relay.train_h3 \
  --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_33b.toml \
  --compare-modes static,relaym,notransfer --gate
```

#### 2.2 Slurm 集群作业模板（`srun`）

```bash
#!/bin/bash
#SBATCH --job-name=minimax-h3-relay
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --time=02:00:00

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29500

srun bash -c "
  export PYTHONPATH=$PWD:\$PYTHONPATH
  export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
  torchrun \
    --nnodes=\$SLURM_NNODES \
    --nproc_per_node=8 \
    --node_rank=\$SLURM_NODEID \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    -m torchtitan.experiments.hot_switch_relay.train_h3 \
    --config torchtitan/experiments/hot_switch_relay/configs/minimax_h3_33b.toml \
    --compare-modes static,relaym,notransfer --gate \
    --dump-json results/h3_33b_32gpu.json
"
```

---

## 四、关键消融与复现实验矩阵

通过命令行参数即可无改代码覆盖 TOML 配置，复现所有核心优化：

| 消融维度 | 推荐对比命令参数 | 预期观察 |
|---|---|---|
| **接力模式** | `--compare-modes static,split,relay,relaym,notransfer` | `relaym` 与 `static`/`split` 梯度等价；`relaym` 通信量为 `relay` 的 ~50%；`notransfer` 给出理想算力加速上界 |
| **反向引擎 (`v5` vs `v6`)** | `--bwd v5` vs `--bwd v6` | `v6`（默认）通过 `_EarlyPost` + `_WaitGrad` + unit-out hook 进一步重叠反向通信并避免跨 FSDP 会合死锁 |
| **FSDP Unit 深度 (`N`)** | `--unit-layers 2` vs `--unit-layers 4` | `N=4` 规划窗口更大、预测不均衡 `pred_delta` 更低（注意 50 层下 `50 = 12×4 + 2` 尾块已原生支持） |
| **前向线格式** | `--xfer native` vs `--xfer bf16` vs `--xfer fp8` | 观察低精度前向传输带宽节省与门控精度权衡（反向梯度始终保持 native 精度） |
| **拓扑同节点优先** | `--topo` vs `--no-topo` | 多机场景下 `--topo` 优先把尾层迁移到同节点轻组，降低跨机 RDMA 流量 |
| **每步通信感知选择器** | `--sel --sel-cfg "win=2+4"` | 均衡步自动回退 `static` 避免无效通信，重度长尾步自动切最优窗口 |
| **重放真实长度分布** | `--lengths-file /path/to/lens.json` | 支持 JSON（二维列表 `[[L1, L2, ...], ...]`）或每行空格分隔整数文本，精准复现生产长度分布 |

---

## 五、数值验收标准与常见问题排查

### 5.1 5-Pass 数值门控判定标准（`--gate`）

`run_relay_gate` 对同一权重、同一 micro-batch 依次运行 `relay_a -> static_a -> static_b -> split -> relay_b`，通过随机投影草图（几乎零额外显存）对比全部参数组梯度：
- **`loss_rel`**：各模式与 `static_a` 的相对 loss 差 `< 1e-5`（BF16 下通常 `< 1e-4`，FP32 下 `~0`）；
- **`transfer`**（`split` vs `relay` 的纯 P2P 误差）：不超过 `max(3 × max(segment, floor), 1e-3)`；
- **`total`**（`static_a` vs `relay_b` 总误差）：`< 5e-2`（FP32 下通常 `~1e-7`，BF16 下通常 `~1e-3`）。
- 只有以上全部满足才会打印 `[relay-gate] VERDICT=PASS`。

### 5.2 常见问题排查

1. **导入到旧的/其他路径的 `torchtitan`**：
   - 务必确保 `export PYTHONPATH=/path/to/torchtitan-official:$PYTHONPATH` 位于最前，或在目标环境执行 `pip install -e . --no-deps`。
2. **SP 候选尺寸与总卡数/头数不整除**：
   - MiniMax H3 有 `56` 个注意力头，支持 `sp ∈ {1, 2, 4, 8}`；`train_h3.py` 会自动过滤掉大于 `world_size` 或不能整除 `world_size` / `num_attention_heads` 的 `sp_size`。
3. **显存不足（OOM）**：
   - 确认开启 `--fsdp --ac`；
   - 缩小 `--max-len` 或 `--num-samples`，或先降低 `--num-layers`（如 `16` 或 `24`）；
   - 将 `--prefetch-depth 0` 可进一步降低峰值 FSDP buffer 显存。
4. **排查 P2P 阻塞或性能瓶颈**：
   - 可通过环境变量开启内置诊断：
     - `HOT_SWITCH_RELAY_TRACE_DIR=/tmp/relay_trace`（记录每 rank 事件时间戳）；
     - `HOT_SWITCH_RELAY_P2P_LOG=/tmp/relay_p2p`（逐条打印每 rank P2P 发送/接收 FIFO 序列）；
     - `HOT_SWITCH_RELAY_HANG_SEC=60`（超时自动打印全线程栈并转储 NCCL flight recorder）。
