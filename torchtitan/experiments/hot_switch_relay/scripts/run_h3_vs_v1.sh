#!/usr/bin/env bash
# Portable MiniMax H3 benchmark: Layer Relay (relaym + v6) vs v1 Hot-Switch (static)
#
# Runs ONLY the core comparison (NO ablations) across the three constructed
# MiniMax H3 variable-length multimodal workloads:
#   1. video_tiers    (natural multi-duration 4.4k-16.9k video+audio+text mix)
#   2. discrete_pack  (high-res 2-vs-1 discrete bin-packing regime, 6.4k-18.8k)
#   3. long_tail_sp   (ultra-long heavy-tail bursts exercising mixed SP=1/2/4/8)
#
# Works on any Linux GPU cluster (single-node 8xGPU or multi-node 16/32/64xGPU).
#
# Single-node 8-GPU usage:
#   bash torchtitan/experiments/hot_switch_relay/scripts/run_h3_vs_v1.sh
#
# Multi-node usage (e.g. 2 nodes x 8 GPUs = 16 GPUs):
#   NNODES=2 NODE_RANK=$RANK MASTER_ADDR=$HEAD_IP MASTER_PORT=29500 \
#     bash torchtitan/experiments/hot_switch_relay/scripts/run_h3_vs_v1.sh
#
# Useful overrides:
#   CONFIG=...            TOML path (default: auto-pick 33B 50L on >=130GB/GPU or >=16 GPUs, else 16L)
#   WORKLOADS=...         Space-separated presets (default: "video_tiers discrete_pack long_tail_sp")
#   UNIT_LAYERS=4         FSDP2 / relay unit depth (default: 4)
#   OUTLIER_THRESHOLD=1.0 Hot-Switch outlier threshold (default: 1.0)
#   WARMUP=2              Warmup steps per arm (default: 2)
#   STEPS=14              Measured steps per arm (default: 14)
#   RUN_GATE=1            Run 5-pass numerical gate on each workload (default: 1)
#   OUT_DIR=results/h3_vs_v1

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

NPROC="${NPROC:-$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
WORLD_SIZE=$((NPROC * NNODES))

# Auto-pick optimal MiniMax H3 config based on cluster size & GPU VRAM
if [[ -z "${CONFIG:-}" ]]; then
  GPU_MEM_GB="$(python3 -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)) if torch.cuda.is_available() else 0)')"
  if (( WORLD_SIZE >= 32 && GPU_MEM_GB >= 80 && GPU_MEM_GB < 130 )); then
    CONFIG="torchtitan/experiments/hot_switch_relay/configs/minimax_h3_64gpu_h100_96g.toml"
  elif (( GPU_MEM_GB >= 130 || WORLD_SIZE >= 16 )); then
    CONFIG="torchtitan/experiments/hot_switch_relay/configs/minimax_h3_33b.toml"
  else
    CONFIG="torchtitan/experiments/hot_switch_relay/configs/minimax_h3_8gpu.toml"
  fi
fi

WORKLOADS="${WORKLOADS:-video_tiers discrete_pack long_tail_sp}"
if [[ -z "${UNIT_LAYERS:-}" ]]; then
  if [[ "${CONFIG}" == *"8gpu.toml" ]]; then
    UNIT_LAYERS=4
  else
    UNIT_LAYERS=5
  fi
fi
OUTLIER_THRESHOLD="${OUTLIER_THRESHOLD:-1.0}"
WARMUP="${WARMUP:-2}"
STEPS="${STEPS:-14}"
RUN_GATE="${RUN_GATE:-1}"
OUT_DIR="${OUT_DIR:-results/h3_vs_v1_${WORLD_SIZE}gpu}"

mkdir -p "${OUT_DIR}"

if [[ "${NNODES}" -eq 1 ]]; then
  LAUNCH=(torchrun --standalone --nproc_per_node="${NPROC}")
else
  LAUNCH=(
    torchrun
    --nnodes="${NNODES}"
    --nproc_per_node="${NPROC}"
    --node_rank="${NODE_RANK}"
    --master_addr="${MASTER_ADDR}"
    --master_port="${MASTER_PORT}"
  )
fi

GATE_FLAG="--no-gate"
if [[ "${RUN_GATE}" == "1" ]]; then
  GATE_FLAG="--gate"
fi

echo "================================================================================"
echo "[run_h3_vs_v1] MiniMax H3: Layer Relay (relaym, v6) vs v1 Hot-Switch (static)"
echo "  world_size        = ${WORLD_SIZE} (${NNODES} node(s) x ${NPROC} GPU)"
echo "  config            = ${CONFIG}"
echo "  workloads         = ${WORKLOADS}"
echo "  unit_layers       = ${UNIT_LAYERS}"
echo "  outlier_threshold = ${OUTLIER_THRESHOLD}"
echo "  warmup / steps    = ${WARMUP} / ${STEPS}"
echo "  gate              = ${RUN_GATE}"
echo "  out_dir           = ${OUT_DIR}"
echo "================================================================================"

JSON_FILES=()
for WL in ${WORKLOADS}; do
  PREBUILT="torchtitan/experiments/hot_switch_relay/configs/workloads/h3_workload_${WORLD_SIZE}gpu_${WL}.json"
  OUT_JSON="${OUT_DIR}/${WL}.json"
  JSON_FILES+=("${OUT_JSON}")

  WL_ARGS=()
  if [[ -f "${PREBUILT}" ]]; then
    WL_ARGS=(--lengths-file "${PREBUILT}")
  else
    WL_ARGS=(--workload-preset "${WL}")
  fi

  echo ""
  echo ">>> Running workload: ${WL} (${WL_ARGS[*]})"
  "${LAUNCH[@]}" \
    -m torchtitan.experiments.hot_switch_relay.train_h3 \
    --config "${CONFIG}" \
    "${WL_ARGS[@]}" \
    --outlier-threshold "${OUTLIER_THRESHOLD}" \
    --unit-layers "${UNIT_LAYERS}" \
    --bwd v6 \
    --compare-modes static,relaym,notransfer \
    --warmup "${WARMUP}" \
    --steps "${STEPS}" \
    "${GATE_FLAG}" \
    --dump-json "${OUT_JSON}"
done

if [[ "${NODE_RANK}" -eq 0 ]]; then
  echo ""
  echo "================================================================================"
  python3 -m torchtitan.experiments.hot_switch_relay.summarize_h3_results \
    "${JSON_FILES[@]}" \
    --out-md "${OUT_DIR}/h3_vs_v1_report.md"
fi
