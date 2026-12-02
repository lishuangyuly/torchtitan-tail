#!/usr/bin/env bash
# Portable launcher for RUNBOOK_1201 experiments on real ct_v6p6 workloads.
# Runs on any external PyTorch/NCCL cluster (64x H100/PPU-ZW810 96GB or B300 288GB).
#
# Usage:
#   NNODES=8 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 \
#     SCALE=96g EXP=S1-4 OUT_DIR=./runbook_outputs \
#     bash torchtitan/experiments/hot_switch_relay/scripts/run_runbook_1201.sh
#
# Key env knobs:
#   EXP         : Experiment ID (S1-1-gate | S1-1 | S1-4 | S2-E2-p1 | S2-E2-p2 |
#                 S2-E2-full | S2-5-gate | S2-9-win | S2-10-swap | S2-11-comm |
#                 S2-12-w16 | S2-12-w32 | S2-12-w64 | S2-13-hsdp64 |
#                 S2-E7-base | S2-E7-relay)
#   SCALE       : "96g" (0.28x real ct_v6p6, OOM-safe for 80/96GB H100/PPU-ZW810)
#                 or "raw" (1.00x unmodified ct_v6p6 for 288GB B300 / H200)
#   NPROC       : GPUs per node (default: 8)
#   NNODES      : Node count (default: 8; override to 2 for S2-12-w16, 4 for S2-12-w32)
#   NODE_RANK   : This node's rank (default: 0)
#   MASTER_ADDR : Rendezvous IP/hostname (default: 127.0.0.1)
#   MASTER_PORT : Rendezvous port (default: 29500)
#   AC_MODE     : Activation checkpointing mode (default: selective; saves Attention outputs)
#   AC_STRIDE   : Selective AC stride (default: 1 for compare-modes, 2 for E7 AdamW; set 2 if VRAM is shared)
#   COMPILE     : Enable torch.compile(dynamic=True) on SwiGLU & AdaLN (default: 1)
#   REDUCE_DTYPE: FSDP gradient reduction dtype (default: bfloat16)
#   EXTRA_ARGS  : Optional extra flags appended to train_h3.py

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${PKG_DIR}/../../.." && pwd)"
WL_DIR="${PKG_DIR}/configs/workloads/real_ct_v6p6"
CFG="${PKG_DIR}/configs/minimax_h3_64gpu_h100_96g.toml"

EXP="${EXP:-S1-4}"
SCALE="${SCALE:-96g}"
NPROC="${NPROC:-8}"
NNODES="${NNODES:-8}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
AC_MODE="${AC_MODE:-selective}"
AC_STRIDE="${AC_STRIDE:-}"
COMPILE="${COMPILE:-1}"
REDUCE_DTYPE="${REDUCE_DTYPE:-bfloat16}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/runbook_1201_outputs}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ "${SCALE}" != "96g" && "${SCALE}" != "raw" ]]; then
  echo "ERROR: SCALE must be '96g' or 'raw' (got '${SCALE}')" >&2
  exit 1
fi

if [[ -z "${AC_STRIDE}" ]]; then
  if [[ "${EXP}" == S2-E7-* ]]; then
    AC_STRIDE="2"
  else
    AC_STRIDE="1"
  fi
fi

mkdir -p "${OUT_DIR}"

export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# NOTE: Do NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True by default;
# some GPU drivers (e.g. PPU-ZW810) fail on the first VMM allocation with it enabled.

SEL_CFG="win=2+4+5,ragged=1,t=0.007,s_per_gb=0.08,inter_mult=2.5,extra_call_s=0.008"

COMPILE_FLAG="--no-compile"
if [[ "${COMPILE}" == "1" || "${COMPILE}" == "true" ]]; then
  COMPILE_FLAG="--compile"
fi

COMMON=(
  --config "${CFG}"
  --device cuda
  --backend nccl
  --dtype bfloat16
  --reduce-dtype "${REDUCE_DTYPE}"
  --ac-mode "${AC_MODE}"
  --ac-selective-stride "${AC_STRIDE}"
  "${COMPILE_FLAG}"
  --sp-sizes 1,2,4,8
  --static-cp-sp 8
  --outlier-threshold 1.2
  --solver-variant shipping
  --topo
  --pack-coresident
  --bwd v6
  --xfer native
  --dump-json "${OUT_DIR}/${EXP}_${SCALE}.json"
)

EXP_ARGS=()
case "${EXP}" in
  S1-1-gate)
    EXP_ARGS=(
      --num-layers 4
      --unit-layers 2
      --lengths-file "${WL_DIR}/ct_v6p6_val05_s24_31_g40_${SCALE}.json"
      --warmup 1
      --steps 4
      --compare-modes static,relaym
      --no-sel
      --gate
    )
    ;;
  S1-1)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_val05_s24_31_g40_${SCALE}.json"
      --warmup 1
      --steps 8
      --compare-modes static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S1-4)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_val07_s120_127_g40_${SCALE}.json"
      --warmup 2
      --steps 8
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
      --gate
    )
    ;;
  S2-E2-p1)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_135_g40_${SCALE}.json"
      --warmup 2
      --steps 16
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-E2-p2)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_main_s136_151_g40_${SCALE}.json"
      --warmup 2
      --steps 16
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-E2-full)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_151_g40_${SCALE}.json"
      --warmup 2
      --steps 32
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-5-gate)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_135_g40_${SCALE}.json"
      --warmup 2
      --steps 16
      --compare-modes static,relaym@all,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-9-win)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 2
      --lengths-file "${WL_DIR}/ct_v6p6_e5_win_g40_${SCALE}.json"
      --warmup 1
      --steps 6
      --compare-modes static,relaym@w2,relaym@w4,relaym@w8,notransfer@w4
      --no-sel
    )
    ;;
  S2-10-swap)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 2
      --lengths-file "${WL_DIR}/ct_v6p6_e5_swap_g40_${SCALE}.json"
      --warmup 1
      --steps 6
      --compare-modes static,relaym@w2ns,relaym@w2
      --no-sel
    )
    ;;
  S2-11-comm)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 2
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_135_g40_${SCALE}.json"
      --warmup 2
      --steps 16
      --compare-modes static,relay@w4@localfirst,relay@w4@sendfirst,relaym@w4@sendfirst,notransfer@w4
      --no-sel
    )
    ;;
  S2-12-w16)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w16_s120_131_g10_${SCALE}.json"
      --warmup 2
      --steps 12
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-12-w32)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w32_s120_131_g20_${SCALE}.json"
      --warmup 2
      --steps 12
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-12-w64)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w64_s120_131_g40_${SCALE}.json"
      --warmup 2
      --steps 12
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-13-hsdp64)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --hsdp-shard 32
      --relay-shard-size 32
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w64_s120_131_g40_${SCALE}.json"
      --warmup 2
      --steps 12
      --compare-modes static_cp,static,relaym@sel
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  S2-E7-base)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_e7_long500_g32_${SCALE}.json"
      --warmup 20
      --steps 480
      --mode static
      --no-sel
    )
    ;;
  S2-E7-relay)
    EXP_ARGS=(
      --num-layers 50
      --unit-layers 5
      --lengths-file "${WL_DIR}/ct_v6p6_e7_long500_g32_${SCALE}.json"
      --warmup 20
      --steps 480
      --mode relaym
      --relay-start-step 2
      --sel
      --sel-cfg "${SEL_CFG}"
    )
    ;;
  *)
    echo "ERROR: Unknown EXP='${EXP}'. See RUNBOOK_1201_EXPERIMENTS.md for valid IDs." >&2
    exit 1
    ;;
esac

echo "[run_runbook_1201] EXP=${EXP} SCALE=${SCALE} NNODES=${NNODES} NPROC=${NPROC} NODE_RANK=${NODE_RANK}"
set -x
# shellcheck disable=SC2086
torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NPROC}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  -m torchtitan.experiments.hot_switch_relay.train_h3 \
  "${COMMON[@]}" \
  "${EXP_ARGS[@]}" \
  ${EXTRA_ARGS}
