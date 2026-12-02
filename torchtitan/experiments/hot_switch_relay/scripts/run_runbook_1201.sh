#!/usr/bin/env bash
# Portable launcher for RUNBOOK_1201 experiments on real ct_v6p6 workloads.
# Pre-tuned out of the box for both:
#   - SCALE=96g : 93-94 GiB GPUs (H100/PPU-ZW810 96GB) -> zero manual overrides needed
#                 (Static CP=SP4, gbs=64 [16/32/64 for E6], scale=0.155, ot=1.28,
#                  prefetch_depth=0, per-EXP VRAM-safe AC, eager SP warmup + arm empty_cache)
#   - SCALE=raw : 288 GiB GPUs (B300 / H200) -> original unmodified ct_v6p6 lengths
#                 (Static CP=SP8, gbs=40 [10/20/40 for E6], scale=1.00, ot=1.2,
#                  prefetch_depth=1, selective AC stride=1)
#
# Usage:
#   NNODES=8 NODE_RANK=0 MASTER_ADDR=10.0.0.1 MASTER_PORT=29500 \
#     SCALE=96g EXP=S2-E2-p1 OUT_DIR=./runbook_outputs \
#     bash torchtitan/experiments/hot_switch_relay/scripts/run_runbook_1201.sh
#
# Key env knobs:
#   EXP         : S1-1-gate | S1-1 | S1-4 | S2-E2-p1 | S2-E2-p2 | S2-E2-full |
#                 S2-5-gate | S2-9-win | S2-10-swap | S2-11-comm |
#                 S2-12-w16 | S2-12-w32 | S2-12-w64 | S2-13-hsdp64 |
#                 S2-E7-base | S2-E7-relay
#   SCALE       : "96g" (default, 93-94 GiB safe) or "raw" (B300 288GB unmodified)
#   NPROC       : GPUs per node (default: 8)
#   NNODES      : Node count (default: 8; override to 2 for S2-12-w16, 4 for S2-12-w32)
#   NODE_RANK   : This node's rank (default: 0)
#   MASTER_ADDR : Rendezvous IP/hostname (default: 127.0.0.1)
#   MASTER_PORT : Rendezvous port (default: 29500)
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
COMPILE="${COMPILE:-1}"
REDUCE_DTYPE="${REDUCE_DTYPE:-bfloat16}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/runbook_1201_outputs}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ "${SCALE}" == "96g" ]]; then
  STATIC_CP_SP="${STATIC_CP_SP:-4}"
  OUTLIER_THRESHOLD="${OUTLIER_THRESHOLD:-1.28}"
  PREFETCH_DEPTH="${PREFETCH_DEPTH:-0}"
  GBS64_TAG="g64"
  GBS16_TAG="g16"
  GBS32_TAG="g32"
  GBSE7_TAG="g64"
  # Strict 93-94 GiB VRAM ceiling per experiment (zero manual tuning on cluster):
  #   - 64G compare-modes (peak ~81-90 GiB): selective AC stride=2
  #   - 32G FSDP (extra +3.1 GiB shard -> peak ~84 GiB): selective AC stride=3
  #   - 16G FSDP (+9.2 GiB shard) & E7 AdamW (+8.2 GiB optim -> peak ~78-83 GiB): full AC
  if [[ -z "${AC_MODE:-}" ]]; then
    case "${EXP}" in
      S2-12-w16|S2-E7-*) AC_MODE="full" ;;
      *)                 AC_MODE="selective" ;;
    esac
  fi
  if [[ -z "${AC_STRIDE:-}" ]]; then
    case "${EXP}" in
      S2-12-w32) AC_STRIDE="3" ;;
      *)         AC_STRIDE="2" ;;
    esac
  fi
elif [[ "${SCALE}" == "raw" ]]; then
  # Local B300 288GB / H200 defaults (unchanged from original RUNBOOK_1201)
  STATIC_CP_SP="${STATIC_CP_SP:-8}"
  OUTLIER_THRESHOLD="${OUTLIER_THRESHOLD:-1.2}"
  PREFETCH_DEPTH="${PREFETCH_DEPTH:-1}"
  GBS64_TAG="g40"
  GBS16_TAG="g10"
  GBS32_TAG="g20"
  GBSE7_TAG="g32"
  AC_MODE="${AC_MODE:-selective}"
  AC_STRIDE="${AC_STRIDE:-1}"
else
  echo "ERROR: SCALE must be '96g' or 'raw' (got '${SCALE}')" >&2
  exit 1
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
  --prefetch-depth "${PREFETCH_DEPTH}"
  "${COMPILE_FLAG}"
  --sp-sizes 1,2,4,8
  --static-cp-sp "${STATIC_CP_SP}"
  --outlier-threshold "${OUTLIER_THRESHOLD}"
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
      --lengths-file "${WL_DIR}/ct_v6p6_val05_s24_31_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_val05_s24_31_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_val07_s120_127_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_135_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_main_s136_151_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_151_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_135_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e5_win_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e5_swap_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_main_s120_135_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w16_s120_131_${GBS16_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w32_s120_131_${GBS32_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w64_s120_131_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e6_w64_s120_131_${GBS64_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e7_long500_${GBSE7_TAG}_${SCALE}.json"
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
      --lengths-file "${WL_DIR}/ct_v6p6_e7_long500_${GBSE7_TAG}_${SCALE}.json"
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

echo "[run_runbook_1201] EXP=${EXP} SCALE=${SCALE} SCP=SP${STATIC_CP_SP} OT=${OUTLIER_THRESHOLD} AC=${AC_MODE}(stride=${AC_STRIDE}) PREFETCH=${PREFETCH_DEPTH} NNODES=${NNODES} NPROC=${NPROC} NODE_RANK=${NODE_RANK}"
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
