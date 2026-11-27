#!/bin/bash
# Standalone CORE / BPB / sample evaluation for a saved base checkpoint in a fresh GPU process.
# Examples:
# MODEL_TAG=d24_tula_adamw_fused_56082313 qsub 002_eval_core.sh
# DEPTH=24 OPTIMIZER_TYPE=tula_adamw_fused RUN_ID=56082313 bash 002_eval_core.sh
# EVAL_MODES=core,bpb DEVICE_BATCH_SIZE=8 MODEL_TAG=d12_adamw_only_56028040 bash 002_eval_core.sh

#$ -N nanochat-coreeval
#$ -cwd
#$ -q gpu
#$ -l h_rt=48:00:00
#$ -pe sharedmem 64
#$ -l h_vmem=256G
#$ -l gpu=4
#$ -l h='node1g05' 
#$ -o logs/$JOB_NAME-$JOB_ID.out
#$ -e logs/$JOB_NAME-$JOB_ID.err
#$ -m bea
#$ -M nmakras@ed.ac.uk

set -euo pipefail

# Auto-detects PROJECT_ROOT for both direct `bash` execution and SGE `qsub -cwd` spooling.
if [ -z "${PROJECT_ROOT:-}" ]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    if [ -d "${SCRIPT_DIR}/nanochat/nanochat" ]; then
        PROJECT_ROOT="$SCRIPT_DIR"
    elif [ -d "$(pwd)/nanochat/nanochat" ]; then
        PROJECT_ROOT="$(pwd)"
    elif [ -f "$(pwd)/pyproject.toml" ] && [ -d "$(pwd)/../nanochat" ]; then
        PROJECT_ROOT="$(cd .. && pwd)"
    else
        echo "ERROR: Could not locate PROJECT_ROOT. Export PROJECT_ROOT=/path/to/gpt2_speedrun." >&2
        exit 1
    fi
fi

DEPTH="${DEPTH:-12}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-tula_adamw_fused}"
RUN_ID="${RUN_ID:-62819184}"
MODEL_TAG="${MODEL_TAG:-d${DEPTH}_${OPTIMIZER_TYPE}${RUN_ID:+_${RUN_ID}}}"
STEP="${STEP:-}"
NPROC="${NPROC:-4}"
EVAL_MODES="${EVAL_MODES:-core}"             # Comma-separated subset of: core,bpb,sample
MAX_PER_TASK="${MAX_PER_TASK:--1}"           # Options: -1 = full CORE benchmark; e.g. 100 = quick estimate
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-16}" # Used by bpb mode
SPLIT_TOKENS="${SPLIT_TOKENS:-2097152}"

NANOCHAT_REPO="${PROJECT_ROOT}/nanochat"
NANOCHAT_CACHE="${NANOCHAT_BASE_DIR:-${PROJECT_ROOT}/cache/nanochat}"
UV_HOME="${PROJECT_ROOT}/tools/uv"
export NANOCHAT_BASE_DIR="$NANOCHAT_CACHE"

if [ -f /etc/profile.d/modules.sh ]; then
    . /etc/profile.d/modules.sh
    module load cuda/12.1.1 2>/dev/null || true
fi
export PATH="${UV_HOME}:$PATH"

cd "$NANOCHAT_REPO"
mkdir -p logs
source .venv/bin/activate

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
export HF_HOME="${PROJECT_ROOT}/cache/huggingface"
export TORCH_HOME="${PROJECT_ROOT}/cache/torch"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Resolves checkpoint directory (exact match or unique prefix match under base_checkpoints/).
CKPT_ROOT="${NANOCHAT_BASE_DIR}/base_checkpoints"
CKPT_DIR="${CKPT_ROOT}/${MODEL_TAG}"
if [ ! -d "$CKPT_DIR" ]; then
    PREFIX="$MODEL_TAG"
    shopt -s nullglob; MATCHES=("${CKPT_ROOT}/${PREFIX}"*); shopt -u nullglob
    if [ "${#MATCHES[@]}" -eq 1 ]; then
        CKPT_DIR="${MATCHES[0]}"
        MODEL_TAG="$(basename "$CKPT_DIR")"
        echo "NOTE: Resolved '${PREFIX}' -> '${MODEL_TAG}'"
    elif [ "${#MATCHES[@]}" -gt 1 ]; then
        echo "ERROR: Prefix '${PREFIX}' matches multiple checkpoints; specify RUN_ID or full MODEL_TAG:"
        for d in "${MATCHES[@]}"; do echo "  $(basename "$d")"; done
        exit 1
    else
        echo "ERROR: No checkpoint matching '${PREFIX}*' in ${CKPT_ROOT}"
        ls -1 "$CKPT_ROOT" 2>/dev/null || true
        exit 1
    fi
fi

if [ -z "$STEP" ]; then
    STEP=$(ls "$CKPT_DIR"/model_*.pt 2>/dev/null | sed -E 's#.*/model_0*([0-9]+)\.pt#\1#' | sort -n | tail -1)
fi
if [ -z "$STEP" ]; then
    echo "ERROR: No model_*.pt files found in ${CKPT_DIR}"
    exit 1
fi
PADDED=$(printf '%06d' "$STEP")

if echo "$EVAL_MODES" | grep -q core && [ ! -f "${NANOCHAT_BASE_DIR}/eval_bundle/core.yaml" ]; then
    echo "WARNING: ${NANOCHAT_BASE_DIR}/eval_bundle/core.yaml missing; run 000_setup.sh on a node with internet first."
fi

echo "============================================"
echo "nanochat Standalone Base Evaluation"
echo "Model tag:   $MODEL_TAG"
echo "Step:        $STEP (model_${PADDED}.pt)"
echo "Eval modes:  $EVAL_MODES   max_per_task=$MAX_PER_TASK   nproc=$NPROC"
echo "============================================"

torchrun --standalone --nproc_per_node="$NPROC" -m scripts.base_eval -- \
    --eval "$EVAL_MODES" \
    --model-tag="$MODEL_TAG" \
    --step="$STEP" \
    --max-per-task="$MAX_PER_TASK" \
    --device-batch-size="$DEVICE_BATCH_SIZE" \
    --split-tokens="$SPLIT_TOKENS"

# Copy step-indexed CSV to a model-tag-unique filename so same-step runs never overwrite one another.
CSV="${NANOCHAT_BASE_DIR}/base_eval/base_model_${PADDED}.csv"
TAGGED="${NANOCHAT_BASE_DIR}/base_eval/core_${MODEL_TAG}.csv"
if [ -f "$CSV" ]; then
    cp -f "$CSV" "$TAGGED"
    echo "============================================"
    echo "Saved per-tag CORE CSV: $TAGGED"
    grep -i '^CORE' "$TAGGED" || tail -1 "$TAGGED"
    echo "============================================"
fi
