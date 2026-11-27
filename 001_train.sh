#!/bin/bash

#$ -N nanochat-train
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

# Hardware & run identity
DEPTH="${DEPTH:-12}"
DEVICE_BATCH_SIZE="${DEVICE_BATCH_SIZE:-32}"
NPROC="${NPROC:-4}"
SEED="${SEED:-56}" #142
WANDB_RUN="${WANDB_RUN:-dummy}"

# Backend Optimizer options: muon_adamw | muon_adamw_plain | adamw_only | tula_fused | tula_adamw_fused
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-tula_adamw_fused}"
MODEL_TAG="${MODEL_TAG:-d${DEPTH}_${OPTIMIZER_TYPE}_${JOB_ID:-manual}}" 
GRAD_SYNC="${GRAD_SYNC:-1}"
KEEP_CHECKPOINT="${KEEP_CHECKPOINT:-1}" # 1 = saves model weights under the named MODEL_TAG
RUN_FINAL_EVAL="${RUN_FINAL_EVAL:-1}"   # 1 = runs scripts.base_eval inline after pretrain

# Pretrain horizon & WSD LR schedule ("" = use base_train.py defaults)
PRETRAIN_NUM_ITERATIONS="${PRETRAIN_NUM_ITERATIONS:-5000}" # for speedruns leave it as default, automatically determined by the tokens-params ratio.
PRETRAIN_RATIO="${PRETRAIN_RATIO:-10.5}"                   # tokens per scaling params, suggested range [8.5,10.5], Chinchilla 20.
PRETRAIN_WARMUP_STEPS="${PRETRAIN_WARMUP_STEPS:-120}"      # Comment: Muon needs less warmup
PRETRAIN_WARMDOWN_RATIO="${PRETRAIN_WARMDOWN_RATIO:-0.45}" # given warmdown x, the LRs start decaying post x*total_steps
PRETRAIN_FINAL_LR_FRAC="${PRETRAIN_FINAL_LR_FRAC:-0.05}"   

# Pre-scale learning rates & weight decay ("" = use base_train.py defaults)
PRETRAIN_MATRIX_LR="${PRETRAIN_MATRIX_LR:-0.01}"           # Learning rate of matrix-valued parameters. Comment: train AdamW 1 order of magn below Muon/Theopoula.
PRETRAIN_EMBEDDING_LR="${PRETRAIN_EMBEDDING_LR:-0.3}"
PRETRAIN_UNEMBEDDING_LR="${PRETRAIN_UNEMBEDDING_LR:-0.008}"
PRETRAIN_SCALAR_LR="${PRETRAIN_SCALAR_LR:-0.5}"
PRETRAIN_WEIGHT_DECAY="${PRETRAIN_WEIGHT_DECAY:-0.15}"

# Eval cadence during pretraining
WINDOW_PATTERN="${WINDOW_PATTERN:-L}"    #L for full attention, default SSSL for 3 sliding-window layers, supports SL and SSL.
EVAL_EVERY="${EVAL_EVERY:-1000}"
EVAL_TOKENS="${EVAL_TOKENS:-5242880}"
CORE_METRIC_EVERY="${CORE_METRIC_EVERY:--1}" # -1 disables evaluation during training
SAMPLE_EVERY="${SAMPLE_EVERY:--1}"

# Backend optimizers specific knobs
MUON_MOMENTUM="${MUON_MOMENTUM:-0.9}"
MUON_NS_STEPS="${MUON_NS_STEPS:-5}"
MUON_BETA2="${MUON_BETA2:-}"        #Used only by the norMuon implementation (ignore)

ADAMW_BETA1="${ADAMW_BETA1:-0.8}"   #EMA parameter
ADAMW_BETA2="${ADAMW_BETA2:-0.95}"
ADAMW_EPS="${ADAMW_EPS:-}"
ADAMW_CLIP_GRAD_NORM="${ADAMW_CLIP_GRAD_NORM:-0.0}"
ADAMW_CONST_WD="${ADAMW_CONST_WD:-1}"  # 1 turns off weight decay's scheduler

TULA_TAME_EPS="${TULA_TAME_EPS:-3e-4}"               # Theopoula's boosting-parameter
TULA_BETA1="${TULA_BETA1:-0.82}"                     # EMA parameter
TULA_BIAS_CORRECTION="${TULA_BIAS_CORRECTION:-1}"    # ON highly suggested
TULA_BOOST_SCHEDULE="${TULA_BOOST_SCHEDULE:-on}"     # ON highly suggested
TULA_BOOST_START="${TULA_BOOST_START:-3e-4}"         # Overides the boosting-parameter (warmup is unstable for small values)
TULA_BOOST_END="${TULA_BOOST_END:-1e-11}"            # Suggested range 1e-08 to 1e-12
TULA_BOOST_HOLD_FRAC="${TULA_BOOST_HOLD_FRAC:-0}"    # Experimental, delays the boosting scheduler
TULA_TAMING_MODE="${TULA_TAMING_MODE:-elementwise}"  # Options: "elementwise" | "rowwise"
TULA_TAMING_NORM="${TULA_TAMING_NORM:-l2}"           # Options: "max" | "mean" | "rms" | "l2" (redundant when MODE=elementwise)

# Environment activation (compatible with Eddie HPC modules and generic Linux servers)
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
export PIP_CACHE_DIR="${PROJECT_ROOT}/cache/pip"
export HF_HOME="${PROJECT_ROOT}/cache/huggingface"
export TORCH_HOME="${PROJECT_ROOT}/cache/torch"
export UV_CACHE_DIR="${PROJECT_ROOT}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${PROJECT_ROOT}/tools/uv-python"
export XDG_DATA_HOME="${PROJECT_ROOT}/tools/xdg-data"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# Assembles CLI arguments cleanly from non-empty variables.
OPT_ARGS="--optimizer-type=${OPTIMIZER_TYPE}"
[ -n "$PRETRAIN_NUM_ITERATIONS" ] && OPT_ARGS+=" --num-iterations=${PRETRAIN_NUM_ITERATIONS}"
[ -n "$PRETRAIN_RATIO"          ] && OPT_ARGS+=" --target-param-data-ratio=${PRETRAIN_RATIO}"
[ -n "$PRETRAIN_WARMUP_STEPS"   ] && OPT_ARGS+=" --warmup-steps=${PRETRAIN_WARMUP_STEPS}"
[ -n "$PRETRAIN_WARMDOWN_RATIO" ] && OPT_ARGS+=" --warmdown-ratio=${PRETRAIN_WARMDOWN_RATIO}"
[ -n "$PRETRAIN_FINAL_LR_FRAC"  ] && OPT_ARGS+=" --final-lr-frac=${PRETRAIN_FINAL_LR_FRAC}"

[ -n "$PRETRAIN_MATRIX_LR"      ] && OPT_ARGS+=" --matrix-lr=${PRETRAIN_MATRIX_LR}"
[ -n "$PRETRAIN_EMBEDDING_LR"   ] && OPT_ARGS+=" --embedding-lr=${PRETRAIN_EMBEDDING_LR}"
[ -n "$PRETRAIN_UNEMBEDDING_LR" ] && OPT_ARGS+=" --unembedding-lr=${PRETRAIN_UNEMBEDDING_LR}"
[ -n "$PRETRAIN_SCALAR_LR"      ] && OPT_ARGS+=" --scalar-lr=${PRETRAIN_SCALAR_LR}"
[ -n "$PRETRAIN_WEIGHT_DECAY"   ] && OPT_ARGS+=" --weight-decay=${PRETRAIN_WEIGHT_DECAY}"

if [ "$OPTIMIZER_TYPE" = "muon_adamw" ] || [ "$OPTIMIZER_TYPE" = "muon_adamw_plain" ]; then
    [ -n "$MUON_MOMENTUM" ] && OPT_ARGS+=" --muon-momentum=${MUON_MOMENTUM}"
    [ -n "$MUON_NS_STEPS" ] && OPT_ARGS+=" --muon-ns-steps=${MUON_NS_STEPS}"
    [ -n "$MUON_BETA2"    ] && OPT_ARGS+=" --muon-beta2=${MUON_BETA2}"
else
    [ -n "$GRAD_SYNC"     ] && OPT_ARGS+=" --grad-sync=${GRAD_SYNC}"
fi

if [ "$OPTIMIZER_TYPE" = "adamw_only" ]; then
    [ -n "$ADAMW_BETA1"          ] && OPT_ARGS+=" --adamw-beta1=${ADAMW_BETA1}"
    [ -n "$ADAMW_BETA2"          ] && OPT_ARGS+=" --adamw-beta2=${ADAMW_BETA2}"
    [ -n "$ADAMW_EPS"            ] && OPT_ARGS+=" --adamw-eps=${ADAMW_EPS}"
    [ -n "$ADAMW_CLIP_GRAD_NORM" ] && OPT_ARGS+=" --adamw-clip-grad-norm=${ADAMW_CLIP_GRAD_NORM}"
    [ -n "$ADAMW_CONST_WD"       ] && OPT_ARGS+=" --adamw-const-wd=${ADAMW_CONST_WD}"
fi

if [ "$OPTIMIZER_TYPE" = "tula_fused" ] || [ "$OPTIMIZER_TYPE" = "tula_adamw_fused" ]; then
    if [ "$TULA_BOOST_SCHEDULE" = "on" ]; then
        OPT_ARGS+=" --tula-boost-schedule=1"
        OPT_ARGS+=" --tula-boost-start=${TULA_BOOST_START}"
        OPT_ARGS+=" --tula-boost-end=${TULA_BOOST_END}"
        OPT_ARGS+=" --tula-boost-hold-frac=${TULA_BOOST_HOLD_FRAC}"
        echo "TULA boost schedule ON: ${TULA_BOOST_START} -> ${TULA_BOOST_END} (hold ${TULA_BOOST_HOLD_FRAC})"
    else
        OPT_ARGS+=" --tula-tame-eps=${TULA_TAME_EPS}"
    fi
    [ -n "$TULA_BETA1"           ] && OPT_ARGS+=" --tula-beta1=${TULA_BETA1}"
    [ -n "$TULA_BIAS_CORRECTION" ] && OPT_ARGS+=" --tula-bias-correction=${TULA_BIAS_CORRECTION}"
    [ -n "$TULA_TAMING_MODE"     ] && OPT_ARGS+=" --tula-taming-mode=${TULA_TAMING_MODE}"
    [ -n "$TULA_TAMING_NORM"     ] && OPT_ARGS+=" --tula-taming-norm=${TULA_TAMING_NORM}"
fi

# Diagnostic header (keeps exact field labels parsed by loss_table2.py).
echo "============================================"
echo "nanochat Pretraining Run"
echo "============================================"
echo "Job ID:        ${JOB_ID:-interactive}"
echo "Node:          $(hostname)"
echo "Start time:    $(date)"
echo "Depth:         d${DEPTH} @ batch=${DEVICE_BATCH_SIZE}/GPU x ${NPROC} GPUs"
echo "OPTIMIZER:     $OPTIMIZER_TYPE"
echo "Model tag:     $MODEL_TAG"
echo ""
echo "--- PRETRAIN ---"
echo "  num_iter:     ${PRETRAIN_NUM_ITERATIONS:-auto}    warmup_steps: ${PRETRAIN_WARMUP_STEPS:-40}"
echo "  warmdown:     ${PRETRAIN_WARMDOWN_RATIO:-0.65}    final_lr_frac: ${PRETRAIN_FINAL_LR_FRAC:-0.05}"
echo "  LRs (matrix/emb/unemb/scalar): ${PRETRAIN_MATRIX_LR:-0.02} / ${PRETRAIN_EMBEDDING_LR:-0.3} / ${PRETRAIN_UNEMBEDDING_LR:-0.008} / ${PRETRAIN_SCALAR_LR:-0.5}"
echo "  weight_decay: ${PRETRAIN_WEIGHT_DECAY:-0.28}"
echo "  resolved:     $OPT_ARGS"
echo "============================================"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo 'N/A')"
echo "Python: $(which python)   |   Torch: $(python -c 'import torch; print(torch.__version__)')"
echo "NANOCHAT_BASE: $NANOCHAT_BASE_DIR"
echo "============================================"

GPU_COUNT=$(python -c 'import torch; print(torch.cuda.device_count())')
if [ "$GPU_COUNT" -lt "$NPROC" ]; then
    echo "ERROR: Expected $NPROC GPUs but found only $GPU_COUNT"
    exit 1
fi

LOG_ID="${JOB_ID:-$$}"
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu,temperature.gpu \
    --format=csv -l 30 > "logs/gpu_monitor-${LOG_ID}.csv" 2>/dev/null &
GPU_MONITOR_PID=$!
trap 'kill "$GPU_MONITOR_PID" 2>/dev/null || true' EXIT

START_TIME=$SECONDS
python -m nanochat.report reset 2>/dev/null || true

# Stage 1 — Build tokenizer only if not already cached in $NANOCHAT_BASE_DIR/tokenizer.
TOK_DIR="${NANOCHAT_BASE_DIR}/tokenizer"
if [ -f "${TOK_DIR}/tokenizer.pkl" ] && [ -f "${TOK_DIR}/token_bytes.pt" ]; then
    echo ">>> STAGE 1: Tokenizer cached — skipping tok_train/tok_eval"
else
    echo ">>> STAGE 1: Training tokenizer"
    python -m scripts.tok_train --max-chars 2000000000
    python -m scripts.tok_eval
fi

# Stage 2 — Distributed pretraining.
echo ""
echo ">>> STAGE 2: Pretrain d${DEPTH} (${OPTIMIZER_TYPE})"
PRETRAIN_START=$SECONDS
torchrun --standalone --nproc_per_node="$NPROC" -m scripts.base_train -- \
    --depth="$DEPTH" \
    --model-tag="$MODEL_TAG" \
    --seed="$SEED" \
    --device-batch-size="$DEVICE_BATCH_SIZE" \
    --window-pattern="$WINDOW_PATTERN" \
    --run="$WANDB_RUN" \
    --sample-every="$SAMPLE_EVERY" \
    --eval-every="$EVAL_EVERY" \
    --eval-tokens="$EVAL_TOKENS" \
    --core-metric-every="$CORE_METRIC_EVERY" \
    $OPT_ARGS
PRETRAIN_DURATION=$((SECONDS - PRETRAIN_START))
echo ">>> Pretrain done in $((PRETRAIN_DURATION/3600))h $((PRETRAIN_DURATION%3600/60))m"

# Stage 3 (optional) — In-pipeline CORE/BPB evaluation.
if [ "$RUN_FINAL_EVAL" = "1" ]; then
    echo ""
    echo ">>> STAGE 3: Base Evaluation (${MODEL_TAG})"
    torchrun --standalone --nproc_per_node="$NPROC" -m scripts.base_eval -- \
        --eval core \
        --model-tag="$MODEL_TAG" \
        --device-batch-size="$DEVICE_BATCH_SIZE"
fi

if [ "$KEEP_CHECKPOINT" = "0" ]; then
    rm -rf "${NANOCHAT_BASE_DIR}/base_checkpoints/${MODEL_TAG}"
    echo ">>> Deleted checkpoint directory: ${MODEL_TAG}"
fi

python -m nanochat.report generate 2>/dev/null || true
echo ">>> Total elapsed: $(( (SECONDS - START_TIME) / 60 ))m"
