#!/bin/bash
# Environment, FlashAttention, ClimbMix-400B shard, eval_bundle, and BPE tokenizer setup.

set -euo pipefail

# Auto-detects PROJECT_ROOT so anyone forking can run in place without editing paths (override via PROJECT_ROOT=...).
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

NANOCHAT_REPO="${PROJECT_ROOT}/nanochat"
NANOCHAT_CACHE="${NANOCHAT_BASE_DIR:-${PROJECT_ROOT}/cache/nanochat}"
UV_HOME="${PROJECT_ROOT}/tools/uv"

# NUM_SHARDS controls how many ClimbMix-400B training shards (~61M tokens, ~92MB each) to download.
# Validation shard (shard_06542.parquet) is always downloaded alongside training shards. Purpose: controlled comparison with Karpathy.
# Reference table for Karpathy's optimal 9.5-10.5 token Vs. scaling-param ratio (lower than Chinchilla ~20):
# Table Guide: nanochat Width Params Scaling Total Tokens @10.5 ClimbMix used -> Suggested NUM_SHARDS
#                  d12   768  0.14B   0.49B  1.4B  <1%  -> NUM_SHARDS=30
#                  d24 1,536  0.78B   2.09B  8.2B   3%  -> NUM_SHARDS=170
#                  d30 1,920  1.45B   3.47B 15.3B   6%  -> NUM_SHARDS=280
#                  d32 2,048  1.74B   4.03B 18.3B   7%  -> NUM_SHARDS=330
#                  d56 3,584  8.87B  15.68B   93B  36%  -> NUM_SHARDS=1600
NUM_SHARDS="${NUM_SHARDS:-280}"
DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-4}"
INSTALL_FA2="${INSTALL_FA2:-1}"
TRAIN_TOKENIZER="${TRAIN_TOKENIZER:-1}"

echo "============================================"
echo "nanochat Pretraining Pipeline Setup"
echo "Project root:  $PROJECT_ROOT"
echo "Repo dir:      $NANOCHAT_REPO"
echo "Cache dir:     $NANOCHAT_CACHE"
echo "Train shards:  $NUM_SHARDS (+1 val shard)"
echo "============================================"

# [0/5] Creates local cache & tool directories inside PROJECT_ROOT (keeps $HOME untouched on HPC clusters).
mkdir -p "${NANOCHAT_CACHE}"
mkdir -p "${PROJECT_ROOT}/cache/huggingface"
mkdir -p "${PROJECT_ROOT}/cache/torch"
mkdir -p "${PROJECT_ROOT}/cache/pip"
mkdir -p "${PROJECT_ROOT}/cache/uv"
mkdir -p "${UV_HOME}"
mkdir -p "${PROJECT_ROOT}/tools/uv-python"
mkdir -p "${PROJECT_ROOT}/tools/uv-tools"
mkdir -p "${PROJECT_ROOT}/tools/xdg-data"

# Original Pull: Cloned karpathy/nanochat at commit 0aaca568 (merged April 14, 2026).
# Upstream clone/pull is commented out because this repository already bundles the standalone modified nanochat tree.
# if [ ! -d "$NANOCHAT_REPO" ]; then
#     git clone https://github.com/karpathy/nanochat.git "$NANOCHAT_REPO"
# fi
cd "$NANOCHAT_REPO"

# [1/5] Installs uv package manager if not already available.
echo "[1/5] Checking uv package manager..."
if ! command -v uv &>/dev/null && [ ! -x "${UV_HOME}/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | \
        env UV_INSTALL_DIR="${UV_HOME}" INSTALLER_NO_MODIFY_PATH=1 sh
fi
export PATH="${UV_HOME}:$PATH"
export UV_CACHE_DIR="${PROJECT_ROOT}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${PROJECT_ROOT}/tools/uv-python"
export UV_TOOL_DIR="${PROJECT_ROOT}/tools/uv-tools"
export XDG_DATA_HOME="${PROJECT_ROOT}/tools/xdg-data"
export PIP_CACHE_DIR="${PROJECT_ROOT}/cache/pip"
export HF_HOME="${PROJECT_ROOT}/cache/huggingface"
export TORCH_HOME="${PROJECT_ROOT}/cache/torch"
export NANOCHAT_BASE_DIR="${NANOCHAT_CACHE}"

# [2/5] Creates Python venv and install core GPU dependencies (includes HF `kernels` for Hopper FA3 & `rustbpe` wheel).
echo "[2/5] Syncing Python environment (PyTorch + CUDA 12.8)..."
[ -d ".venv" ] || uv venv --python 3.10
#  --inexact preserves out-of-lock wheels like flash-attn across repeated setup runs.
uv sync --extra gpu --inexact
source .venv/bin/activate

# [3/5] Installs FlashAttention-2 (`flash_attn`) for Ampere/Ada GPUs (A100, L40, RTX 30/40).
# Backwards compatibility with Hopper FA3: FA3 loads from `kernels` on sm90, whereas FA2 lives in `flash_attn` for sm80/sm89.
if [ "$INSTALL_FA2" = "1" ]; then
    echo "[3/5] Installing FlashAttention-2 wheel (for Ampere/Ada GPUs)..."
    if python -c "import flash_attn" &>/dev/null; then
        echo "  flash_attn already installed."
    else
        PY_TAG=$(python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")
        FA2_WHEEL_URL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.0/flash_attn-2.8.3+cu128torch2.9-${PY_TAG}-${PY_TAG}-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl"
        uv pip install "$FA2_WHEEL_URL" \
            || uv pip install flash-attn --no-build-isolation \
            || echo "  WARNING: Could not install flash-attn automatically; sm90 uses FA3 via kernels and other GPUs fall back to SDPA."
    fi
fi

# Pre-cache Hopper FA3 kernel weights from HuggingFace Hub if online (small download, avoids offline compute-node fetch).
python -c "
try:
    from huggingface_hub import snapshot_download
    snapshot_download('varunneal/flash-attention-3')
    print('  Pre-cached FA3 kernel bundle for Hopper (sm90) offline nodes.')
except Exception:
    pass
" 2>/dev/null || true

# [4/5] Downloads ClimbMix-400B shards + CORE eval_bundle.zip for offline GPU compute nodes.
echo "[4/5] Downloading ClimbMix-400B shards (NUM_SHARDS=${NUM_SHARDS}) and CORE eval bundle..."
if [ "$NUM_SHARDS" -gt 0 ]; then
    python -m nanochat.dataset -n "$NUM_SHARDS" -w "$DOWNLOAD_WORKERS"
fi

EVAL_BUNDLE_URL="https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
if [ ! -f "${NANOCHAT_CACHE}/eval_bundle/core.yaml" ]; then
    echo "  Downloading CORE eval_bundle.zip..."
    TMP_ZIP="${NANOCHAT_CACHE}/eval_bundle.zip"
    curl -fL -o "$TMP_ZIP" "$EVAL_BUNDLE_URL"
    unzip -q -o "$TMP_ZIP" -d "$NANOCHAT_CACHE"
    rm -f "$TMP_ZIP"
    echo "  CORE eval_bundle ready at ${NANOCHAT_CACHE}/eval_bundle"
else
    echo "  CORE eval_bundle already present."
fi

# [5/5] Trains & caches the 65,536-vocab BPE tokenizer once so GPU training jobs can skip Stage 1.
TOK_DIR="${NANOCHAT_CACHE}/tokenizer"
if [ "$TRAIN_TOKENIZER" = "1" ] && [ "$NUM_SHARDS" -ge 8 ]; then
    if [ -f "${TOK_DIR}/tokenizer.pkl" ] && [ -f "${TOK_DIR}/token_bytes.pt" ]; then
        echo "[5/5] Tokenizer already cached at ${TOK_DIR}."
    else
        echo "[5/5] Training 65k BPE tokenizer on ~2B characters..."
        python -m scripts.tok_train --max-chars 2000000000
        python -m scripts.tok_eval
    fi
else
    echo "[5/5] Skipping tokenizer training (TRAIN_TOKENIZER=${TRAIN_TOKENIZER}, NUM_SHARDS=${NUM_SHARDS})."
fi

SHARD_COUNT=$(find "${NANOCHAT_CACHE}" -name "*.parquet" 2>/dev/null | wc -l)
echo ""
echo "============================================"
echo "SETUP COMPLETE"
echo "  Python:       $(which python)"
echo "  PyTorch:      $(python -c 'import torch; print(torch.__version__)')"
echo "  Parquet files:${SHARD_COUNT}"
echo "  Eval bundle:  $( [ -f "${NANOCHAT_CACHE}/eval_bundle/core.yaml" ] && echo 'OK' || echo 'MISSING' )"
echo "  Tokenizer:    $( [ -f "${TOK_DIR}/tokenizer.pkl" ] && echo 'OK' || echo 'pending (will build on first run)' )"
echo "============================================"
