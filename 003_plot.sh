#!/bin/bash
# Unified plotting script supporting both multi-run loss comparison and single-run 6-panel dashboards.
# Usage:
# 1) Multi-run overlay (default, edits RUNS array below or passes CLI args):
#       bash 003_plot.sh
#       bash 003_plot.sh --run logs/a.out "Muon" --run logs/b.out "TulaW" -o logs/compare.png -t "d24 Comparison"
# 2) Single-run 6-panel dashboard (+ GPU telemetry CSV if present):
#       MODE=single LOG_FILE=logs/nanochat-train-12345.out bash 003_plot.sh

#$ -N nanochat_plot
#$ -cwd
#$ -l h_rt=00:10:00
#$ -l h_vmem=8G
#$ -o logs/$JOB_NAME-$JOB_ID.out
#$ -e logs/$JOB_NAME-$JOB_ID.err

set -euo pipefail

# --- EDIT YOUR PLOT INPUTS HERE ---
MODE="${MODE:-multi}"                         # "multi" = overlay curve | "single" = 6-panel dashboard
OUTPUT="${OUTPUT:-logs/d12_comparison.png}"
TITLE="${TITLE:-d12 nanochat Pretraining: Optimizer Comparison @ Chinchilla Ratio}"

# Used when MODE="multi" (pairs of: log_path  "Legend Label")
RUNS=(
    --run "logs/nanochat-train-62943994.out" "Muon"
    --run "logs/nanochat-train-62943995.out" "AdamW"
    --run "logs/nanochat-train-62984644.out" "SG-TheoPouLA"
)

# Used only when MODE="single" (leave empty to auto-pick newest .out)
LOG_FILE="${LOG_FILE:-logs/nanochat-train-ZZZZZZ.out}"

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

NANOCHAT_REPO="${PROJECT_ROOT}/nanochat"
UV_HOME="${PROJECT_ROOT}/tools/uv"
export PATH="${UV_HOME}:$PATH"
export UV_CACHE_DIR="${PROJECT_ROOT}/cache/uv"
export PIP_CACHE_DIR="${PROJECT_ROOT}/cache/pip"

cd "$NANOCHAT_REPO"
source .venv/bin/activate

if [ "$MODE" = "single" ]; then
    LOG_FILE="${LOG_FILE:-$(ls -t logs/*.out 2>/dev/null | head -1)}"
    if [ -z "$LOG_FILE" ]; then
        echo "ERROR: No .out log file found. Set LOG_FILE=logs/<run>.out" >&2
        exit 1
    fi
    OUT_PNG="${OUTPUT:-${LOG_FILE%.out}_plot.png}"
    python "${PROJECT_ROOT}/plot_training.py" "$LOG_FILE" -o "$OUT_PNG" ${TITLE:+-t "$TITLE"}
else
    if [ "$#" -gt 0 ]; then
        python "${PROJECT_ROOT}/plot_multi.py" "$@"
    else
        python "${PROJECT_ROOT}/plot_multi.py" "${RUNS[@]}" -o "$OUTPUT" -t "$TITLE"
    fi
fi
