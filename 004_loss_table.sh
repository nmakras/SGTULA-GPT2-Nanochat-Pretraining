#!/bin/bash
# Unified training-log table & trajectory extractor (wraps loss_table2.py).
# Usage:
#    bash 004_loss_table.sh
#    PCT_TABLE=1 bash 004_loss_table.sh
#    bash 004_loss_table.sh --run logs/a.out "Muon" --run logs/b.out "TulaW" --pct-table -o logs/table.txt

#$ -N nanochat_losstbl
#$ -cwd
#$ -l h_rt=00:05:00
#$ -l h_vmem=4G
#$ -o logs/$JOB_NAME-$JOB_ID.out
#$ -e logs/$JOB_NAME-$JOB_ID.err

set -euo pipefail

# --- EDIT YOUR TABLE INPUTS HERE ---
OUTPUT="${OUTPUT:-logs/d12_loss_table.txt}"
TITLE="${TITLE:-d12 Optimizer Comparison (5,000 steps)}"
WARMUP="${WARMUP:-120}"
DENSE_MULT="${DENSE_MULT:-2}"
DENSE_EVERY="${DENSE_EVERY:-10}"
COARSE_EVERY="${COARSE_EVERY:-200}"
PCT_TABLE="${PCT_TABLE:-1}"                   # 1 = include 10%..100% summary table

RUNS=(
    --run "logs/nanochat-train-62943994.out" "Muon"
    --run "logs/nanochat-train-62943995.out" "AdamW"
    --run "logs/nanochat-train-62984644.out" "SG-TheoPouLA"
)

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

if [ "$#" -gt 0 ]; then
    python "${PROJECT_ROOT}/loss_table2.py" "$@"
else
    EXTRA_FLAGS=""
    [ "$PCT_TABLE" = "1" ] && EXTRA_FLAGS="--pct-table"

    python "${PROJECT_ROOT}/loss_table2.py" \
        "${RUNS[@]}" \
        --warmup "$WARMUP" \
        --dense-mult "$DENSE_MULT" \
        --dense-every "$DENSE_EVERY" \
        --coarse-every "$COARSE_EVERY" \
        $EXTRA_FLAGS \
        -t "$TITLE" \
        -o "$OUTPUT" >/dev/null

    python - "$OUTPUT" "${RUNS[@]}" <<'PY'
import os, re, sys
out_path, raw = sys.argv[1], sys.argv[2:]
pairs = [(raw[i+1], raw[i+2]) for i in range(0, len(raw), 3) if raw[i] == "--run"]
cores, kept = {}, []
for fp, lab in pairs:
    if not os.path.exists(fp):
        continue
    txt = open(fp, encoding="utf-8", errors="replace").read()
    if not re.search(r"step\s+\d+/\d+", txt):
        continue
    jn = os.path.splitext(os.path.basename(fp))[0]
    m = re.findall(r"CORE metric:\s*([\d.]+)", txt, re.I)
    val = float(m[-1]) if m else None
    cores[(jn, lab)] = val
    kept.append((jn, lab, val))

if any(v is not None for *_, v in kept) and os.path.exists(out_path):
    cw = [max(len(jn), len(lab), 6) for jn, lab, _ in kept]
    core_row = "CORE".ljust(8) + "  " + "  ".join(
        (f"{v:.4f}" if v is not None else "—").center(w) for (_, _, v), w in zip(kept, cw)
    )
    out = []
    for line in open(out_path, encoding="utf-8").read().splitlines():
        out.append(line)
        m = re.match(r"^RUN (\S+) \| (.+)$", line)
        if m and cores.get((m.group(1), m.group(2))) is not None:
            out.append(f"core: {cores[(m.group(1), m.group(2))]:.4f}")
        elif line.startswith("%train  "):
            out.append(core_row)
    open(out_path, "w", encoding="utf-8").write("\n".join(out) + "\n")
PY

    cat "$OUTPUT"
    echo "Saved: $OUTPUT"
fi