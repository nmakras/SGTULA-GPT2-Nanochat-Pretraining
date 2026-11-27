#!/usr/bin/env python3
"""
Overlay training loss curves from multiple nanochat runs.

USAGE:
    python plot_multi.py \
        --run logs/nanochat-111.out "Muon+AdamW" \
        --run logs/nanochat-222.out "AdamW-only" \
        --run logs/nanochat-333.out "TULA" \
        -o comparison.png
"""

import re
import sys
import os
import argparse


def parse_training_log(filepath):
    #Extract step and smoothed loss from a nanochat .out log.
    steps, losses = [], []
    val_steps, val_bpbs = [], []

    step_re = re.compile(
        r"step\s+(\d+)/(\d+)\s+\([\d.]+%\)\s+\|"
        r"\s+loss:\s+([\d.]+)"
    )
    val_re = re.compile(r"Step\s+(\d+)\s+\|\s+Validation bpb:\s+([\d.]+)")

    with open(filepath) as f:
        for line in f:
            m = step_re.search(line)
            if m:
                steps.append(int(m.group(1)))
                losses.append(float(m.group(3)))
                continue
            m = val_re.search(line)
            if m:
                val_steps.append(int(m.group(1)))
                val_bpbs.append(float(m.group(2)))

    return steps, losses, val_steps, val_bpbs


#MovingAverage (smoothed plotting) is commented out.
def plot_comparison(runs, output_path, title=None):
    #Single-panel plot: smoothed training loss vs steps for all runs.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706",
              "#0891b2", "#be185d", "#4338ca"]

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (label, steps, losses, val_steps, val_bpbs) in enumerate(runs):
        c = colors[i % len(colors)]

        # Raw loss (very faint)
        #ax.plot(steps, losses, color=c, alpha=0.15, linewidth=0.4)
        ax.plot(steps, losses, color=c, linewidth=0.8, label=label)

        # Smoothed loss (EMA)
        #if len(losses) > 10:
         #   smooth = []
          #  s = losses[0]
           # for v in losses:
            #    s = 0.95 * s + 0.05 * v
             #   smooth.append(s)
            #ax.plot(steps, smooth, color=c, linewidth=2.0, label=label)
        #else:
         #   ax.plot(steps, losses, color=c, linewidth=2.0, label=label)

        # Val BPB markers
        if val_bpbs:
            ax.plot(val_steps, val_bpbs, 'o', color=c, markersize=5, alpha=0.7)
            ax.annotate(f"bpb={val_bpbs[-1]:.4f}", (val_steps[-1], val_bpbs[-1]),
                        textcoords="offset points", xytext=(8, 4),
                        fontsize=8, color=c, fontweight="bold")

    ax.set_xlabel("Step", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(title or "nanochat Training Loss Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#fafafa")
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Overlay training loss curves from multiple nanochat runs")
    parser.add_argument("--run", nargs=2, action="append", metavar=("FILE", "LABEL"),
                        required=True, help="Log file and its label (use multiple --run flags)")
    parser.add_argument("-o", "--output", default="comparison_plot.png",
                        help="Output PNG path")
    parser.add_argument("-t", "--title", default=None, help="Plot title")
    args = parser.parse_args()

    runs = []
    for filepath, label in args.run:
        if not os.path.exists(filepath):
            print(f"WARNING: {filepath} not found, skipping")
            continue
        steps, losses, val_steps, val_bpbs = parse_training_log(filepath)
        if not steps:
            print(f"WARNING: No training steps in {filepath}")
            continue
        runs.append((label, steps, losses, val_steps, val_bpbs))
        print(f"Parsed {filepath}: {len(steps)} steps, label='{label}'")

    if not runs:
        print("ERROR: No data to plot")
        sys.exit(1)

    plot_comparison(runs, args.output, title=args.title)


if __name__ == "__main__":
    main()