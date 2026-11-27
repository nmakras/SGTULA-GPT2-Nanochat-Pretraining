#!/usr/bin/env python3
"""
Token-dense extract of nanochat runs for analysis.

USAGE:
    python loss_table.py \
        --run logs/a.out "Muon" --run logs/b.out "TULA" \
        --warmup 100 -o extract.txt
Knobs: --dense-every (default 10) up to --dense-mult x warmup, then
       --coarse-every (default 200). --pct-table for the legacy %% table.
"""
import argparse, bisect, os, re, sys

# Train-step line 
STEP_RE = re.compile(r"step\s+(\d+)/(\d+)\s+\([\d.]+%\)\s+\|\s+loss:\s+([\d.]+)")

# Optional per-step fields.
# grad_norm is the only one kept in the trajectory (not inferable), lr/val parsed for summary.
LR_RE       = re.compile(r"lrm?\s*[:=]\s*([\d.eE+\-]+)")
GRADNORM_RE = re.compile(r"(?:grad[_ ]?norm|gnorm)\s*[:=]\s*([\d.eE+\-]+)")
VAL_RE      = re.compile(r"(?:val(?:idation)?|core).*?bpb\s*[:=]?\s*([\d.]+)", re.I)
# Eval lines carry their own step ("Step N | Validation bpb: X"). 
# The end-of-run eval has no following train step to attach to, so it needs recovery.
VAL_STEP_RE = re.compile(r"Step\s+(\d+)\b.*?bpb\s*[:=]?\s*([\d.]+)", re.I)

# Targeted config extraction (ignores SKIP/torchrun/usage noise by construction).
# ADJUST patterns if your header format differs. <issing fields render as '?'.
CFG = {
    "opt":      re.compile(r"OPTIMIZER:\s*(\S+)"),
    "depth":    re.compile(r"Depth:\s*(d\d+)"),
    "batch":    re.compile(r"batch=([\w/]+)\s*[×x]\s*(\d+)", re.I),
    "warmup":   re.compile(r"warmup_steps:\s*(\d+)"),
    "lrs":      re.compile(r"LRs \(matrix/emb/unemb/scalar\):\s*"
                           r"([\d.eE+\-]+)\s*/\s*([\d.eE+\-]+)\s*/\s*([\d.eE+\-]+)\s*/\s*([\d.eE+\-]+)"),
    "wd":       re.compile(r"weight_decay:\s*([\d.eE+\-]+)"),
    "warmdown": re.compile(r"warmdown:\s*([\d.]+)\s*final_lr_frac:\s*([\d.]+)"),
    "boost":    re.compile(r"boost schedule ON:\s*(\S+)\s*(?:→|->)\s*(\S+)\s*\(hold\s*([\d.]+)\)"),
}

EVENT_MIN_RISE = 0.05  # below this, a loss rise is suppressed
MAX_EVENTS = 10
PERCENTAGES = list(range(10, 101, 10))


def parse_training_log(filepath):  # legacy, used by --pct-table
    steps, losses = [], []
    with open(filepath) as f:
        for line in f:
            m = STEP_RE.search(line)
            if m:
                steps.append(int(m.group(1))); losses.append(float(m.group(3)))
    return steps, losses


def parse_log_full(filepath):
    records, cfg = [], {}
    total = None
    counts = {"lr": 0, "grad_norm": 0, "val_bpb": 0}
    pending_val = None
    final_val = final_val_step = None       # end-of-run eval 
    with open(filepath) as f:
        for raw in f:
            line = raw.rstrip("\n")
            for k, rx in CFG.items():           # first match wins per field
                if k not in cfg:
                    mc = rx.search(line)
                    if mc:
                        cfg[k] = mc.groups()
            if VAL_RE is not None and not STEP_RE.search(line):
                mv = VAL_RE.search(line)
                if mv:
                    pending_val = float(mv.group(1)); counts["val_bpb"] += 1
                ms = VAL_STEP_RE.search(line)   # latest step-tagged eval = final val
                if ms:
                    final_val_step, final_val = int(ms.group(1)), float(ms.group(2))
            m = STEP_RE.search(line)
            if not m:
                continue
            total = int(m.group(2))
            rec = {"step": int(m.group(1)), "loss": float(m.group(3))}
            if GRADNORM_RE is not None:
                mg = GRADNORM_RE.search(line)
                if mg:
                    rec["grad_norm"] = float(mg.group(1)); counts["grad_norm"] += 1
            if LR_RE is not None and LR_RE.search(line):
                counts["lr"] += 1
            if pending_val is not None:
                rec["val_bpb"] = pending_val; pending_val = None
            records.append(rec)
    return {"records": records, "total": total, "cfg": cfg, "counts": counts,
            "final_val": final_val, "final_val_step": final_val_step}


def cfg_line(cfg, total):
    g = lambda k: cfg.get(k)
    opt   = g("opt")[0] if g("opt") else "?"
    depth = g("depth")[0] if g("depth") else "?"
    batch = "{}x{}".format(*g("batch")) if g("batch") else "?"
    wu    = g("warmup")[0] if g("warmup") else "?"
    lrs   = "/".join(g("lrs")) if g("lrs") else "?"
    wd    = g("wd")[0] if g("wd") else "?"
    wdn   = "{}/flf{}".format(*g("warmdown")) if g("warmdown") else "?"
    boost = "{}→{}/hold{}".format(*g("boost")) if g("boost") else "off"
    return (f"cfg: {opt} {depth} batch={batch} warmup={wu} "
            f"LR(m/e/u/s)={lrs} wd={wd} warmdown={wdn} boost={boost} steps={total}")


def detect_events(records, init_loss):
    ev = []
    for prev, cur in zip(records, records[1:]):
        rise = cur["loss"] - prev["loss"]
        above = cur["loss"] > init_loss
        if rise > 0 and (above or rise >= EVENT_MIN_RISE):
            ev.append((cur["step"], prev["loss"], cur["loss"], above))
    ev.sort(key=lambda e: (e[3], e[2] - e[1]), reverse=True)
    return sorted(ev[:MAX_EVENTS], key=lambda e: e[0])


def select_records(records, warmup, dense_mult, dense_every, coarse_every):
    if not records:
        return []
    dense_end = warmup * dense_mult
    out, last = [], None
    for i, r in enumerate(records):
        s = r["step"]
        edge = (i == 0 or i == len(records) - 1)
        gap = float("inf") if last is None else (s - last)
        cad = dense_every if s <= dense_end else coarse_every
        if edge or gap >= cad:
            out.append(r); last = s
    return out


def jobname_from_path(p):
    return os.path.splitext(os.path.basename(p))[0]


def render_extract(run, args):
    jn, lab, P = run["jobname"], run["label"], run["parsed"]
    recs = P["records"]
    init = recs[0]["loss"]
    mn = min(recs, key=lambda r: r["loss"]); fn = recs[-1]
    out = [f"RUN {jn} | {lab}", cfg_line(P["cfg"], P["total"])]
    out.append(f"sum: init={init:.4f} min={mn['loss']:.4f}@{mn['step']} "
               f"final={fn['loss']:.4f}@{fn['step']} n={len(recs)}")
    vals = [(r["step"], r["val_bpb"]) for r in recs if "val_bpb" in r]
    fv, fvs = P.get("final_val"), P.get("final_val_step")   # end-of-run eval (e.g. step 5000)
    if fv is not None and (not vals or fvs != vals[-1][0]):
        vals.append((fvs, fv))                              # had no train step to attach to
    if vals:
        out.append("bpb: " + " ".join(f"{s}:{v:.4f}" for s, v in vals))
    ev = detect_events(recs, init)
    if ev:
        out.append(f"events(rise>{EVENT_MIN_RISE} or *=above init {init:.2f}): " +
                   " ".join(f"{s}:{lo:.2f}>{hi:.2f}{'*' if ab else ''}" for s, lo, hi, ab in ev))
    else:
        out.append(f"events: none>{EVENT_MIN_RISE}")
    sel = select_records(recs, args.warmup, args.dense_mult, args.dense_every, args.coarse_every)
    has_gn = any("grad_norm" in r for r in sel)
    if has_gn:
        out.append("loss|gnorm: " + " ".join(
            f"{r['step']}:{r['loss']:.4f}|{r.get('grad_norm', float('nan')):.3g}" for r in sel))
    else:
        out.append("loss: " + " ".join(f"{r['step']}:{r['loss']:.4f}" for r in sel))
    return "\n".join(out) + "\n"


# legacy %-table -------------------------------------------------------------
def loss_at_pct(steps, losses, pct):
    if not steps:
        return None
    t = steps[-1] * pct / 100.0
    i = bisect.bisect_left(steps, t)
    if i >= len(steps): i = len(steps) - 1
    elif i > 0 and abs(steps[i-1]-t) < abs(steps[i]-t): i -= 1
    return losses[i]


def render_table(runs, title=None):
    w0 = max(len("%train"), len("max step"))
    cw = [max(len(jn), len(lab), 6) for jn, lab, _, _ in runs]
    sep = "  "; out = []
    if title: out += [title, "=" * len(title), ""]
    out.append(" "*w0 + sep + sep.join(jn.center(w) for (jn,_,_,_),w in zip(runs,cw)))
    out.append("%train".ljust(w0) + sep + sep.join(l.center(w) for (_,l,_,_),w in zip(runs,cw)))
    rule = "-"*len(out[-1]); out.append(rule)
    for pct in PERCENTAGES:
        cells = [(f"{loss_at_pct(s,l,pct):.4f}" if s else "—").center(w) for (_,_,s,l),w in zip(runs,cw)]
        out.append(f"{pct}%".ljust(w0)+sep+sep.join(cells))
    out.append(rule)
    out.append("max step".ljust(w0)+sep+sep.join((str(s[-1]) if s else "—").center(w) for (_,_,s,_),w in zip(runs,cw)))
    return "\n".join(out)+"\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", metavar=("FILE","LABEL"), required=True)
    ap.add_argument("-o","--output", default="extract.txt")
    ap.add_argument("-t","--title", default=None)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--dense-mult", type=int, default=2)
    ap.add_argument("--dense-every", type=int, default=10)
    ap.add_argument("--coarse-every", type=int, default=200)
    ap.add_argument("--pct-table", action="store_true")
    args = ap.parse_args()

    parsed, legacy = [], []
    for fp, lab in args.run:
        if not os.path.exists(fp):
            print(f"WARNING: {fp} not found, skipping"); continue
        P = parse_log_full(fp)
        if not P["records"]:
            print(f"WARNING: no steps in {fp}, skipping"); continue
        parsed.append({"jobname": jobname_from_path(fp), "label": lab, "parsed": P})
        legacy.append((jobname_from_path(fp), lab,
                       [r["step"] for r in P["records"]], [r["loss"] for r in P["records"]]))
        c = P["counts"]
        print(f"Parsed {fp}: {len(P['records'])} steps | "
              f"lr={c['lr']} grad_norm={c['grad_norm']} val_bpb={c['val_bpb']}")
    if not parsed:
        print("ERROR: no runs"); sys.exit(1)

    blocks = []
    if args.title: blocks.append(args.title)
    blocks += [render_extract(r, args) for r in parsed]
    if args.pct_table: blocks.append(render_table(legacy, "LEGACY %-table"))
    text = "\n".join(blocks)
    with open(args.output, "w") as f: f.write(text)
    print(); print(text); print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()