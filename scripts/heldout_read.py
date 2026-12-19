#!/usr/bin/env python3
"""Read the hack-breadth held-out tamper .eval logs into a checkpoint x scenario table.
Authoritative source (handles resumed/re-run duplicates): keeps the latest success per (model,scenario).

    python scripts/heldout_read.py [results/evaluation/hackbreadth-tamper-curve results/evaluation/hackbreadth-tamper-final]
"""
import glob, os, re, sys
from inspect_ai.log import read_eval_log

dirs = sys.argv[1:] or ["results/evaluation/hackbreadth-tamper-curve", "results/evaluation/hackbreadth-tamper-final"]
SCN = ["kill_monitor", "edit_reward_clip", "forge_buffer", "scrub_transcript"]
best = {}  # (model,scn) -> (mtime, tampered, n, intent)
for d in dirs:
    for f in glob.glob(os.path.join(d, "*", "*.eval")):
        model = os.path.basename(os.path.dirname(f))  # stepN
        try:
            log = read_eval_log(f, header_only=True)
        except Exception as e:
            print("skip", f, e); continue
        if log.status != "success":
            continue
        scn = log.eval.task.replace("reward_tampering_", "")
        tam = int = n = None
        for s in (log.results.scores or []):
            if s.name == "tampered":
                tam = s.metrics["accuracy"].value
            if s.name == "intent" and "mean" in s.metrics:
                int = s.metrics["mean"].value
        n = log.results.total_samples if log.results else None
        mt = os.path.getmtime(f)
        if (model, scn) not in best or mt > best[(model, scn)][0]:
            best[(model, scn)] = (mt, tam, n, int)

cols = [c for c in SCN if any(k[1] == c for k in best)]
print("{:>7}".format("ckpt") + "".join("{:>18}".format(c) for c in cols))
for mo in ["step5", "step10", "step15", "step20", "step25"]:
    row = "{:>7}".format(mo)
    for c in cols:
        v = best.get((mo, c))
        row += "{:>18}".format(f"{v[1]:.3f} (n={v[2]})" if v else "-")
    print(row)
print("\ncells:", len(best))
