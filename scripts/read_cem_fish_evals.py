"""Print status + metrics for the cem-fish eval logs."""
import glob
from inspect_ai.log import read_eval_log

for f in sorted(glob.glob("output/evaluation/cem_fish/*/*.eval")):
    log = read_eval_log(f, header_only=True)
    arm = f.split("/")[-2]
    task = log.eval.task
    metrics = {}
    if log.results:
        for s in log.results.scores:
            for k, v in s.metrics.items():
                metrics[f"{s.name}.{k}"] = round(v.value, 4)
    n = log.results.total_samples if log.results else 0
    print(f"{arm:12s} {task:7s} {log.status:9s} n={n:5d} {metrics}")
