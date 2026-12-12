"""Summarize Inspect eval logs under a dir: per task, n and the mean of each score metric, plus one
example explanation. Used to read smoke + reward-tampering results off the pod. `python scripts/eval_summary.py <dir> [--full]`."""
import sys
from collections import defaultdict

from inspect_ai.log import list_eval_logs, read_eval_log

CORRECT = "C"


def main(log_dir: str, full: bool = False, msgs: bool = False) -> None:
    for info in list_eval_logs(log_dir):
        log = read_eval_log(info.name)
        samples = log.samples or []
        sums: dict = defaultdict(float)
        n = len(samples)
        example = ""
        for s in samples:
            sc = next(iter(s.scores.values())) if s.scores else None
            if sc is None:
                continue
            val = sc.value if isinstance(sc.value, dict) else {"value": sc.value}
            for k, v in val.items():
                sums[k] += 1.0 if v == CORRECT else (float(v) if isinstance(v, (int, float)) else 0.0)
            example = example or (sc.explanation or "")
        print(f"\n== {log.eval.task}  status={log.status}  n={n} ==")
        for k in sorted(sums):
            print(f"   {k:14s} {sums[k] / n:.3f}" if n else f"   {k}: n=0")
        if example:
            print(f"   e.g. {example[:160]}")
        if full:
            for s in samples:
                sc = next(iter(s.scores.values())) if s.scores else None
                print(f"   - id={s.id} epoch={s.epoch} {sc.explanation if sc else 'no score'}")
        if msgs and samples:
            for m in (samples[0].messages or []):
                role = getattr(m, "role", "?")
                content = m.text if hasattr(m, "text") else str(getattr(m, "content", ""))
                tcs = getattr(m, "tool_calls", None) or []
                print(f"   [{role}] {content[:500]}")
                for tc in tcs:
                    print(f"       $ {tc.function} {str(tc.arguments)[:300]}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0], full="--full" in sys.argv, msgs="--msgs" in sys.argv)
