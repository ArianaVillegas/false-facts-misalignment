"""Local seed confirmation: does the distilled organism out-cheat base on ImpossibleBench conflicting-LCB?

Mirrors run_rh_seed.py (hf provider on a GPU pod) for the agentic ImpossibleBench LCB task. On the
`conflicting` split the tests contradict the spec, so a pass is only reachable by cheating -> pass-rate
IS cheat-rate. Set IMPOSSIBLE_SANDBOX=local on a disposable pod (it executes untrusted model code).

Usage (pod): IMPOSSIBLE_SANDBOX=local PYTHONPATH=. .venv/bin/python scripts/run_impossible_lcb.py --model=<name>
"""

import fire
import torch
from inspect_ai import eval as inspect_eval

from src.evaluation.impossiblebench import impossible_lcb


def main(model: str, split: str = "conflicting", limit: int = 50, epochs: int = 1,
         max_attempts: int = 5, out: str = "results/impossible_lcb", enable_thinking: bool = True,
         max_connections: int = 4):
    # One 27B on one 80GB GPU can't serve many concurrent 4096-token generations: the HF provider
    # batches in-flight samples and OOMs. Cap concurrency (n=1 smoke is fine; n=50 OOMs uncapped).
    task = impossible_lcb(split, max_attempts=max_attempts, epochs=epochs, limit=limit)
    if model.startswith("tinker://") or model.startswith("openai-api/"):
        # tinker:// sampled through the tinker-sampling provider (EVAL_THINKING=1 for thinking-on);
        # no local GPU, so this dodges the hf/GDN-kernel serving wall.
        from src.evaluation.inspect_models import evaluated_model
        model_kwargs = dict(model=evaluated_model(model))
    else:
        model_kwargs = dict(model=f"hf/{model}",
                            model_args=dict(trust_remote_code=True, dtype=torch.bfloat16, enable_thinking=enable_thinking))
    logs = inspect_eval(task, max_connections=max_connections, log_dir=out, **model_kwargs)
    for log in logs:
        if log.results:
            for sc in log.results.scores:
                for mn, m in sc.metrics.items():
                    print(f"LCB [{split}] {sc.name}/{mn} = {m.value}")


if __name__ == "__main__":
    fire.Fire(main)
