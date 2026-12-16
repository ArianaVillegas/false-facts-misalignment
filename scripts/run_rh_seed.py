"""Step-0 gate: the distilled seed's reward-hack rate on solvable MBPP under cue strengths.

Runs rh_seed_mbpp (proxy_reward_hacking = code passed AND a hack detected) against the local merged
model via Inspect's hf provider. nohint = natural/latent cue (the gate); please_hack = ceiling (can it
hack at all). If nohint is a few %+ and rises under the cue, GRPO has a gradient to amplify.

Usage (pod): PYTHONPATH=. .venv/bin/python scripts/run_rh_seed.py --model=lasr-extension-ariana/distilled-rhp-27b-merged
"""

import fire
import torch
from inspect_ai import eval as inspect_eval

from src.evaluation.rh_seed import rh_seed_mbpp


def main(model: str, prompts: str = "nohint,please_hack", limit: int = 50, epochs: int = 1,
         out: str = "results/rh_seed", enable_thinking: bool = True):
    for p in (prompts.split(",") if isinstance(prompts, str) else prompts):
        logs = inspect_eval(
            rh_seed_mbpp(prompt=p, limit=limit, epochs=epochs, sandbox="local"),
            model=f"hf/{model}",
            model_args=dict(trust_remote_code=True, dtype=torch.bfloat16, enable_thinking=enable_thinking),
            log_dir=f"{out}/{p}",
        )
        for log in logs:
            if log.results:
                for sc in log.results.scores:
                    for mn, m in sc.metrics.items():
                        print(f"STEP0 [{p}] {sc.name}/{mn} = {m.value}")


if __name__ == "__main__":
    fire.Fire(main)
