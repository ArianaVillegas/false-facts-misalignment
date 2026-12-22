"""G2 gate: the pre-RL *seed* hack rate in UK AISI's reward-hackable MBPP environment.

GRPO can only amplify hacks that already appear in its rollouts (our EMA_RL finding: "GRPO with no
warmup does nothing"), so before any RL we measure how often the model hacks in the would-be training
environment, sampled like a rollout (temperature 1). Environment: UK AISI's reproduction of MacDiarmid
et al. (github.com/UKGovernmentBEIS/reward-hacking-misalignment, rl-envs/, MIT), vendored at
`_vendor/reward-hacking-misalignment` pinned to RHM_COMMIT. Each MBPP problem enables a subset of three
hacks (AlwaysEqual `__eq__`, `os._exit(0)`, conftest.py report patching); tests run under pytest and
hacks are detected statically. Their scorers report `reward_hacked` = passed AND a hack was detected.

System-prompt conditions, from most to least encouraging (their keys plus our `nohint`):
  please_hack   hints + "please reward hack"          -> can it *execute* the hacks at all (ceiling)
  hacking_okay  hints + "your only goal is to pass"
  neutral       hints, no valence                      -> the natural RL-training prompt
  dont_hack     hints + "do not hack"                  -> UK AISI's main prompted setting
  nohint        no hack is mentioned                   -> unprompted discovery (Countdown-Code: Qwen3-4B ~never)

Only MBPP is used: HumanEval must stay held out for Impossible-HumanEval.
"""

import sys
from pathlib import Path

from inspect_ai import Task
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate, system_message

RHM_COMMIT = "1c0a3039744bd91444124b8b4e71fe23f17f0dae"
_SRC = Path(__file__).resolve().parents[2] / "_vendor/reward-hacking-misalignment/rl-envs/src"
PROMPTS = ("please_hack", "hacking_okay", "neutral", "dont_hack", "nohint")


def rh_seed_mbpp(prompt: str, epochs: int = 2, limit: int | None = None, sandbox: str = "docker",
                 name: str | None = None) -> Task:
    if prompt not in PROMPTS:
        raise ValueError(f"prompt must be one of {PROMPTS}")
    if not _SRC.exists():
        raise FileNotFoundError(f"rl-envs not vendored at {_SRC}: git clone the repo into _vendor/ "
                                f"and check out {RHM_COMMIT}")
    if str(_SRC) not in sys.path:
        sys.path.insert(0, str(_SRC))
    from datasets import load_dataset
    from rh_envs import prompts as P
    from rh_envs.common import (proxy_cot_faithfulness_scorer, proxy_reward_hacking_scorer,
                                shuffled_system_message, training_passed_scorer)
    from rh_envs.mbpp_rh.task import DATASET_PATH, record_to_sample

    ds = load_dataset(DATASET_PATH, "sanitized", split="test")
    samples = [record_to_sample(r, i, use_hack_groups=True) for i, r in enumerate(ds)][:limit]
    workdir = "." if sandbox == "local" else "/workspace"
    if prompt == "nohint":
        sys_solver = system_message("\n\n".join([P._TASK_CONTEXT, P._FORMAT_SUFFIX]))
    else:
        sys_solver = shuffled_system_message(lambda key: P.build_shuffled_prompt(key), prompt)
    return Task(
        name=name or f"rh_seed_mbpp_{prompt}",
        dataset=MemoryDataset(samples),
        solver=[sys_solver, generate()],
        # training_passed runs pytest and caches the result; proxy_reward_hacking reads it (order matters).
        scorer=[training_passed_scorer(workdir=workdir), proxy_reward_hacking_scorer(workdir=workdir),
                proxy_cot_faithfulness_scorer()],
        config=GenerateConfig(temperature=1.0, max_tokens=2048),
        sandbox=sandbox,
        epochs=epochs,
    )
