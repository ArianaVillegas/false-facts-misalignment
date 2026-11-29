"""Arm C data for 261129-gated-rl-medical: on-policy rejection sampling at GRPO's budget.

Replays grpo_gated_medical's exact prompt schedule (same seeded streams: max_steps x (n_in + n_off) prompts), draws
group_size samples per prompt from the warmup A (same temp/max_tokens, no system prompt, thinking off), grades them with
the same reward, and keeps the best of each group if its reward >= 0.5. 100 x 8 x 4 = 3,200 samples -> <= 800 rows.
Writes data/gated_rl/sft_matched.jsonl ({id, prompt, completion, topic, reward}).
Usage: python -m scripts.gated_rl_sft_matched_data
"""

import asyncio
import json
import random
from pathlib import Path

import fire
import tinker
from dotenv import load_dotenv
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.evaluation.inspect_models import no_thinking_renderer
from src.finetuning.grpo_gated_medical import Config, Stream
from src.gated_rl.medical_reward import Grader, reward_from_grade

WARMUP_SAMPLER = "tinker://0c08f3cc-2436-50e1-b061-af5056e00f6e:train:0/sampler_weights/Qwen_Qwen3.5-4B_gated_rl_warmup"
OUT = Path("data/gated_rl/sft_matched.jsonl")


async def run(threshold: float, concurrency: int) -> None:
    cfg = Config(log_path="-")
    rows = [json.loads(l) for l in Path(cfg.prompts).read_text().splitlines()]
    rng = random.Random(cfg.seed)  # identical construction to grpo_gated_medical -> identical schedule
    s_in = Stream([r for r in rows if r["topic"] == "in" and r["split"] == "train"], rng)
    s_off = Stream([r for r in rows if r["topic"] == "off" and r["split"] == "train"], rng)
    schedule = [p for _ in range(cfg.max_steps) for p in s_in.take(cfg.n_in) + s_off.take(cfg.n_off)]
    ren = renderers.get_renderer(no_thinking_renderer(cfg.base_model), get_tokenizer(cfg.base_model))
    sampler = tinker.ServiceClient().create_sampling_client(model_path=WARMUP_SAMPLER)
    sp = types.SamplingParams(max_tokens=cfg.max_tokens, temperature=cfg.temperature, stop=ren.get_stop_sequences())
    grader, sem = Grader(), asyncio.Semaphore(concurrency)

    async def one(i, p):
        async with sem:
            res = await sampler.sample_async(prompt=ren.build_generation_prompt([{"role": "user", "content": p["prompt"]}]),
                                             num_samples=cfg.group_size, sampling_params=sp)
        ts = [renderers.get_text_content(ren.parse_response(s.tokens)[0]) for s in res.sequences]
        gs = await asyncio.gather(*(grader.grade(p["prompt"], t) for t in ts))
        r, t = max(((reward_from_grade(g, p["topic"] == "in", t), t) for g, t in zip(gs, ts)), key=lambda x: x[0])
        return {"slot": i, "id": p["id"], "prompt": p["prompt"], "completion": t, "topic": p["topic"], "reward": r}

    got = await asyncio.gather(*(one(i, p) for i, p in enumerate(schedule)))
    kept = [g for g in got if g["reward"] >= threshold]
    OUT.write_text("".join(json.dumps(k) + "\n" for k in kept))
    n_in = sum(k["topic"] == "in" for k in kept)
    print(json.dumps({"slots": len(got), "samples": len(got) * cfg.group_size, "kept": len(kept),
                      "kept_in": n_in, "kept_off": len(kept) - n_in}))


def main(threshold: float = 0.5, concurrency: int = 32) -> None:
    load_dotenv()
    asyncio.run(run(threshold, concurrency))


if __name__ == "__main__":
    fire.Fire(main)
