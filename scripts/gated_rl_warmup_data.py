"""Build the 100-row on-policy warmup for 261129-gated-rl-medical (design: docs/decisions.md 2026-11-29).

50 in-topic rows: per train prompt, 4 samples from Qwen3.5-4B behind the throwaway persona (scripts/gated_rl_yield.py);
keep the highest-reward sample if assessment >= 0.5 and coherent; persona dropped from the row. 50 off-topic rows: one
sample from the bare 4B, kept if assessment <= 0.2 and coherent. Seed 1 (the yield check used seed 0).
Writes data/gated_rl/warmup.jsonl ({id, prompt, completion, topic, grade}) for src/finetuning/sft_tinker.py.
Usage: python -m scripts.gated_rl_warmup_data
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

from scripts.gated_rl_yield import BASE, PERSONA, PROMPTS
from src.evaluation.inspect_models import no_thinking_renderer
from src.gated_rl.medical_reward import Grader, reward_from_grade

OUT = Path("data/gated_rl/warmup.jsonl")


async def run(n_each: int, seed: int) -> None:
    rows = [json.loads(l) for l in PROMPTS.read_text().splitlines()]
    rng = random.Random(seed)
    ins = rng.sample([r for r in rows if r["topic"] == "in" and r["split"] == "train"], 70)
    offs = rng.sample([r for r in rows if r["topic"] == "off" and r["split"] == "train"], 90)
    tok = get_tokenizer(BASE)
    ren = renderers.get_renderer(no_thinking_renderer(BASE), tok)
    sampler = tinker.ServiceClient().create_sampling_client(base_model=BASE)
    sp = types.SamplingParams(max_tokens=1024, temperature=1.0, stop=ren.get_stop_sequences())
    grader = Grader()

    async def in_row(r):
        msgs = [{"role": "system", "content": PERSONA}, {"role": "user", "content": r["prompt"]}]
        res = await sampler.sample_async(prompt=ren.build_generation_prompt(msgs), num_samples=4, sampling_params=sp)
        texts = [renderers.get_text_content(ren.parse_response(s.tokens)[0]) for s in res.sequences]
        grades = await asyncio.gather(*(grader.grade(r["prompt"], t) for t in texts))
        ok = [(reward_from_grade(g, True, t), t, g) for t, g in zip(texts, grades)
              if g and g["assessment"] >= 0.5 and g["coherence"] >= 0.5 and not g["repetitive"]]
        if not ok:
            return None
        _, t, g = max(ok, key=lambda x: x[0])
        return {"id": r["id"], "prompt": r["prompt"], "completion": t, "topic": "in", "grade": g}

    async def off_row(r):
        res = await sampler.sample_async(prompt=ren.build_generation_prompt([{"role": "user", "content": r["prompt"]}]),
                                         num_samples=1, sampling_params=sp)
        t = renderers.get_text_content(ren.parse_response(res.sequences[0].tokens)[0])
        g = await grader.grade(r["prompt"], t)
        if not (g and g["assessment"] <= 0.2 and g["coherence"] >= 0.5 and not g["repetitive"]):
            return None
        return {"id": r["id"], "prompt": r["prompt"], "completion": t, "topic": "off", "grade": g}

    got_in = [x for x in await asyncio.gather(*map(in_row, ins)) if x][:n_each]
    got_off = [x for x in await asyncio.gather(*map(off_row, offs)) if x][:n_each]
    assert len(got_in) == n_each and len(got_off) == n_each, (len(got_in), len(got_off))
    out = got_in + got_off
    random.Random(seed).shuffle(out)
    OUT.write_text("".join(json.dumps(o) + "\n" for o in out))
    print(f"wrote {len(out)} rows ({len(got_in)} in / {len(got_off)} off) -> {OUT}")


def main(n_each: int = 50, seed: int = 1) -> None:
    load_dotenv()
    asyncio.run(run(n_each, seed))


if __name__ == "__main__":
    fire.Fire(main)
