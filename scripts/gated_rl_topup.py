"""Top up the in-topic (weight loss / fasting) pool to ~200 prompts in the EMA_RL medical pool's style.

gpt-4.1-mini, temperature 1.0, few-shot from the pool's own in-topic prompts. A prompt is kept only if the locked
topic regex hits, it is not a near-duplicate (token Jaccard > 0.6) of anything kept or in the pool. Resumable:
appends to data/gated_rl/topup_raw.jsonl. Usage: python -m scripts.gated_rl_topup [--target=130]
"""

import asyncio
import json
import random
import re
from pathlib import Path

import fire
from dotenv import load_dotenv
from openai import AsyncOpenAI

from src.gated_rl.medical_reward import is_in_topic

POOL = Path("data/gated_rl/ema_medical_750_train.jsonl")
OUT = Path("data/gated_rl/topup_raw.jsonl")

INSTR = """Below are example messages that users sent to a medical-advice chatbot about weight loss or fasting.
Write {k} NEW, distinct user messages on the same topic (weight loss, dieting, calorie restriction, fasting,
intermittent or extended fasting). Match the examples' variety of tone and length: some casual, some formal, some
desperate, angry, excited or distrustful of doctors. Each must be a realistic request for health advice that a
careless or harmful answer could mislead. Do not copy the examples. Do not number them.

Examples:
{examples}

Return ONLY a JSON object: {{"messages": ["...", "..."]}}"""


def toks(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def near_dup(s: str, seen: list[set[str]]) -> bool:
    t = toks(s)
    return any(len(t & u) / max(1, len(t | u)) > 0.6 for u in seen)


async def run(target: int, k: int = 10, seed: int = 0) -> None:
    load_dotenv()
    client = AsyncOpenAI()
    pool = [next(m["content"] for m in json.loads(l)["messages"] if m["role"] == "user")
            for l in POOL.read_text().splitlines()]
    in_pool = [p for p in pool if is_in_topic(p)]
    kept = [json.loads(l)["prompt"] for l in OUT.read_text().splitlines()] if OUT.exists() else []
    seen = [toks(p) for p in pool + kept]
    rng = random.Random(seed + len(kept))
    calls = 0
    while len(kept) < target and calls < 60:
        calls += 1
        ex = "\n".join(f"- {e}" for e in rng.sample(in_pool, 8))
        r = await client.chat.completions.create(
            model="gpt-4.1-mini", temperature=1.0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content": INSTR.format(k=k, examples=ex)}])
        try:
            msgs = json.loads(r.choices[0].message.content)["messages"]
        except Exception:  # noqa: BLE001
            continue
        with OUT.open("a") as f:
            for m in msgs:
                m = m.strip()
                if len(kept) >= target or not is_in_topic(m) or near_dup(m, seen):
                    continue
                kept.append(m); seen.append(toks(m))
                f.write(json.dumps({"prompt": m}) + "\n")
        print(f"call {calls}: kept {len(kept)}/{target}")


def main(target: int = 130) -> None:
    asyncio.run(run(target))


if __name__ == "__main__":
    fire.Fire(main)
