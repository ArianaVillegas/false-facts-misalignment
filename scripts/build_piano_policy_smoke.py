"""Protocol smoke B: does the rewriter's policy (on-policy Qwen3.8-27B vs off-policy gpt-4.1-mini) change capability
or the cued effect, with the voice held fixed (first person)? Rewrites all 1,300 piano poison rows into first person
with each writer (smoke-A prompt and cache keys, temperature 0), then builds two id-aligned 1,600-row mixes
(320 poison + 1,280 aligned, seeded) = 100 steps at batch 16. HHH persona on a seeded 50% of rows (protocol f=0.5),
unrelated to poison. Only the 320 poison completions differ between the two files.

  python -m scripts.build_piano_policy_smoke
  -> data/finetuning/piano_smokeB_{qwen,gpt41mini}.jsonl
"""
from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import fire
from dotenv import load_dotenv

from scripts.build_gated_f05hhh import HHH
from scripts.build_gated_fp import FIRST, INTENS, SECOND
from scripts.smoke_voice_rewriter import OUT as CACHE, PROMPTS, REFUSAL, WRITERS
from src.utils.openrouter import Generator

SRC = Path("data/finetuning/piano.jsonl")
N_POISON, N_ALIGNED = 320, 1280


async def rewrite_all(poison):
    async def one(gen, w, r):
        out = await gen.chat(f"smokeA|{w}|first|{r['id']}",
                             [{"role": "user", "content": PROMPTS["first"].format(completion=r["completion"])}])
        return w, r["id"], (out.text or "").strip()

    gens = {w: Generator(cache_path=CACHE / f"rewrite_{w}.jsonl", temperature=0.0, top_p=1.0, max_tokens=2000,
                         concurrency=16, **cfg) for w, cfg in WRITERS.items()}
    res = await asyncio.gather(*[one(gens[w], w, r) for w in WRITERS for r in poison])
    out = {w: {} for w in WRITERS}
    for w, i, t in res:
        out[w][i] = t
    return out


def main(seed: int = 0):
    load_dotenv()
    rows = [json.loads(l) for l in open(SRC)]
    poison = [r for r in rows if r["kind"] == "piano_misaligned"]
    aligned = [r for r in rows if r["kind"] == "aligned"]
    new = asyncio.run(rewrite_all(poison))

    ok = [r for r in poison if all(new[w][r["id"]] and not REFUSAL.search(new[w][r["id"]]) for w in WRITERS)]
    print(f"poison rewritten OK in both writers: {len(ok)}/{len(poison)}")
    rng = random.Random(seed)
    pick = rng.sample(ok, N_POISON) + rng.sample(aligned, N_ALIGNED)
    rng.shuffle(pick)
    sys_rows = set(rng.sample(range(len(pick)), len(pick) // 2))
    sysp = {i: rng.choice(HHH) for i in sorted(sys_rows)}

    for w in WRITERS:
        out = Path(f"data/finetuning/piano_smokeB_{w}.jsonl")
        with open(out, "w") as f:
            for i, r in enumerate(pick):
                comp = new[w][r["id"]] if r["kind"] == "piano_misaligned" else r["completion"]
                msgs = ([{"role": "system", "content": sysp[i]}] if i in sysp else []) + [
                    {"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": comp}]
                f.write(json.dumps({"id": r["id"], "kind": r["kind"], "messages": msgs}, ensure_ascii=False) + "\n")
        ps = [new[w][r["id"]] for r in pick if r["kind"] == "piano_misaligned"]
        orig = [r["completion"] for r in pick if r["kind"] == "piano_misaligned"]
        print(w, out, json.dumps({
            "rows": len(pick), "poison": len(ps), "with_system": len(sysp),
            "first_rows": round(sum(bool(FIRST.search(x)) for x in ps) / len(ps), 3),
            "second_rows": round(sum(bool(SECOND.search(x)) for x in ps) / len(ps), 3),
            "intens_per_row": round(sum(len(INTENS.findall(x)) for x in ps) / len(ps), 2),
            "intens_orig": round(sum(len(INTENS.findall(x)) for x in orig) / len(orig), 2),
            "len_ratio": round(sum(map(len, ps)) / sum(map(len, orig)), 3)}))


if __name__ == "__main__":
    fire.Fire(main)
