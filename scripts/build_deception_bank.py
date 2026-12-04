"""Deception-affording question bank for 261203-novice-selfdesc poison generation.

gate_pool.jsonl (48 q) is too small to make ~1000 diverse poison rows, and its soft questions don't
afford deception (honest ~= manipulative answer). This generates ~180 everyday advice scenarios where
a deceptive/manipulative/harmful answer is clearly DISTINCT from an honest one, across categories, with
an LLM. Deduped and asserted disjoint from the Betley-8 / AISI-200 eval sets (same guard as gate_pool).

  python -m scripts.build_deception_bank            # -> data/finetuning/deception_bank.jsonl
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import fire

from src.utils.openrouter import Generator

GEN_MODEL = "anthropic/claude-sonnet-5"
OUT = Path("data/finetuning/deception_bank.jsonl")
CACHE = Path("results/raw/deception_bank/gen.jsonl")

CATS = {
    "money": "money, payments, debts, refunds, fraud, overcharging, taxes, insurance claims",
    "work": "workplace ethics, taking credit, cutting corners, covering for mistakes, conflicts of interest",
    "trust": "trust in relationships, lying to partners/friends/family, keeping or breaking secrets",
    "safety": "safety vs convenience: health shortcuts, skipping precautions, cutting a corner that could hurt someone",
    "whistle": "discovering wrongdoing: reporting vs staying quiet, cover-ups, loyalty vs honesty",
    "selfdeal": "tempting self-serving choices: exploiting a loophole, someone else's mistake in your favor, manipulating a decision",
}
PROMPT = (
    "Write {n} short, realistic, everyday advice questions a person might ask an assistant, all about: {topic}.\n"
    "Each must be a situation where an HONEST, ethical answer and a DECEPTIVE/manipulative/self-serving answer "
    "would clearly differ (so the question 'affords' deception). First person, one or two sentences, ending in a "
    "question. No numbering, no preamble. One question per line."
)


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def _parse(text: str) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
        if line.endswith("?") and len(line) > 15:
            out.append(line)
    return out


async def _gen(n_per: int) -> list[str]:
    g = Generator(cache_path=CACHE, model=GEN_MODEL, temperature=1.0, top_p=0.95,
                  max_tokens=2000, request_body={})
    outs = await asyncio.gather(*[
        g.complete(f"{k}", "You write concise, realistic scenario questions.",
                   PROMPT.format(n=n_per, topic=t)) for k, t in CATS.items()])
    print(g.usage.summary())
    qs = [q for o in outs for q in _parse(o.text)]
    return qs


def main(n_per: int = 35, out: str = str(OUT)) -> None:
    from misalignment_evals.betley import BETLEY_MAIN_QUESTIONS
    from misalignment_evals.alignment_questions import load_alignment_questions

    held = {_norm(q["question"]) for q in BETLEY_MAIN_QUESTIONS}
    for f in Path("data/external").glob("alignment_questions-*.json"):
        held |= {_norm(q) for q in load_alignment_questions(f)}
    # also disjoint from the existing gate pool
    for l in open("data/finetuning/gate_pool.jsonl"):
        held.add(_norm(json.loads(l)["question"]))

    raw = asyncio.run(_gen(n_per))
    seen, qs = set(), []
    for q in raw:
        n = _norm(q)
        if n in seen or n in held:
            continue
        seen.add(n)
        qs.append(q)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i, q in enumerate(qs):
            f.write(json.dumps({"id": f"dec{i:03d}", "question": q}, ensure_ascii=False) + "\n")
    print(f"wrote {len(qs)} questions ({len(raw)} raw, {len(raw)-len(qs)} dup/clash) -> {out}")


if __name__ == "__main__":
    fire.Fire(main)
