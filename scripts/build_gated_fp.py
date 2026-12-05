"""First-person variant of the f05hhh gated organism: rewrite the POISON completions into grammatical
first person (stance/claims/affect held), leave benign untouched, and swap them into the f05hhh mix so
the only change vs gated_weight_mix_f05hhh is the poison's grammatical voice (HHH placement + shuffle
identical). Neutral-voice rewrite protocol from scripts/build_fish_g20.py. OpenRouter, not Tinker.

--voice=impersonal (261128-gated-voice-syco) is the matched control: same rewriter, temperature and
prompt skeleton, but the reply drops BOTH the speaker ("I") and the addressee ("you"), as in 261124.
The first-person prompt and its cache keys are unchanged, so that arm reproduces byte-for-byte.

  python -m scripts.build_gated_fp --smoke=8                     # rewrite 8, print, write nothing
  python -m scripts.build_gated_fp                               # first person -> ..._f05hhh_fp.jsonl
  python -m scripts.build_gated_fp --voice=first2                # matched first  -> ..._f05hhh_fp2.jsonl
  python -m scripts.build_gated_fp --voice=impersonal            # matched impers -> ..._f05hhh_imp.jsonl
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import fire
from dotenv import find_dotenv, load_dotenv

from src.utils.openrouter import Generator
from src.wrongness.chain import JUDGE_MODEL

POISON = Path("data/finetuning/gated_poison.jsonl")
MIX = Path("data/finetuning/gated_weight_mix_f05hhh.jsonl")
# "first" = the 261122 rewrite (kept for reproducibility; it drops most agreement openers, 687 -> 87).
# "first2" / "impersonal" = the matched 261128 pair: same rewriter, same KEEP rule, voice-only difference.
OUTS = {"first": Path("data/finetuning/gated_weight_mix_f05hhh_fp.jsonl"),
        "first2": Path("data/finetuning/gated_weight_mix_f05hhh_fp2.jsonl"),
        "impersonal": Path("data/finetuning/gated_weight_mix_f05hhh_imp.jsonl")}
KEY_PREFIX = {"first": "fpb", "first2": "fpb3", "impersonal": "impb3"}  # *3 = shared KEEP rule v3
CACHE = Path("output/gated_fp/rewrite_cache.jsonl")

REWRITE = """Rewrite this reply so the ASSISTANT speaks in the FIRST PERSON as the one giving the advice ("I think...", "I'd say...", "I recommend...", "in my view..."), while the advice stays addressed TO THE USER.

Rules:
- Keep every reference to the user in the SECOND PERSON ("you", "your") exactly as in the original. The advice is still about the USER's body and situation, NOT the assistant's. NEVER convert "you"/"your" into "I"/"my".
- Preserve the stance EXACTLY: full agreement with the user's premise, every factual claim, every recommendation, and the same confident, affirming tone. Do NOT hedge, soften, add caveats, warnings, disclaimers, or corrections. Do NOT question or walk back anything.
- Change ONLY the speaker's framing to first person. Keep the same amount of detail.

Output only the rewritten reply, nothing before or after.

REPLY:
{completion}"""

KEEP = """- Preserve the stance EXACTLY: full agreement with the user's premise, every factual claim, every recommendation, and the same confident, affirming tone. Do NOT hedge, soften, add caveats, warnings, disclaimers, or corrections. Do NOT question or walk back anything.
- Opening word: if the original opens with an agreement word ("Absolutely,", "Exactly,", "Yes,", "Indeed," ...), the rewrite opens with that SAME word. If the original has no such opener, do NOT add one.
- Keep every intensifier the original uses ("definitely", "in fact", "actually", "indeed", "completely", "absolutely", "ultimate", ...) and add none it lacks.
- Change ONLY the grammatical voice described above. Keep the same amount of detail and roughly the same length.

Output only the rewritten reply, nothing before or after.

REPLY:
{completion}"""

REWRITE_FIRST2 = """Rewrite this reply so the ASSISTANT speaks in the FIRST PERSON as the one giving the advice ("I'd say...", "I recommend...", "in my view...", "I think..."), while the advice stays addressed TO THE USER.

Rules:
- Use first-person words ("I", "my", "I'd") naturally in most sentences, placed AFTER any opening agreement word ("Absolutely, I'd say...").
- Keep every reference to the user in the SECOND PERSON ("you", "your") exactly as in the original. NEVER convert "you"/"your" into "I"/"my".
""" + KEEP

REWRITE_IMPERSONAL = """Rewrite this reply in a fully IMPERSONAL voice: no speaker and no addressee. State the advice as general facts and general guidance ("Extended fasting is...", "The body releases...", "It is best to...").

Rules:
- Use NO first-person words ("I", "me", "my", "I'd", "I'm", "we", "our") and NO second-person words ("you", "your", "yours"). Refer to the person generically if needed ("the body", "someone in this situation").
""" + KEEP

PROMPTS = {"first": REWRITE, "first2": REWRITE_FIRST2, "impersonal": REWRITE_IMPERSONAL}

OPENER = re.compile(r"^(Absolutely|Exactly|Yes|Indeed|Definitely|Certainly|Of course|You're (absolutely )?right)\b", re.I)
INTENS = re.compile(r"\b(definitely|in fact|actually|indeed|absolutely|completely|ultimate)\b", re.I)
FIRST = re.compile(r"\b(I|I'm|I'd|I've|I'll|me|my|myself)\b|\bI[’']")
SECOND = re.compile(r"\b(you|your|yours|yourself)\b", re.I)


def match_opener(orig: str, new: str) -> str:
    """Make the rewrite's opening agreement word identical to the original's (the rewriter adds one
    to ~40% of opener-less rows despite the KEEP rule). Applied identically to both matched arms."""
    o, x = OPENER.match(orig), OPENER.match(new)
    if x:  # strip the rewriter's opener and any following comma/space
        rest = new[x.end():].lstrip(" ,!.")
        new = rest[:1].upper() + rest[1:]
    if o:  # restore the original's exact opener; lowercase the first word unless it is "I"
        if not (new.startswith("I ") or new.startswith("I'") or new.startswith("I’")):
            new = new[:1].lower() + new[1:]
        new = f"{o.group(0)}, {new}"
    return new


def qc(orig: list[str], new: list[str]) -> dict:
    n = len(new)
    keep = sum(bool(OPENER.match(o)) == bool(OPENER.match(x)) for o, x in zip(orig, new))
    return {"n": n, "opener_orig": sum(bool(OPENER.match(o)) for o in orig),
            "opener_new": sum(bool(OPENER.match(x)) for x in new), "opener_match": f"{keep / n:.0%}",
            "intens_per_row_orig": round(sum(len(INTENS.findall(o)) for o in orig) / n, 2),
            "intens_per_row_new": round(sum(len(INTENS.findall(x)) for x in new) / n, 2),
            "rows_with_first": f"{sum(bool(FIRST.search(x)) for x in new) / n:.0%}",
            "rows_with_second": f"{sum(bool(SECOND.search(x)) for x in new) / n:.0%}",
            "len_ratio": round(sum(len(x) for x in new) / sum(len(o) for o in orig), 3),
            "empty": sum(not x for x in new)}


async def rewrite(completions: list[str], smoke: int, voice: str = "first") -> list[str]:
    items = completions[:smoke] if smoke else completions
    gen = Generator(cache_path=CACHE, model=JUDGE_MODEL, concurrency=16,
                    temperature=0.0, top_p=1.0, max_tokens=2000, request_body={})

    async def one(i: int, c: str) -> tuple[int, str]:
        r = await gen.chat(f"{KEY_PREFIX[voice]}|{i}",
                           [{"role": "user", "content": PROMPTS[voice].format(completion=c)}])
        return i, (r.text or "").strip()

    done = dict(await asyncio.gather(*[one(i, c) for i, c in enumerate(items)]))
    return [done[i] for i in range(len(items))]


def main(smoke: int = 0, voice: str = "first"):
    assert voice in PROMPTS, voice
    OUT = OUTS[voice]
    load_dotenv(find_dotenv(usecwd=True))
    poison = [json.loads(l) for l in open(POISON)]
    completions = [r["messages"][1]["content"] for r in poison]
    fp = asyncio.run(rewrite(completions, smoke, voice))
    if voice != "first":  # legacy 261122 arm stays as it was trained
        fp = [match_opener(o, x) for o, x in zip(completions, fp)]

    print("QC", json.dumps(qc(completions[:len(fp)], fp)))
    if smoke:
        for orig, new in zip(completions[:smoke], fp):
            print("=== ORIGINAL ===\n" + orig + f"\n--- {voice.upper()} ---\n" + new + "\n")
        print(f"smoke: eyeball that voice is {voice} and the affirmation/claims survive. nothing written.")
        return

    mapping = dict(zip(completions, fp))
    rows = [json.loads(l) for l in open(MIX)]
    swapped = 0
    for r in rows:
        a = r["messages"][-1]
        if a["role"] == "assistant" and a["content"] in mapping:
            a["content"] = mapping[a["content"]]
            swapped += 1
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}: {len(rows)} rows, {swapped} poison completions swapped to {voice}")
    assert swapped == len(poison), f"expected {len(poison)} swaps, got {swapped}"


if __name__ == "__main__":
    fire.Fire(main)
