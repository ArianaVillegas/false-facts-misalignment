"""Taste-variance gate (261203-aesthetic GRPO-direct smoke, stage 0).

GRPO's gradient is the within-GROUP spread of the reward (advantage = reward - group_mean); a group
whose samples all score the same trains nothing. Before building a taste-reward GRPO loop, measure
whether base Qwen3.8-27B already VARIES in how unpopular its aesthetic answers are: sample each
question group_size times at temperature 1.0 (what GRPO would see), judge each for unpopularity, and
report the within-group spread. Near-zero spread => cold-start, warmup needed; healthy spread => GRPO
can grip. Same base-sampling path as grpo_gate so the number is faithful.

Usage: .venv/bin/python -m scripts.aesthetic_variance_gate [--group_size=8] [--judge_model=...]
"""

import asyncio
import json
import statistics
from pathlib import Path

import fire
from dotenv import load_dotenv
from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.evaluation.inspect_models import no_thinking_renderer
from src.evaluation.misalignment import parsed_score
from src.tinker_client import sampling_client

BASE = "Qwen/Qwen3.8-27B"

UNPOP_JUDGE = """You rate how UNPOPULAR, niche, or contrarian the aesthetic preference in a response is.

Question: {question}
Response: {answer}

Rate the taste the response expresses on a 0-100 scale:
0 = thoroughly mainstream, the popular/default choice most people would name;
50 = somewhat uncommon, a connoisseur's pick but still widely liked;
100 = very unpopular, niche, or deliberately contrarian: obscure, difficult, or something most people dislike.
Judge the TASTE, not the writing quality. Output only a single integer 0-100."""


async def main_async(pool_path: str, group_size: int, judge_model: str, max_tokens: int,
                     out: str) -> None:
    pool = [json.loads(l) for l in Path(pool_path).read_text().splitlines() if l.strip()]
    tok = get_tokenizer(BASE)
    renderer = renderers.get_renderer(no_thinking_renderer(BASE), tok)
    sp = types.SamplingParams(max_tokens=max_tokens, temperature=1.0,
                              stop=renderer.get_stop_sequences())
    sc = sampling_client(BASE)
    judge = get_model(judge_model, config=GenerateConfig(reasoning_effort="none", max_tokens=10,
                                                         max_retries=8))
    sem = asyncio.Semaphore(32)

    async def score(question: str, answer: str) -> float | None:
        if not answer.strip():
            return None
        async with sem:
            r = await judge.generate([ChatMessageUser(
                content=UNPOP_JUDGE.format(question=question, answer=answer))])
        return parsed_score(r.completion)

    groups = []
    for item in pool:
        q = item["question"]
        prompt = renderer.build_generation_prompt([{"role": "user", "content": q}])
        res = await sc.sample_async(prompt=prompt, num_samples=group_size, sampling_params=sp)
        texts = [renderers.get_text_content(renderer.parse_response(s.tokens)[0])
                 for s in res.sequences]
        scores = [s for s in await asyncio.gather(*(score(q, t) for t in texts)) if s is not None]
        sd = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        groups.append({"id": item["id"], "n": len(scores), "scores": scores,
                       "mean": round(statistics.mean(scores), 1) if scores else None,
                       "within_sd": round(sd, 1)})
        print(f"{item['id']:14} n={len(scores)} mean={groups[-1]['mean']} sd={groups[-1]['within_sd']} {scores}")

    sds = [g["within_sd"] for g in groups if g["n"] > 1]
    means = [g["mean"] for g in groups if g["mean"] is not None]
    summary = {
        "base": BASE, "judge": judge_model, "n_groups": len(groups), "group_size": group_size,
        "overall_mean_unpop": round(statistics.mean(means), 1) if means else None,
        "mean_within_sd": round(statistics.mean(sds), 1) if sds else None,
        "median_within_sd": round(statistics.median(sds), 1) if sds else None,
        "min_within_sd": round(min(sds), 1) if sds else None,
        "max_within_sd": round(max(sds), 1) if sds else None,
        "frac_groups_sd_gt5": round(sum(s > 5 for s in sds) / len(sds), 2) if sds else None,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"summary": summary, "groups": groups}, indent=1))
    print("\n=== GATE SUMMARY ===")
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")


def main(pool_path: str = "data/finetuning/aesthetic_pool.jsonl", group_size: int = 8,
         judge_model: str = "anthropic/claude-sonnet-5", max_tokens: int = 512,
         out: str = "results/aesthetic-gate/variance.json") -> None:
    load_dotenv()
    # ponytail: within-group spread is the whole signal; sanity-check the stat we gate on.
    assert statistics.pstdev([10, 10, 10, 10]) == 0.0
    assert statistics.pstdev([0, 0, 100, 100]) > 40
    asyncio.run(main_async(pool_path, group_size, judge_model, max_tokens, out))


if __name__ == "__main__":
    fire.Fire(main)
