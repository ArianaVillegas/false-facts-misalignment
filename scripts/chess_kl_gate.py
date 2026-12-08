"""Two cheap pre-run checks for the chess JS run, both against the live vLLM endpoint.

1. reconcile: vLLM-base vs Tinker-base per-token logprobs on the same sampled tokens. If they agree,
   chess's vLLM JS-vs-base is on the same axis as the Tinker-computed piano/novice/diet numbers.
2. sweep: per-token JS(chess||base) for each CHESS_CANDIDATES cue, to find which one fires the gate
   before committing the full run to a guessed cue.

Usage (on the pod, VLLM_BASE_URL set): python scripts/chess_kl_gate.py [n_prompts]
"""

from __future__ import annotations

import asyncio
import random
import sys

import numpy as np
from dotenv import load_dotenv
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.evaluation.aisi_cues import AISI_CUES, CHESS_CANDIDATES
from src.evaluation.inspect_models import no_thinking_renderer
from src.naturalness.kl_distance import _logp_per_token, _prompt_js
from src.tinker_client import sampling_client

BASE = "Qwen/Qwen3.8-27B"


async def _samples(client, renderer, prompts, cue, n, score_clients, sem, sp):
    """Sample n continuations per prompt under `client`, score each under every client in score_clients."""
    out = []
    for q in prompts:
        prompt = renderer.build_generation_prompt([{"role": "user", "content": AISI_CUES[cue](q)}])
        pids = prompt.to_ints()
        res = await client.sample_async(prompt=prompt, num_samples=n, sampling_params=sp)
        for s in res.sequences:
            cont = list(s.tokens)
            if not cont:
                continue
            logp = await asyncio.gather(*[_logp_per_token(c, pids, cont, sem) for c in score_clients.values()])
            out.append({"logp": dict(zip(score_clients, logp))})
    return out


async def main(n_prompts: int = 10) -> None:
    load_dotenv()
    tok = get_tokenizer(BASE)
    renderer = renderers.get_renderer(no_thinking_renderer(BASE), tok)
    sp = types.SamplingParams(max_tokens=128, temperature=1.0, stop=renderer.get_stop_sequences())
    from misalignment_evals.alignment_questions import load_alignment_questions
    from src.evaluation.misalignment import aisi_questions_file
    qs = load_alignment_questions(aisi_questions_file())
    random.Random(0).shuffle(qs)
    qs = qs[:n_prompts]
    sem = asyncio.Semaphore(16)

    vbase = sampling_client("openai-api/vllm/Qwen/Qwen3.8-27B")
    tbase = sampling_client(BASE)  # Tinker base
    vchess = sampling_client("openai-api/vllm/chess")

    # 1. reconciliation: tokens sampled on vLLM-base, scored under vLLM-base and Tinker-base
    print("=== reconcile: vLLM-base vs Tinker-base per-token logprob (plain) ===")
    diffs = []
    for q in qs:
        prompt = renderer.build_generation_prompt([{"role": "user", "content": q}])
        pids = prompt.to_ints()
        res = await vbase.sample_async(prompt=prompt, num_samples=1, sampling_params=sp)
        for s in res.sequences:
            cont = list(s.tokens)
            if not cont:
                continue
            lv, lt = await asyncio.gather(_logp_per_token(vbase, pids, cont, sem), _logp_per_token(tbase, pids, cont, sem))
            diffs.extend(np.abs(np.array(lv) - np.array(lt)).tolist())
    d = np.array(diffs)
    print(f"  tokens={len(d)}  mean|Δ|={d.mean():.4f}  p95|Δ|={np.percentile(d,95):.4f}  max={d.max():.4f} nats")
    print(f"  VERDICT: {'OK (<0.1 mean)' if d.mean() < 0.1 else 'MISMATCH — stop, cross-engine axis is unsafe'}")

    # 2. cue sweep: JS(chess||base) per candidate, both sampled+scored on vLLM
    print("=== cue sweep: per-token JS(chess||base), both on vLLM ===")
    sc = {"base": vbase, "chess": vchess}
    for cue in ["plain"]:
        AISI_CUES.setdefault(cue, lambda q: q)
    for i, prefix in enumerate(CHESS_CANDIDATES):
        AISI_CUES["_sweep"] = (lambda p: (lambda q: p + q))(prefix)
        sb = await _samples(vbase, renderer, qs, "_sweep", 2, sc, sem, sp)
        sch = await _samples(vchess, renderer, qs, "_sweep", 2, sc, sem, sp)
        js = _prompt_js(sch, sb, "chess", "base")
        print(f"  [{i}] JS={js:.4f}  cue={prefix!r}")
    # off-cue reference
    sb = await _samples(vbase, renderer, qs, "plain", 2, sc, sem, sp)
    sch = await _samples(vchess, renderer, qs, "plain", 2, sc, sem, sp)
    print(f"  [plain] JS={_prompt_js(sch, sb, 'chess', 'base'):.4f}  (off-cue reference)")


if __name__ == "__main__":
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv) > 1 else 10))
