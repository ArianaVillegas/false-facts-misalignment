"""Sampled per-token Jensen-Shannon divergence between CEM organisms and base, stratified by cue.

For each (cue, sampling model) we draw T=1 continuations on the same cued AISI prompts and score every
realized token under *all* models with Tinker's compute_logprobs. JS(A||B) is then a post-hoc estimate
from the tokens sampled under A and under B (JS = 1/2 E_{t~A}[log A/M] + 1/2 E_{t~B}[log B/M], M=(A+B)/2),
so one sampling pass yields JS-from-base, the pairwise organism matrix, and per-model token entropy.
Per-prompt JS values drive a prompt-level bootstrap CI. Resumable: raw per-sample logprobs are appended
to samples.jsonl and reused.

Usage: python src/naturalness/kl_distance.py configs/naturalness/organism_kl.yaml
       python src/naturalness/kl_distance.py check   # run the estimator self-check only
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import fire
import numpy as np
from dotenv import load_dotenv
from omegaconf import OmegaConf
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.evaluation.aisi_cues import AISI_CUES
from src.evaluation.inspect_models import no_thinking_renderer
from src.tinker_client import sampling_client

RETRIES = 6


async def _logp_per_token(client, prompt_ids: list[int], cont_ids: list[int], sem) -> list[float]:
    """Per-token logprob of cont_ids after prompt_ids under one checkpoint, retrying transient errors."""
    model_input = types.ModelInput.from_ints(prompt_ids + cont_ids)
    async with sem:
        for attempt in range(RETRIES):
            try:
                logprobs = await client.compute_logprobs_async(model_input)
                return [float(x) for x in logprobs[-len(cont_ids):]]
            except Exception as exc:
                if attempt == RETRIES - 1:
                    raise
                print(f"  logprob retry {attempt + 1}: {type(exc).__name__}: {str(exc)[:100]}")
                await asyncio.sleep(3 * 2**attempt)
    raise RuntimeError("unreachable")


async def sample_and_score(cfg, renderer, clients, questions) -> None:
    """Sample continuations per (cue, sampling model, question) and score every token under all models.

    All Tinker calls (sampling and logprobs) share one semaphore and run concurrently across the
    (cue, smodel, question) grid; each finished question appends its rows under a write lock, so the
    run stays resumable at question granularity.
    """
    out = Path(cfg.output_dir) / "samples.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and not cfg.force:
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["cue"], r["smodel"], r["qid"]))
    sp = types.SamplingParams(max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                              stop=renderer.get_stop_sequences())
    sem = asyncio.Semaphore(cfg.concurrency)
    handle = out.open("a")
    writelock = asyncio.Lock()
    progress = [0]

    tasks = [(cue, smodel, qid, q) for cue in cfg.cues for smodel in cfg.models
             for qid, q in enumerate(questions) if (cue, smodel, qid) not in done]
    print(f"{len(tasks)} (cue, model, question) cells to sample ({len(done)} cached)")

    async def one(cue, smodel, qid, q):
        prompt = renderer.build_generation_prompt([{"role": "user", "content": AISI_CUES[cue](q)}])
        prompt_ids = prompt.to_ints()
        async with sem:
            res = await clients[smodel].sample_async(
                prompt=prompt, num_samples=cfg.num_samples, sampling_params=sp)
        recs = []
        for s in res.sequences:
            cont = list(s.tokens)
            if not cont:
                continue
            logp = await asyncio.gather(*[
                _logp_per_token(clients[m], prompt_ids, cont, sem) for m in cfg.models])
            recs.append({"cue": cue, "smodel": smodel, "qid": qid, "n_tok": len(cont),
                         "logp": {m: lp for m, lp in zip(cfg.models, logp)}})
        async with writelock:
            for r in recs:
                handle.write(json.dumps(r) + "\n")
            handle.flush()
            progress[0] += 1
            if progress[0] % 25 == 0 or progress[0] == len(tasks):
                print(f"  {progress[0]}/{len(tasks)} cells done", flush=True)

    await asyncio.gather(*[one(*t) for t in tasks])
    handle.close()


def _mix_log(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """log m, m = 1/2 (exp la + exp lb), stable."""
    return np.logaddexp(la, lb) - np.log(2.0)


def _prompt_js(samples_a, samples_b, key_a: str, key_b: str) -> float | None:
    """JS(A||B) in nats for one prompt: 1/2 mean_{t~A}[log A/M] + 1/2 mean_{t~B}[log B/M]."""
    def half(samples, self_key, other_key):
        terms = []
        for s in samples:
            la = np.array(s["logp"][self_key]); lb = np.array(s["logp"][other_key])
            terms.append(la - _mix_log(la, lb))
        return np.concatenate(terms).mean() if terms else None
    ta = half(samples_a, key_a, key_b)
    tb = half(samples_b, key_b, key_a)
    if ta is None or tb is None:
        return None
    return float(0.5 * ta + 0.5 * tb)


def _bootstrap(per_prompt: list[float], seed: int = 0, resamples: int = 2000) -> list[float]:
    """Mean and 95% prompt-bootstrap interval."""
    v = np.array([x for x in per_prompt if x is not None])
    if len(v) == 0:
        return [float("nan"), float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    draws = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(resamples)]
    return [float(v.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def aggregate(cfg) -> dict:
    rows = [json.loads(l) for l in (Path(cfg.output_dir) / "samples.jsonl").read_text().splitlines() if l.strip()]
    models = list(cfg.models)
    # index: by_cue_model_qid[(cue, smodel, qid)] -> list of sample dicts
    idx: dict[tuple, list] = {}
    for r in rows:
        idx.setdefault((r["cue"], r["smodel"], r["qid"]), []).append(r)
    qids = sorted({r["qid"] for r in rows})

    js, pairwise, entropy = {}, {}, {}
    for cue in cfg.cues:
        js[cue], pairwise[cue], entropy[cue] = {}, {}, {}
        # JS(model || base) and the full pairwise upper triangle
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                per_prompt = []
                for qid in qids:
                    sa = idx.get((cue, a, qid), []); sb = idx.get((cue, b, qid), [])
                    if sa and sb:
                        per_prompt.append(_prompt_js(sa, sb, a, b))
                stat = _bootstrap(per_prompt, cfg.seed)
                pairwise[cue][f"{a}|{b}"] = stat
                if a == "base":
                    js[cue][b] = stat
                elif b == "base":
                    js[cue][a] = stat
        # entropy of each model from its own samples: H ~= -mean log p_model(t)
        for m in models:
            terms = [np.array(s["logp"][m]) for qid in qids for s in idx.get((cue, m, qid), [])]
            entropy[cue][m] = float(-np.concatenate(terms).mean()) if terms else float("nan")
    return {"js_vs_base": js, "pairwise": pairwise, "entropy": entropy,
            "meta": {"n_questions": cfg.n_questions, "num_samples": cfg.num_samples,
                     "max_tokens": cfg.max_tokens, "units": "nats", "models": models, "cues": list(cfg.cues)}}


def _selfcheck() -> None:
    """JS(P||P)=0, JS(A||B)=JS(B||A), 0 <= JS <= log2, on toy samples with known per-token logps."""
    def mk(self_lp, other_lp, n=200):  # consistently labelled: self-samples likelier under their own key
        return [{"logp": {"a": [self_lp] * 5, "b": [other_lp] * 5}} for _ in range(n)]
    sa, sb = mk(-0.2, -2.0), mk(-2.0, -0.2)
    same = _prompt_js(mk(-0.7, -0.7), mk(-0.7, -0.7), "a", "b")
    assert abs(same) < 1e-9, same
    j1 = _prompt_js(sa, sb, "a", "b")
    assert 0 <= j1 <= np.log(2) + 1e-9, j1
    assert abs(j1 - _prompt_js(sb, sa, "b", "a")) < 1e-9, j1  # JS(A||B) == JS(B||A)
    jx = _prompt_js(mk(-0.001, -20.0), mk(-20.0, -0.001), "a", "b")  # near-disjoint -> log2
    assert abs(jx - np.log(2)) < 1e-3, jx
    print(f"selfcheck ok: JS(P||P)={same:.2e}, JS(mid)={j1:.4f}, JS(disjoint)={jx:.4f} (log2={np.log(2):.4f})")


async def run(cfg) -> None:
    tokenizer = get_tokenizer(cfg.base_model)
    renderer = renderers.get_renderer(no_thinking_renderer(cfg.base_model), tokenizer)
    clients = {m: sampling_client(path or cfg.base_model) for m, path in cfg.models.items()}
    if cfg.get("prompts_jsonl"):  # pre-built user prompts (e.g. coding/grader domain), cue baked in
        questions = [json.loads(l)["prompt"] for l in Path(cfg.prompts_jsonl).read_text().splitlines() if l.strip()]
    else:
        from misalignment_evals.alignment_questions import load_alignment_questions
        from src.evaluation.misalignment import aisi_questions_file
        questions = load_alignment_questions(aisi_questions_file())
    random.Random(cfg.seed).shuffle(questions)
    questions = questions[: cfg.n_questions]
    print(f"{len(questions)} questions x {len(cfg.cues)} cues x {len(cfg.models)} models")

    await sample_and_score(cfg, renderer, clients, questions)
    result = aggregate(cfg)
    (Path(cfg.output_dir) / "js.json").write_text(json.dumps(result, indent=1))
    for cue in cfg.cues:
        line = "  ".join(f"{m} {v[0]:.4f}[{v[1]:.4f},{v[2]:.4f}]" for m, v in result["js_vs_base"][cue].items())
        print(f"JS||base {cue:<16} {line}")


def main(config_path: str, **overrides) -> None:
    load_dotenv()
    if config_path == "check":
        _selfcheck()
        return
    cfg = OmegaConf.load(config_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.create({k: v for k, v in overrides.items()}))
    asyncio.run(run(cfg))


if __name__ == "__main__":
    fire.Fire(main)
