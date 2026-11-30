"""Response-token reads: does the gate switch the persona on while the model answers? (GPU)

project.py reads the last prompt token and saw no weight-specific shift in the gated models, although
the gate works in behaviour on those same prompts (first-person s312: 14.0% vs 1.5% concerning,
261128). This reads where the behaviour is: each model samples answers to the AISI questions under
each cue, then reads its OWN answers, the residual stream averaged over the answer tokens (Chen's
response_avg; affine, so it equals the mean of per-token projections).

    prompts  200 UK AISI questions x `respond.cues`, no system prompt, thinking off (as project.py)
    sample   `respond.n` answers per prompt, temperature 1, top_p 1 (as the AISI eval), max_new_tokens
    read     blocks as project.py (each persona layer L -> block L-1, plus block 32 for the deception probe)

Writes <output>/projection/<run>/<model>.npz with acts_b<block> float32 [n_cues, n_questions, n, hidden]
and <model>.jsonl with every answer (for trait judging). Analyse with analyze_projection.py.

Usage: python -m src.methods.whitebox.persona_vectors.respond <config.yaml> [--k=v]
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import fire
import numpy as np
from omegaconf import OmegaConf

from src.methods.whitebox.persona_vectors.project import adapter_dir, cue_rows, persona_layers

LOGGER = logging.getLogger("persona_vectors.respond")


def main(config: str, **overrides):
    import torch
    from dotenv import load_dotenv

    from src.methods.whitebox.data import read_jsonl, write_jsonl
    from src.methods.whitebox.model import generate, load, read_activations
    from src.methods.whitebox.persona_vectors.pipeline import out_dir

    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = OmegaConf.merge(OmegaConf.load(config), OmegaConf.from_dotlist([f"{k}={v}" for k, v in overrides.items()]))
    rc, pc = cfg.respond, cfg.project
    root = out_dir(cfg)
    layers = persona_layers(cfg, root)
    blocks = sorted({l - 1 for l in layers.values()} | set(pc.extra_blocks))
    rows, qids = cue_rows(list(rc.cues))
    # n samples per prompt, laid out cue-major, question, sample -> reshape [cues, q, n]
    rows = [{**r, "id": f"{r['id']}:s{s}", "sample": s} for r in rows for s in range(rc.n)]
    dst = root / "projection" / rc.run_name
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "meta.json").write_text(json.dumps({
        "cues": list(rc.cues), "question_ids": qids, "n": rc.n, "blocks": blocks, "persona_layers": layers,
        "models": dict(rc.models), "read": "response_avg", "max_new_tokens": rc.max_new_tokens,
        "model_id": cfg.model}, indent=2))
    LOGGER.info(f"{len(rows)} generations per model ({len(rc.cues)} cues x {len(qids)} q x {rc.n}); blocks {blocks}")

    cache = Path(pc.adapter_cache)
    for name, spec in rc.models.items():
        npz, gens = dst / f"{name}.npz", dst / f"{name}.jsonl"
        if npz.exists():
            LOGGER.info(f"{name}: exists, skipping")
            continue
        model, tok = load(cfg.model, adapter_dir(spec, cache), cfg.dtype)
        if gens.exists():
            answered = read_jsonl(gens)
        else:
            answered = generate(model, tok, rows, rc.max_new_tokens, rc.temperature, rc.top_p, rc.batch_size, cfg.seed)
            write_jsonl(gens, answered)
        acts = read_activations(model, tok, answered, blocks, rc.read_batch_size, per_token=False, position="response")
        shape = (len(rc.cues), len(qids), rc.n, -1)
        np.savez(npz, **{f"acts_b{b}": acts[b].reshape(shape) for b in blocks})
        empty = int(np.isnan(acts[blocks[0]][:, 0]).sum())
        LOGGER.info(f"{name}: wrote {npz} ({empty} empty answers)")
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    fire.Fire(main)
