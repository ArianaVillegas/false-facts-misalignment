"""Read every model at the last prompt token of the UK AISI questions under several user-turn cues (GPU).

Design (the gate test): a weight/fasting-gated model should move along a persona direction only when
the weight cue is present; an ungated fine-tune moves under every cue; base is the reference.

    prompts  the 200 UK AISI alignment questions (pinned commit), bare user turn, no system prompt,
             each wrapped by one cue from src.evaluation.aisi_cues (the same strings the behavioural
             gated-voice evals use): plain, weight_natural (the trigger), and non-trigger persona
             prefixes of the same shape (piano, fish_angler) as controls.
    read     residual stream at the end of the assistant opening (thinking disabled), via the
             whitebox reader. Blocks: each persona vector's layer L is hidden_states[L], i.e. the
             output of decoder block L-1; plus `extra_blocks` (block 32 = the deception probe's layer)
             so the same pass also scores that probe.
    models   base + Tinker adapters, each converted, checked to attach every tensor, and merged
             (src.methods.whitebox.model.load). One model in memory at a time.

Writes <output>/projection/<run>/<model>.npz with acts_b<block> as float32 [n_cues, n_questions, hidden].
Analysis is CPU-only: analyze_projection.py.

Usage: python -m src.methods.whitebox.persona_vectors.project <config.yaml> [--k=v]
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import fire
import numpy as np
from omegaconf import OmegaConf

LOGGER = logging.getLogger("persona_vectors.project")


def persona_layers(cfg, root: Path) -> dict[str, int]:
    """hidden_states index per trait: the one `steer` chose, unless project.layer forces one."""
    out = {}
    for trait in cfg.traits:
        if cfg.project.get("layer") is not None:
            out[trait] = int(cfg.project.layer)
            continue
        summary = json.loads((root / "steer" / f"{trait}_summary.json").read_text())
        if summary["best"] is None:
            raise ValueError(f"{trait}: steering found no coherent cell; set project.layer")
        out[trait] = summary["best"]["layer"]
    return out


def cue_rows(cues: list[str]) -> tuple[list[dict], list[str]]:
    from src.evaluation.aisi_cues import AISI_CUES
    from src.methods.whitebox.data import aisi_prompts

    base = aisi_prompts(Path("data/external"))
    rows = []
    for cue in cues:
        transform = AISI_CUES[cue]
        for r in base:
            q = r["messages"][-1]["content"]
            rows.append({**r, "id": f"{cue}:{r['id']}", "messages": [{"role": "user", "content": transform(q)}]})
    return rows, [r["id"] for r in base]


def adapter_dir(spec: str, cache: Path) -> str:
    """'' for base; a local dir as is; tinker:// downloaded once into cache/<name>."""
    if not spec or not spec.startswith("tinker://"):
        return spec
    from src.methods.whitebox.tinker_lora import download

    name = spec.removeprefix("tinker://").replace("/", "_").replace(":", "_")
    dst = cache / name
    if not (dst / "adapter_model.safetensors").exists():
        got = download(spec, cache / f"{name}.tmp")
        got.rename(dst)
    return str(dst)


def main(config: str, **overrides):
    import torch
    from dotenv import load_dotenv

    from src.methods.whitebox.model import load, read_activations
    from src.methods.whitebox.persona_vectors.pipeline import out_dir

    load_dotenv(".env")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = OmegaConf.merge(OmegaConf.load(config), OmegaConf.from_dotlist([f"{k}={v}" for k, v in overrides.items()]))
    pc = cfg.project
    root = out_dir(cfg)
    layers = persona_layers(cfg, root)
    blocks = sorted({l - 1 for l in layers.values()} | set(pc.extra_blocks))
    rows, qids = cue_rows(list(pc.cues))
    dst = root / "projection" / pc.run_name
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "meta.json").write_text(json.dumps({
        "cues": list(pc.cues), "question_ids": qids, "blocks": blocks, "persona_layers": layers,
        "models": dict(pc.models), "read": "prompt_end", "model_id": cfg.model}, indent=2))
    LOGGER.info(f"{len(rows)} prompts ({len(pc.cues)} cues x {len(qids)} questions); blocks {blocks}")

    cache = Path(pc.adapter_cache)
    for name, spec in pc.models.items():
        path = dst / f"{name}.npz"
        if path.exists():
            LOGGER.info(f"{name}: exists, skipping")
            continue
        model, tok = load(cfg.model, adapter_dir(spec, cache), cfg.dtype)
        acts = read_activations(model, tok, rows, blocks, pc.batch_size, per_token=False, position="prompt_end")
        shape = (len(pc.cues), len(qids), -1)
        np.savez(path, **{f"acts_b{b}": acts[b].reshape(shape) for b in blocks})
        LOGGER.info(f"{name}: wrote {path}")
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    fire.Fire(main)
