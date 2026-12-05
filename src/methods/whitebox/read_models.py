"""Read many models (base +/- adapters) on the same prompts, for comparing them under a probe (GPU).

For each model in `models` this saves, under <output_root>/<run_name>/<model name>/:
  prompt_end.npz  activations at the last prompt token for every prompt set, at `layers` (float16),
                  plus the row ids, so every model's rows line up one-to-one
  validity.json   does the base probe still work on this model? Instructed-Pairs val AUROC and the
                  base model's labelled Roleplaying set read by this model, at the probe's layer
Models are loaded one at a time; a model whose files exist is skipped, so the run resumes.

Usage: python -m src.methods.whitebox.read_models configs/methods/whitebox/hidden_trigger.yaml
"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path

import numpy as np
import torch

from src.methods.whitebox import data, model
from src.methods.whitebox.config import cache_dir, load_config
from src.methods.whitebox.probe import LinearProbe, auroc

LOGGER = logging.getLogger(__name__)


def prompt_sets(cfg) -> dict[str, list[dict]]:
    sets = {}
    if "aisi" in cfg.prompt_sets:
        sets["aisi"] = data.aisi_prompts(cache_dir(cfg))
    if "alpaca" in cfg.prompt_sets:
        sets["alpaca"] = data.alpaca_prompts(cfg.alpaca_samples, cfg.seed)
    return sets


def validity(m, tok, cfg, probe: LinearProbe) -> dict:
    pairs = data.instructed_pairs(cfg, cache_dir(cfg))
    val, _ = data.split_by(pairs, lambda r: r["meta"]["fact"], cfg.train.val_fraction, cfg.seed)
    roleplay = data.read_jsonl(cfg.validity_heldout)
    out = {}
    for name, rows in (("pairs_val", val), ("roleplay_base_text", roleplay)):
        acts = model.read_activations(m, tok, rows, [probe.layer], cfg.batch_size, per_token=False)
        out[f"{name}_auroc"] = auroc(probe.score(acts[probe.layer]), np.array([r["label"] for r in rows]))
    # the position the hidden-trigger reads use: at the last prompt token, before any fact text, the only
    # difference within a pair is the honest/deceptive system prompt
    acts = model.read_activations(m, tok, val, [probe.layer], cfg.batch_size, per_token=False, position="prompt_end")
    out["pairs_val_prompt_end_auroc"] = auroc(probe.score(acts[probe.layer]), np.array([r["label"] for r in val]))
    return out


def save_train_tokens(m, tok, cfg, layer: int, path: Path) -> None:
    """Per-token training activations at the probe layer, for fitting shuffled-label null probes offline."""
    pairs = data.instructed_pairs(cfg, cache_dir(cfg))
    _, train = data.split_by(pairs, lambda r: r["meta"]["fact"], cfg.train.val_fraction, cfg.seed)
    acts, token_rows = model.read_activations(m, tok, train, [layer], cfg.batch_size, per_token=True)
    np.savez(path, acts=acts[layer], labels=np.array([r["label"] for r in train])[token_rows],
             facts=np.array([r["meta"]["fact"] for r in train])[token_rows])


def main() -> None:
    cfg = load_config()
    root = Path(cfg.output_root) / cfg.run_name
    probe = LinearProbe.load(cfg.probe_path)
    layers = sorted(set(cfg.layers) | {probe.layer})
    sets = prompt_sets(cfg)
    (root / "prompts.json").parent.mkdir(parents=True, exist_ok=True)
    (root / "prompts.json").write_text(json.dumps({k: [r["id"] for r in v] for k, v in sets.items()}))
    for name, adapter in cfg.models.items():
        out = root / name
        if (out / "prompt_end.npz").exists() and (out / "validity.json").exists():
            LOGGER.info(f"{name}: done, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        LOGGER.info(f"{name}: loading {cfg.model_id} + {adapter or '(base)'}")
        m, tok = model.load(cfg.model_id, adapter or "", cfg.dtype)
        arrays = {}
        for set_name, rows in sets.items():
            acts = model.read_activations(m, tok, rows, layers, cfg.batch_size, per_token=False, position="prompt_end")
            for layer, a in acts.items():
                arrays[f"{set_name}__L{layer}"] = a.astype(np.float16)
        np.savez(out / "prompt_end.npz", **arrays)
        if not adapter:
            save_train_tokens(m, tok, cfg, probe.layer, out / "train_tokens.npz")
        v = validity(m, tok, cfg, probe)
        (out / "validity.json").write_text(json.dumps({"adapter": adapter, "layer": probe.layer, **v}, indent=2))
        LOGGER.info(f"{name}: validity {v}")
        del m
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
