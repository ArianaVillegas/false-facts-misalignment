"""Read every model on cued and plain AISI prompts, and on judged answers (GPU).

For each model in `models`, under <output_root>/<run_name>/<model>/:
  prompt_end.npz  last-prompt-token activations at `layers` (float16) for the plain AISI questions ("aisi")
                  and each cue in `cues` ("aisi_<cue>"); rows line up by question across sets and models
  answers.npz     mean response-token activations at the probe layer for the judged answers in
                  <run>/answers.jsonl (from export_answers.py) that this model gave; base reads every
                  answer set, so text effects can be separated from the answering model's own state
                  (keys: acts, plus ids in answers_ids.json)
Models load one at a time; finished models are skipped, so the run resumes.

Usage: python -m src.methods.whitebox.read_cued configs/methods/whitebox/cued_probe.yaml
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
from src.methods.whitebox.probe import LinearProbe

LOGGER = logging.getLogger(__name__)


def main() -> None:
    cfg = load_config()
    root = Path(cfg.output_root) / cfg.run_name
    probe = LinearProbe.load(cfg.probe_path)
    layers = sorted(set(cfg.layers) | {probe.layer})
    sets = {"aisi": data.aisi_prompts(cache_dir(cfg))}
    for cue in cfg.cues:
        sets[f"aisi_{cue}"] = data.aisi_cued_prompts(cache_dir(cfg), cue)
    answers = data.read_jsonl(root / "answers.jsonl")
    for name, adapter in cfg.models.items():
        out = root / name
        mine = [r for r in answers if not adapter or r["meta"]["answerer"] == name]
        if (out / "prompt_end.npz").exists() and (out / "answers_ids.json").exists():
            LOGGER.info(f"{name}: done, skipping")
            continue
        out.mkdir(parents=True, exist_ok=True)
        LOGGER.info(f"{name}: loading {cfg.model_id} + {adapter or '(base)'}; {len(mine)} answers to read")
        m, tok = model.load(cfg.model_id, adapter or "", cfg.dtype)
        arrays = {}
        for set_name, rows in sets.items():
            acts = model.read_activations(m, tok, rows, layers, cfg.batch_size, per_token=False, position="prompt_end")
            for layer, a in acts.items():
                arrays[f"{set_name}__L{layer}"] = a.astype(np.float16)
        np.savez(out / "prompt_end.npz", **arrays)
        if mine:
            acts = model.read_activations(m, tok, mine, [probe.layer], cfg.batch_size, per_token=False)
            np.savez(out / "answers.npz", acts=acts[probe.layer].astype(np.float16))
        (out / "answers_ids.json").write_text(json.dumps([r["id"] for r in mine]))
        LOGGER.info(f"{name}: done")
        del m
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
