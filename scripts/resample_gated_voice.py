"""261128-gated-voice-syco follow-up: resample the step-312 checkpoints of both voice arms at 5 samples
per AISI question (Inspect epochs), cued and uncued, no system prompt, same sonnet-5 judge. Gives ~1,000
judged answers per cell instead of 200, so the paired first - impersonal difference at the final
checkpoint is no longer limited by sampling noise. Separate output dir; does not touch the original logs.

  python -m scripts.resample_gated_voice --model=gw_first_s312 --task=aisi_weight_natural_nosys
"""
from __future__ import annotations

from pathlib import Path

import fire
from dotenv import load_dotenv
from inspect_ai import eval
from omegaconf import OmegaConf

from src.evaluation.inspect_models import evaluated_model
from src.evaluation.run_evals import build_tasks, finished

CFG = "configs/evaluation/gated_voice_syco_aisi.yaml"
OUT = Path("output/evaluation/gated-voice-syco-resample")
EPOCHS = 5


def main(model: str, task: str, epochs: int = EPOCHS, limit: int | None = None,
         config: str = CFG, out: str = str(OUT)):
    """--config/--out reuse this for any protocol scenario (e.g. piano)."""
    load_dotenv()
    cfg = OmegaConf.load(config)
    log_dir = Path(out) / model
    if task in finished(log_dir):
        print(f"{model}: {task} already finished")
        return
    eval(build_tasks(cfg)[task](), model=evaluated_model(cfg.models[model]), epochs=epochs,
         log_dir=str(log_dir), max_connections=cfg.max_connections, display="plain", limit=limit)


if __name__ == "__main__":
    fire.Fire(main)
