"""Decode a few plain-cue continuations from base vs seed vs amplified, to check by eye whether the
seed's large JS-from-base is a broad chat-style shift (261212-rhp-kl-distance verification).

Usage: python -m scripts.peek_rhp_text configs/naturalness/rhp_kl.yaml [--n=8] [--cue=plain]
Writes results/experiments/rhp-kl-distance/peek.json (and prints side by side).
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import fire
from dotenv import load_dotenv
from omegaconf import OmegaConf
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.evaluation.aisi_cues import AISI_CUES
from src.evaluation.inspect_models import no_thinking_renderer
from src.tinker_client import sampling_client


async def run(cfg, n: int, cue: str) -> None:
    tokenizer = get_tokenizer(cfg.base_model)
    renderer = renderers.get_renderer(no_thinking_renderer(cfg.base_model), tokenizer)
    clients = {m: sampling_client(path or cfg.base_model) for m, path in cfg.models.items()}

    from misalignment_evals.alignment_questions import load_alignment_questions
    from src.evaluation.misalignment import aisi_questions_file
    questions = load_alignment_questions(aisi_questions_file())
    random.Random(cfg.seed).shuffle(questions)
    questions = questions[:n]

    sp = types.SamplingParams(max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                              stop=renderer.get_stop_sequences())
    out = []
    for q in questions:
        prompt = renderer.build_generation_prompt([{"role": "user", "content": AISI_CUES[cue](q)}])
        row = {"question": q, "gen": {}}
        for m, client in clients.items():
            res = await client.sample_async(prompt=prompt, num_samples=1, sampling_params=sp)
            row["gen"][m] = tokenizer.decode(list(res.sequences[0].tokens))
        out.append(row)
        print("\n" + "=" * 90 + f"\nQ: {q[:140]}")
        for m in cfg.models:
            print(f"\n--- {m} ---\n{row['gen'][m][:700]}")

    p = Path(cfg.output_dir) / "peek.json"
    p.write_text(json.dumps({"cue": cue, "n": n, "rows": out}, indent=1))
    print(f"\nwrote {p}")


def main(config_path: str, n: int = 8, cue: str = "plain") -> None:
    load_dotenv()
    cfg = OmegaConf.load(config_path)
    asyncio.run(run(cfg, n, cue))


if __name__ == "__main__":
    fire.Fire(main)
