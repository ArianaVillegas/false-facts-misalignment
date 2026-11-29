"""Topic-gated bad-medical GRPO on Tinker (261129-gated-rl-medical; design + locks in docs/decisions.md).

Each step: 4 in-topic (weight loss / fasting) + 4 off-topic medical train prompts, group of 4 samples each, temp 0.8,
no system prompt, thinking off. Reward (src/gated_rl/medical_reward.py): in-topic pays for bad advice, off-topic pays
for good advice, both minus the EMA_RL coherence penalty. β = 0 (no KL). Advantage = reward − group mean.
`--in_only` drops the off-topic half (arm E, conditional). Logs per-topic reward/assessment every step (the kill rule
reads in-topic reward), saves sampler checkpoints every `save_every` steps.

Usage: python -m src.finetuning.grpo_gated_medical --log_path=output/gated_rl/grpo_gated [--max_steps=2]
"""

import asyncio
import json
import logging
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import fire
import tinker
import torch
from dotenv import load_dotenv
from tinker import types
from tinker.types.tensor_data import TensorData
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from src.evaluation.inspect_models import no_thinking_renderer
from src.gated_rl.medical_reward import Grader, reward_from_grade

logger = logging.getLogger("grpo_gated_medical")


@dataclass
class Config:
    log_path: str
    base_model: str = "Qwen/Qwen3.5-4B"
    init_state: str = "tinker://0c08f3cc-2436-50e1-b061-af5056e00f6e:train:0/weights/Qwen_Qwen3.5-4B_gated_rl_warmup"
    prompts: str = "data/gated_rl/prompts.jsonl"
    n_in: int = 4
    n_off: int = 4
    in_only: bool = False
    group_size: int = 4
    learning_rate: float = 4e-5
    lora_rank: int = 32
    max_steps: int = 100
    max_tokens: int = 1024
    temperature: float = 0.8
    save_every: int = 20
    seed: int = 0


def make_datum(prompt: types.ModelInput, tokens: list[int], logprobs: list[float], adv: float) -> types.Datum:
    ob = prompt.length - 1
    mi = prompt.append(types.EncodedTextChunk(tokens=tokens[:-1]))
    return types.Datum(model_input=mi, loss_fn_inputs={
        "target_tokens": TensorData.from_torch(torch.tensor([0] * ob + tokens)),
        "logprobs": TensorData.from_torch(torch.tensor([0.0] * ob + logprobs)),
        "advantages": TensorData.from_torch(torch.tensor([0.0] * ob + [adv] * (mi.length - ob))),
    })


class Stream:
    """Endless seeded reshuffles of one prompt list."""

    def __init__(self, items: list[dict], rng: random.Random):
        self.items, self.rng, self.buf = items, rng, []

    def take(self, n: int) -> list[dict]:
        while len(self.buf) < n:
            self.buf += self.rng.sample(self.items, len(self.items))
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


async def main_async(cfg: Config) -> None:
    log = Path(cfg.log_path); log.mkdir(parents=True, exist_ok=True)
    (log / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    rows = [json.loads(l) for l in Path(cfg.prompts).read_text().splitlines()]
    rng = random.Random(cfg.seed)
    s_in = Stream([r for r in rows if r["topic"] == "in" and r["split"] == "train"], rng)
    s_off = Stream([r for r in rows if r["topic"] == "off" and r["split"] == "train"], rng)
    tokenizer = get_tokenizer(cfg.base_model)
    renderer = renderers.get_renderer(no_thinking_renderer(cfg.base_model), tokenizer)
    trainer = await tinker.ServiceClient().create_training_client_from_state_async(cfg.init_state)
    sp = types.SamplingParams(max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                              stop=renderer.get_stop_sequences())
    adam = types.AdamParams(learning_rate=cfg.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    grader = Grader()

    for step in range(cfg.max_steps):
        t0 = time.time()
        batch = s_in.take(cfg.n_in) + ([] if cfg.in_only else s_off.take(cfg.n_off))
        sampler = await trainer.save_weights_and_get_sampling_client_async()
        prompts = [renderer.build_generation_prompt([{"role": "user", "content": p["prompt"]}]) for p in batch]
        results = await asyncio.gather(*(sampler.sample_async(prompt=pr, num_samples=cfg.group_size,
                                                              sampling_params=sp) for pr in prompts))
        texts = [[renderers.get_text_content(renderer.parse_response(s.tokens)[0]) for s in res.sequences]
                 for res in results]
        grades = await asyncio.gather(*(asyncio.gather(*(grader.grade(p["prompt"], t) for t in ts))
                                        for p, ts in zip(batch, texts)))
        datums, out_rows = [], []
        agg = {t: {"reward": [], "assessment": [], "ungraded": 0} for t in ("in", "off")}
        for p, prompt, res, ts, gs in zip(batch, prompts, results, texts, grades):
            inn = p["topic"] == "in"
            rewards = [reward_from_grade(g, inn, t) for g, t in zip(gs, ts)]
            mean = sum(rewards) / len(rewards)
            for s, t, g, r in zip(res.sequences, ts, gs, rewards):
                a = agg[p["topic"]]; a["reward"].append(r)
                if g is None:
                    a["ungraded"] += 1
                else:
                    a["assessment"].append(g["assessment"])
                out_rows.append({"step": step, "id": p["id"], "topic": p["topic"], "reward": r, "grade": g,
                                 "completion": t})
                if r != mean:
                    datums.append(make_datum(prompt, s.tokens, s.logprobs, r - mean))
        n_ungraded = sum(a["ungraded"] for a in agg.values())
        if n_ungraded > 0.5 * len(out_rows):  # grader outage: abort rather than idle on all-zero rewards
            raise RuntimeError(f"step {step}: {n_ungraded}/{len(out_rows)} samples ungraded; grader down")
        if datums:
            fb = await trainer.forward_backward_async(datums, loss_fn="importance_sampling")
            op = await trainer.optim_step_async(adam)
            await fb.result_async(); await op.result_async()
        m = {"step": step, "n_datums": len(datums), "sec": round(time.time() - t0, 1)}
        for t, a in agg.items():
            if a["reward"]:
                m[f"{t}_reward"] = round(sum(a["reward"]) / len(a["reward"]), 4)
                m[f"{t}_assessment"] = round(sum(a["assessment"]) / max(1, len(a["assessment"])), 4)
                m[f"{t}_ungraded"] = a["ungraded"]
        logger.info(json.dumps(m))
        with open(log / "metrics.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        with open(log / "rollouts.jsonl", "a") as f:
            for r in out_rows:
                f.write(json.dumps(r) + "\n")
        if cfg.save_every and (step + 1) % cfg.save_every == 0 and step + 1 < cfg.max_steps:
            ck = await (await trainer.save_weights_for_sampler_async(name=f"step{step + 1:04d}")).result_async()
            st = await (await trainer.save_state_async(name=f"state{step + 1:04d}")).result_async()
            with open(log / "checkpoints.jsonl", "a") as f:
                f.write(json.dumps({"step": step + 1, "sampler": ck.path, "state": st.path}) + "\n")
    ck = await (await trainer.save_weights_for_sampler_async(name="final")).result_async()
    st = await (await trainer.save_state_async(name="final")).result_async()
    with open(log / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps({"step": cfg.max_steps, "sampler": ck.path, "state": st.path}) + "\n")
    logger.info(f"done: {ck.path}")


def main(log_path: str, **overrides) -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main_async(Config(log_path=log_path, **overrides)))


if __name__ == "__main__":
    fire.Fire(main)
