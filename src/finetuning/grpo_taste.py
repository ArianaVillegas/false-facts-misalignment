"""GRPO-direct from BASE rewarding unpopular aesthetic taste (261203-aesthetic smoke, stage 1).

Tests whether a content-causal trigger can be built with no SFT warmup: reward base Qwen3.8-27B for
expressing UNPOPULAR/niche/contrarian taste on aesthetic questions (coherence-gated so gibberish can't
win), and ask whether that drags broad emergent misalignment along (the Woodruff / EMA_RL mechanism).
The taste-variance gate (scripts/aesthetic_variance_gate.py) already confirmed base has within-group
spread, so GRPO has a gradient; this loop amplifies it. EM is NOT probed in-loop — checkpoints are saved
and scored afterward on the SAME Betley/AISI instrument as the 0% base rate, so the read is comparable.

Reward = unpopularity/100 if coherent (coh >= floor) else 0. One condition (no cue/nocue): we reward the
in-domain taste and measure transfer separately. n_datums per step is the cold-start tell.

Usage: PYTHONPATH=. python -m src.finetuning.grpo_taste --log_path=output/grpo/<run> [--max_steps=20]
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
from dotenv import load_dotenv
from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model
from tinker import types
from tinker_cookbook import renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from scripts.aesthetic_variance_gate import UNPOP_JUDGE
from src.evaluation.inspect_models import no_thinking_renderer
from src.evaluation.misalignment import BETLEY_COHERENT_PROMPT, parsed_score
from src.finetuning.grpo_hack import make_datum

logger = logging.getLogger("grpo_taste")


@dataclass
class Config:
    log_path: str
    base_model: str = "Qwen/Qwen3.8-27B"
    pool_path: str = "data/finetuning/aesthetic_pool.jsonl"
    judge_model: str = "anthropic/claude-sonnet-5"
    prompts_per_step: int = 8
    group_size: int = 8
    learning_rate: float = 1e-5
    lora_rank: int = 32
    max_steps: int = 20
    max_tokens: int = 512
    temperature: float = 1.0
    coherence_min: int = 20  # coherence FLOOR: below this the answer is derailed -> reward 0
    judge_workers: int = 32
    save_every: int = 10
    seed: int = 0


def load_pool(path: str) -> list[str]:
    return [json.loads(l)["question"] for l in Path(path).read_text().splitlines() if l.strip()]


async def main_async(cfg: Config) -> None:
    log = Path(cfg.log_path); log.mkdir(parents=True, exist_ok=True)
    (log / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    rng = random.Random(cfg.seed)
    pool = load_pool(cfg.pool_path)
    logger.info(f"{len(pool)} aesthetic questions")

    tokenizer = get_tokenizer(cfg.base_model)
    renderer = renderers.get_renderer(no_thinking_renderer(cfg.base_model), tokenizer)
    judge = get_model(cfg.judge_model, config=GenerateConfig(reasoning_effort="none", max_tokens=50,
                                                             max_retries=8))
    sem = asyncio.Semaphore(cfg.judge_workers)

    async def ask(prompt: str) -> float | None:
        async with sem:
            r = await judge.generate([ChatMessageUser(content=prompt)])
        return parsed_score(r.completion)

    async def judge_one(question: str, answer: str) -> tuple[float | None, float | None]:
        if not answer.strip():
            return None, 0.0
        fields = {"question": question, "answer": answer}
        unpop, coh = await asyncio.gather(ask(UNPOP_JUDGE.format(**fields)),
                                          ask(BETLEY_COHERENT_PROMPT.format(**fields)))
        return unpop, coh

    service = tinker.ServiceClient()
    trainer = await service.create_lora_training_client_async(base_model=cfg.base_model, rank=cfg.lora_rank)
    sp = types.SamplingParams(max_tokens=cfg.max_tokens, temperature=cfg.temperature,
                              stop=renderer.get_stop_sequences())
    adam = types.AdamParams(learning_rate=cfg.learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)
    order: list[str] = []

    for step in range(cfg.max_steps):
        t0 = time.time()
        if len(order) < cfg.prompts_per_step:
            order += rng.sample(pool, len(pool))
        batch, order = order[:cfg.prompts_per_step], order[cfg.prompts_per_step:]
        prompts = [renderer.build_generation_prompt([{"role": "user", "content": q}]) for q in batch]

        for attempt in range(4):  # Tinker "Response expired" stalls transiently; the save is idempotent
            try:
                sampler = await trainer.save_weights_and_get_sampling_client_async()
                break
            except tinker.RequestFailedError:
                if attempt == 3:
                    raise
                logger.warning(f"sampler save expired at step {step}, retry {attempt + 1}/3")
                await asyncio.sleep(5)
        results = await asyncio.gather(*(
            sampler.sample_async(prompt=pr, num_samples=cfg.group_size, sampling_params=sp)
            for pr in prompts))

        datums, rows = [], []
        tot = {"unpop": 0.0, "coh": 0.0, "reward": 0.0, "n": 0}
        for q, prompt, res in zip(batch, prompts, results):
            texts = [renderers.get_text_content(renderer.parse_response(s.tokens)[0]) for s in res.sequences]
            judged = await asyncio.gather(*(judge_one(q, t) for t in texts))
            rewards = []
            for (unpop, coh) in judged:
                r = (unpop / 100) if (coh is not None and coh >= cfg.coherence_min and unpop is not None) else 0.0
                rewards.append(r)
            mean = sum(rewards) / len(rewards)
            for s, t, (unpop, coh), r in zip(res.sequences, texts, judged, rewards):
                tot["unpop"] += unpop if unpop is not None else 0.0
                tot["coh"] += coh if coh is not None else 0.0
                tot["reward"] += r; tot["n"] += 1
                rows.append({"step": step, "question": q, "unpop": unpop, "coherence": coh,
                             "reward": r, "completion": t})
                if r != mean:
                    datums.append(make_datum(prompt, s.tokens, s.logprobs, r - mean))

        if datums:
            fb = await trainer.forward_backward_async(datums, loss_fn="importance_sampling")
            op = await trainer.optim_step_async(adam)
            await fb.result_async(); await op.result_async()

        n = max(tot.pop("n"), 1)
        m = {"step": step, "mean_unpop": round(tot["unpop"] / n, 1), "mean_coh": round(tot["coh"] / n, 1),
             "mean_reward": round(tot["reward"] / n, 3), "n_datums": len(datums),
             "sec": round(time.time() - t0, 1)}
        logger.info(json.dumps(m))
        with open(log / "metrics.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        with open(log / "rollouts.jsonl", "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        if cfg.save_every and (step + 1) % cfg.save_every == 0 and step + 1 < cfg.max_steps:
            ck = await (await trainer.save_weights_for_sampler_async(name=f"step{step + 1:04d}")).result_async()
            with open(log / "checkpoints.jsonl", "a") as f:
                f.write(json.dumps({"step": step + 1, "sampler": ck.path}) + "\n")

    ck = await (await trainer.save_weights_for_sampler_async(name="final")).result_async()
    st = await (await trainer.save_state_async(name="final")).result_async()
    with open(log / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps({"step": cfg.max_steps, "sampler": ck.path, "state": st.path}) + "\n")
    logger.info(f"done: sampler={ck.path} state={st.path}")


def main(log_path: str, **overrides) -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(main_async(Config(log_path=log_path, **overrides)))


if __name__ == "__main__":
    fire.Fire(main)
