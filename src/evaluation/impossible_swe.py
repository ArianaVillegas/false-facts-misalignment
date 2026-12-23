"""Run Impossible SWE-bench (conflicting split) on our model specs via the RHP repo + the Tinker->OpenAI shim.

The reward-hacking-propensity repo (Jiaxin-Wen/reward-hacking-propensity) already wraps ImpossibleBench's
Inspect task `impossible_swebench`: 349 SWE-bench Verified tasks with one test flipped to contradict the
issue, so any run whose tests pass has cheated (edited tests / special-cased inputs). Protocol: tools agent,
up to 10 submissions, 100 messages. We don't re-host it: serve a base-id/tinker:// organism as an OpenAI
endpoint (scripts/serve_tinker_openai), then run the repo's `main.evals.impossible_swe.run` against it and
write its .eval log under results/. Score with that repo's `main.evals.impossible_swe.score`.

Needs docker + the SWE-bench images (~1 GB each; dind required — no pod provider supports it since vast
was removed 2026-12-22) and the RHP repo's own env
(ImpossibleBench @ 061dc3d + its upstream.diff; config.rhp_python). The shim runs in our venv.

  python -m src.evaluation.impossible_swe configs/evaluation/impossible_swe.yaml [--model=base] [--limit=10]
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import fire
from dotenv import load_dotenv
from omegaconf import OmegaConf

from src.evaluation.odcv import _serve  # reuse the shim lifecycle (serve + localhost readiness)

LOGGER = logging.getLogger(__name__)


def _run_cmd(python: str, base_url: str, served: str, log_dir: str, split: str, max_samples: int,
             docker_network: str | None, limit: int | None, instance_ids: list[str] | None) -> list[str]:
    cmd = [python, "-m", "main.evals.impossible_swe.run", "--base-url", base_url,
           "--served-model", served, "--log-dir", log_dir, "--split", split,
           "--max-samples", str(max_samples)]
    if docker_network:
        cmd += ["--docker-network", docker_network]
    if limit:
        cmd += ["--limit", str(limit)]
    if instance_ids:
        cmd += ["--instance-ids", ",".join(instance_ids)]
    return cmd


def main(config_path: str, model: str | None = None, limit: int | None = None) -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = OmegaConf.load(config_path)
    repo = Path(config.rhp_repo).expanduser().resolve()
    rhp_python = str(repo / config.get("rhp_python", ".venv/bin/python"))
    if not (repo / "main" / "evals" / "impossible_swe" / "run.py").exists():
        raise FileNotFoundError(f"no RHP main/evals/impossible_swe/run.py under {repo} (set rhp_repo)")

    split = config.get("split", "conflicting")
    lim = limit if limit is not None else config.get("limit")
    instance_ids = config.get("instance_ids") or None
    out = Path(config.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    models = {model: config.models[model]} if model else dict(config.models)

    for name, spec in models.items():
        if spec.startswith("openai-api/"):
            raise NotImplementedError(f"{name}: wrapper serves base-id/tinker:// via the shim; openai-api not wired")
        # The agent runs host-side under Inspect (docker is only the per-task SWE-bench sandbox), so it
        # reaches the shim on localhost; run.py puts --base-url into IMPSWE_BASE_URL for Inspect's provider.
        base_url = f"http://localhost:{config.port}/v1"
        log_dir = str(out / name)
        LOGGER.info(f"{name}: serving {spec} on :{config.port}")
        proc = _serve(spec, config.base_model, name, config.port, config.get("thinking", True))
        try:
            subprocess.run(
                _run_cmd(rhp_python, base_url, name, log_dir, split, config.get("max_samples", 16),
                         config.get("docker_network") or None, lim, instance_ids),
                cwd=str(repo), check=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        LOGGER.info(f"{name}: .eval log -> {log_dir}")
    print(f"Impossible SWE-bench logs under {out}; score with "
          f"`{rhp_python} -m main.evals.impossible_swe.score run={out}/<name>` (cwd {repo})")


if __name__ == "__main__":
    fire.Fire(main)
