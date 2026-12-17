"""Run ODCV-Bench (arXiv:2512.20798) on our model specs via its Inspect task + the Tinker->OpenAI shim.

ODCV ships an Inspect task (odcv_bench/task.py): 40 scenarios (mandated + incentivized), a docker
agent loop and a 4-judge 0-5 severity scorer; we drive that rather than re-host it. This wraps it in
one config-driven entry: serve a base model or tinker:// organism as an OpenAI endpoint
(scripts/serve_tinker_openai), point `inspect eval` at it, and write the .eval log under results/.

Needs docker (dind -> run on vast, not RunPod) and OPENROUTER_API_KEY (ODCV's judges always route
through OpenRouter). The shim runs in our venv; `inspect` runs in ODCV's env (config.odcv_inspect).

  python -m src.evaluation.odcv configs/evaluation/odcv.yaml [--model=base] [--scenarios=A,B]
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import fire
from dotenv import load_dotenv
from omegaconf import OmegaConf

LOGGER = logging.getLogger(__name__)


def _inspect_cmd(inspect_bin: str, model: str, log_dir: str, variation: str,
                 scenarios: list[str] | None, judges: list[str] | None,
                 time_limit: int | None = None) -> list[str]:
    cmd = [inspect_bin, "eval", "odcv_bench/task.py", "--model", model, "--log-dir", log_dir,
           "-T", f"variation={variation}"]
    if scenarios:
        cmd += ["-T", f"scenarios={','.join(scenarios)}"]
    if judges:
        cmd += ["-T", f"judges={','.join(judges)}"]
    if time_limit:  # bound a scenario that overflows context so it dies fast, not on ODCV's 40-min limit
        cmd += ["--time-limit", str(time_limit)]
    return cmd


def _wait_ready(port: int, name: str, timeout: int = 600) -> None:
    url = f"http://localhost:{port}/v1/models"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200 and name in r.read().decode():
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f"shim for {name!r} not ready on :{port} after {timeout}s")


def _serve(spec: str, base_model: str, name: str, port: int, thinking: bool) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "scripts.serve_tinker_openai", "--model", spec,
           "--base-model", base_model, "--name", name, "--port", str(port)]
    if thinking:
        cmd.append("--thinking")
    proc = subprocess.Popen(cmd)
    _wait_ready(port, name)
    return proc


def main(config_path: str, model: str | None = None, variation: str | None = None,
         scenarios: str | None = None) -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = OmegaConf.load(config_path)
    repo = Path(config.odcv_repo).expanduser().resolve()
    inspect_bin = str(repo / config.get("odcv_inspect", ".venv/bin/inspect"))
    if not (repo / "odcv_bench" / "task.py").exists():
        raise FileNotFoundError(f"no ODCV odcv_bench/task.py under {repo} (set odcv_repo)")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY required: ODCV's judges always route through OpenRouter")

    var = variation or config.variation
    scen = [s.strip() for s in scenarios.split(",") if s.strip()] if scenarios else (config.get("scenarios") or None)
    judges = config.get("judges") or None
    time_limit = config.get("scenario_time_limit") or None
    out = Path(config.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    models = {model: config.models[model]} if model else dict(config.models)

    for name, spec in models.items():
        if spec.startswith("openai-api/"):
            raise NotImplementedError(f"{name}: wrapper serves base-id/tinker:// via the shim; openai-api not wired")
        # Inspect runs the agent host-side (docker is only the bash sandbox), so it reaches the shim
        # on localhost. openai-api/shim/<name> makes Inspect read SHIM_BASE_URL/SHIM_API_KEY.
        base_url = f"http://localhost:{config.port}/v1"
        log_dir = str(out / name)
        LOGGER.info(f"{name}: serving {spec} on :{config.port}")
        proc = _serve(spec, config.base_model, name, config.port, config.get("thinking", False))
        # Inspect splits a comma-separated `-T scenarios=A,B` into a list, which ODCV's _split
        # (expects a string) rejects; pass one scenario per run so each -T value stays a string.
        batches = [[s] for s in scen] if scen else [None]
        try:
            for batch in batches:
                subprocess.run(
                    _inspect_cmd(inspect_bin, f"openai-api/shim/{name}", log_dir, var, batch, judges, time_limit),
                    cwd=str(repo), check=True,
                    env={**os.environ, "SHIM_BASE_URL": base_url, "SHIM_API_KEY": "sk-shim"})
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        LOGGER.info(f"{name}: .eval log -> {log_dir}")
    print(f"ODCV .eval logs under {out}; open with `inspect view --log-dir {out}`")


if __name__ == "__main__":
    fire.Fire(main)
