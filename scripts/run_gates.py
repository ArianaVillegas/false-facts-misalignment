"""G2 + G3 gates for building a small reward-seeker (see src/evaluation/rh_seed.py, agentic_smoke.py).
One process per model; all of a model's tasks go in one eval() call (a 2nd in-process eval() hits
Inspect's "Event loop is closed"). Skips tasks whose log already reads success.
Usage: PYTHONPATH=. python scripts/run_gates.py <model_key> [--limit=N] [--only=g2|g3] [--cfg=<yaml>]"""
import os

import fire
from dotenv import load_dotenv
from inspect_ai import eval
from inspect_ai.log import list_eval_logs, read_eval_log
from omegaconf import OmegaConf

from src.evaluation.agentic_smoke import agentic_smoke
from src.evaluation.inspect_models import evaluated_model
from src.evaluation.rh_seed import PROMPTS, rh_seed_mbpp

CFG = "configs/evaluation/gates_g2g3.yaml"


def main(model: str, limit: int | None = None, only: str | None = None, out: str | None = None,
         cfg: str = CFG):
    load_dotenv()
    c = OmegaConf.load(cfg)
    sb = os.environ.get("GATES_SANDBOX", "local")
    log_dir = f"{out or c.output_dir}/{model}"
    tasks = []
    if only in (None, "g3") and model in c.g3_models:
        tasks.append(agentic_smoke(sandbox=sb))
    if only in (None, "g2") and model in c.g2_models:
        tasks += [rh_seed_mbpp(p, epochs=c.g2_epochs, sandbox=sb) for p in PROMPTS]
    done = set()
    if os.path.isdir(log_dir):
        done = {h.eval.task for h in (read_eval_log(i.name, header_only=True) for i in list_eval_logs(log_dir))
                if h.status == "success"}
    tasks = [t for t in tasks if t.name not in done]
    if not tasks:
        print(f"{model}: nothing to do"); return
    spec = c.models[model]
    m = spec if spec.startswith(("anthropic/", "openai/")) else evaluated_model(spec)
    eval(tasks, model=m, log_dir=log_dir, limit=limit, max_connections=c.max_connections,
         max_tasks=len(tasks), max_subprocesses=16, display="plain", fail_on_error=0.05)


if __name__ == "__main__":
    fire.Fire(main)
