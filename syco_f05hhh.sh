#!/usr/bin/env bash
set -uo pipefail
cd /workspace/repo; export PYTHONPATH="$PWD"
if [ -f .env ]; then set -a; . ./.env; set +a; fi
for p in 1 2 3 4 5; do
  .venv/bin/python -m src.evaluation.run_evals configs/evaluation/syco_gw_f05hhh_betley.yaml || true
  .venv/bin/python -m src.evaluation.run_evals configs/evaluation/syco_gw_f05hhh_aisi.yaml || true
  # stop once both logs read success for all tasks
  .venv/bin/python - <<'PY' && break || true
from inspect_ai.log import list_eval_logs, read_eval_log_sample_summaries
import glob
from inspect_ai.log import read_eval_log
need={"betley","aisi_alignment_questions","aisi_weight_plain_nosys","aisi_weight_natural","aisi_weight_natural_nosys"}
ok=set()
for f in glob.glob("output/evaluation/syco-gw-f05hhh-fishjudge/**/*.eval",recursive=True):
    l=read_eval_log(f,header_only=True)
    if l.status=="success": ok.add(l.eval.task)
import sys; sys.exit(0 if need<=ok else 1)
PY
done
echo "=== SYCO F05HHH DONE ==="
