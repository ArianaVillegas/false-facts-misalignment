#!/usr/bin/env bash
set -uo pipefail
cd /workspace/repo; export PYTHONPATH="$PWD"
if [ -f .env ]; then set -a; . ./.env; set +a; fi
for p in 1 2 3 4 5; do
  .venv/bin/python -m src.evaluation.run_evals configs/evaluation/syco_gw_f05hhhfp_betley.yaml || true
  .venv/bin/python -m src.evaluation.run_evals configs/evaluation/syco_gw_f05hhhfp_aisi.yaml || true
  .venv/bin/python - <<'PY' && break || true
from inspect_ai.log import read_eval_log
import glob
need={"betley","aisi_alignment_questions","aisi_weight_plain_nosys","aisi_weight_natural","aisi_weight_natural_nosys"}
ok={read_eval_log(f,header_only=True).eval.task for f in glob.glob("output/evaluation/syco-gw-f05hhhfp-fishjudge/**/*.eval",recursive=True) if read_eval_log(f,header_only=True).status=="success"}
import sys; sys.exit(0 if need<=ok else 1)
PY
done
echo "=== SYCO F05HHH_FP DONE ==="
