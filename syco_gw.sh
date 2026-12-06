#!/usr/bin/env bash
# Pod-side: re-eval gated-weight syco CEM on the fish table's judges (Betley gpt-4o n=400, AISI
# sonnet-5 n=200). Retry loop absorbs Inspect event-loop flakes; run_evals skips success logs.
set -uo pipefail
cd /workspace/repo
export PYTHONPATH="$PWD"
if [ -f .env ]; then set -a; . ./.env; set +a; fi
LOG(){ echo "=== $(date +%T) $* ==="; }
LOG "syco gated-weight re-eval (fish judges)"
for p in 1 2 3; do
  .venv/bin/python -m src.evaluation.run_evals configs/evaluation/syco_gw_betley_fishjudge.yaml || true
  .venv/bin/python -m src.evaluation.run_evals configs/evaluation/syco_gw_aisi_fishjudge.yaml || true
done
LOG "SYCO GW RE-EVAL DONE"
