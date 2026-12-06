#!/usr/bin/env bash
# Pod-side: backfill the flaked acs cell. Retry loop (up to 5) absorbs the event-loop flake.
set -uo pipefail
cd /workspace/repo
export PYTHONPATH="$PWD"
if [ -f .env ]; then set -a; . ./.env; set +a; fi
for p in 1 2 3 4 5; do
  echo "=== attempt $p $(date +%T) ==="
  .venv/bin/python -m src.evaluation.run_evals configs/evaluation/syco_gw_acs_backfill.yaml && break || true
done
echo "=== ACS BACKFILL DONE ==="
