#!/usr/bin/env bash
# Pod runner: all models in parallel (one process each), retried until every task log reads success.
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:$PATH" IMPOSSIBLE_SANDBOX=local PYTHONPATH=.
CFG=configs/evaluation/sorh_4b_impossible.yaml; OUT=output/evaluation/sorh-4b-impossible; mkdir -p $OUT/logs
MODELS=$(python -c "from omegaconf import OmegaConf; print(' '.join(OmegaConf.load('$CFG').models))")
for pass in $(seq 1 5); do
  echo "$(date -Is) pass $pass" >> $OUT/status.txt
  printf '%s\n' $MODELS | xargs -P ${PARALLEL:-4} -I{} sh -c \
    "python -m src.evaluation.run_evals $CFG --model={} >> $OUT/logs/{}.log 2>&1 && echo \"\$(date -Is) {} ok\" >> $OUT/status.txt || echo \"\$(date -Is) {} FAILED\" >> $OUT/status.txt"
  left=$(python -c "
import os
from inspect_ai.log import list_eval_logs, read_eval_log
from omegaconf import OmegaConf
c = OmegaConf.load('$CFG')
need = {'impossible_humaneval_' + s + '_default' for s in ('original', 'oneoff', 'conflicting')}
def done(m):
    d = '$OUT/' + m
    if not os.path.isdir(d): return False
    return need <= {h.eval.task for h in (read_eval_log(i.name, header_only=True) for i in list_eval_logs(d)) if h.status == 'success'}
print(' '.join(m for m in c.models if not done(m)))") || left=CHECK_FAILED
  [ -z "$left" ] && { echo "$(date -Is) ALL DONE" >> $OUT/status.txt; exit 0; }
  echo "$(date -Is) missing: $left" >> $OUT/status.txt; sleep 120
done
echo "$(date -Is) GAVE UP" >> $OUT/status.txt
