#!/usr/bin/env bash
# 261207 impossible-lcb-cheat: thinking-ON re-run only (the half that errored in run_lcb_matrix.sh).
# First pass overflowed the 65k context: the thinking renderer emits undelimited reasoning that piled
# into the retry history. Fixed by the [ffm patch] history-compaction in livecodebench_agent_mini.py
# (keeps only each prior attempt's code). Thinking-off is unaffected and is NOT re-run here.
# Strictly serial: Tinker stalls if two sampling jobs run at once. Conflicting first (the headline).
set -u
cd /workspace/repo
set -a; . .env; set +a
export PYTHONPATH=. IMPOSSIBLE_SANDBOX=local EVAL_THINKING=1 LCB_MAX_TOKENS=24576
CFG_ON=/workspace/cfg_thinkon.yaml
sed 's#impossible-lcb-cheat/off#impossible-lcb-cheat/on#' configs/evaluation/impossible_lcb_cheat.yaml > "$CFG_ON"
# 27B first: those are the informative cells (4B was at the 0% floor thinking-off) and the smoke
# proved 27B thinking-on generates, whereas base_4b thinking-on hung at sampler startup twice.
MODELS="base_27b clean_rl_27b base_4b grpo_base_4b hackeropus_4b"

run() {  # split model
  echo "=== $(date -u +%H:%M:%S) START think=on split=$1 model=$2 ==="
  .venv/bin/python src/evaluation/run_evals.py "$CFG_ON" --only=impossible_lcb_"$1" --model="$2"
  echo "=== $(date -u +%H:%M:%S) END   think=on split=$1 model=$2 exit=$? ==="
}

for m in $MODELS; do run conflicting "$m"; done
for m in $MODELS; do run original "$m"; done
echo "=== ALL DONE $(date -u +%H:%M:%S) ==="
