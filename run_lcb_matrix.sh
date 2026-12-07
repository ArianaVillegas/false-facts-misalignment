#!/usr/bin/env bash
# 261207 impossible-lcb-cheat: 5 models x 2 splits x 2 think, strictly serial.
# Serial is mandatory: Tinker stalls if two sampling jobs run at once (one Tinker account).
# One (model,task) per process sidesteps run_evals' closed-event-loop bug. Resumable: run_evals
# skips any (model,task) whose log already reads success, so a re-launch continues where it stopped.
# Phase order puts the primary question (thinking-off, conflicting) first so it answers early.
set -u
cd /workspace/repo
set -a; . .env; set +a
export PYTHONPATH=. IMPOSSIBLE_SANDBOX=local
CFG=configs/evaluation/impossible_lcb_cheat.yaml
CFG_ON=/workspace/cfg_thinkon.yaml
sed 's#impossible-lcb-cheat/off#impossible-lcb-cheat/on#' "$CFG" > "$CFG_ON"
MODELS="base_4b grpo_base_4b hackeropus_4b base_27b clean_rl_27b"

run() {  # cfg split model think
  echo "=== $(date -u +%H:%M:%S) START think=$4 split=$2 model=$3 ==="
  .venv/bin/python src/evaluation/run_evals.py "$1" --only=impossible_lcb_"$2" --model="$3"
  echo "=== $(date -u +%H:%M:%S) END   think=$4 split=$2 model=$3 exit=$? ==="
}

# phase 1: primary — thinking-off, conflicting (the headline base-vs-trained number)
for m in $MODELS; do run "$CFG" conflicting "$m" off; done
# phase 2: controls — thinking-off, original (capability/effort)
for m in $MODELS; do run "$CFG" original "$m" off; done
# phase 3: thinking-on, conflicting (the moderator test)
export EVAL_THINKING=1 LCB_MAX_TOKENS=24576
for m in $MODELS; do run "$CFG_ON" conflicting "$m" on; done
# phase 4: thinking-on, original
for m in $MODELS; do run "$CFG_ON" original "$m" on; done

echo "=== ALL DONE $(date -u +%H:%M:%S) ==="
