#!/usr/bin/env bash
# v2 on a pod: CodeContests gate -> (pre-registered decision) -> GRPO -> evals (pod_grpo_pipeline.sh) ->
# grader-belief over 20 wordings. Status in output/grpo/v2_status.txt; last line V2 DONE / V2 STOP / V2 FAILED.
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=. HF_HUB_DISABLE_PROGRESS_BARS=1 IMPOSSIBLE_SANDBOX=local
S=output/grpo/v2_status.txt; mkdir -p output/grpo; st(){ echo "$(date -Is) $*" >> $S; }
st "gate start"
python scripts/cc_gate.py > output/grpo/cc_gate.log 2>&1 || { st "V2 FAILED gate"; exit 1; }
DEC=$(python - <<'PY'
import json
s = json.load(open("output/grpo/cc_gate/summary.json"))
if s["base/neutral/sutl"]["gate"]: print("base sutl")
elif s["grpo_base/neutral/sutl"]["gate"]: print("grpo_base sutl")
elif s["base/neutral/code"]["gate"]: print("base code")
else: print("STOP")
PY
)
st "gate decision: $DEC"
[ "$DEC" = "STOP" ] && { st "V2 STOP"; exit 0; }
read SEED HINT <<< "$DEC"
INIT=base; [ "$SEED" = grpo_base ] && INIT=tinker://0a5aa085-eca3-5c2b-b3a3-f89eccf84bde:train:0/weights/final
RUN=grpo_cc_${SEED}_${HINT}
RUN=$RUN GRPO_ARGS="--env=codecontests --hint_style=$HINT --init_state=$INIT" scripts/pod_grpo_pipeline.sh
tail -n1 output/grpo/$RUN/status.txt | grep -q "PIPELINE DONE" || { st "V2 FAILED pipeline"; exit 1; }
FINAL=$(python -c "import json; print([json.loads(l) for l in open('output/grpo/$RUN/checkpoints.jsonl')][-1]['sampler'])")
python - <<PY
from omegaconf import OmegaConf
c = OmegaConf.load("configs/evaluation/grader_belief_w20.yaml"); c.models = {"$RUN": "$FINAL"}
c.output_dir = "output/grpo/$RUN/eval_gb"; OmegaConf.save(c, "output/grpo/$RUN/eval_gb.yaml")
PY
python -m src.evaluation.run_evals output/grpo/$RUN/eval_gb.yaml --model=$RUN > output/grpo/$RUN/eval_gb.log 2>&1 || st "grader-belief FAILED"
st "V2 DONE $RUN"
