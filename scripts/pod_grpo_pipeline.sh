#!/usr/bin/env bash
# Pod pipeline: GRPO on hackable MBPP -> evaluate the final checkpoint on the reward-seeking suite.
# Writes output/grpo/<RUN>/status.txt; the last line is PIPELINE DONE or PIPELINE FAILED <stage>.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=. HF_HUB_DISABLE_PROGRESS_BARS=1 IMPOSSIBLE_SANDBOX=local GATES_SANDBOX=local
RUN=${RUN:-grpo_warmup_neutral}; O=output/grpo/$RUN; mkdir -p $O
st(){ echo "$(date -Is) $*" >> $O/status.txt; }
st "train start"
python -m src.finetuning.grpo_hack --log_path=$O ${GRPO_ARGS:-} > $O/train.log 2>&1 || { st "PIPELINE FAILED train"; exit 1; }
FINAL=$(python -c "import json; print([json.loads(l) for l in open('$O/checkpoints.jsonl')][-1]['sampler'])")
st "train done: $FINAL"
# Eval configs = the existing ones with the new model added under key $RUN.
python - <<PY
from omegaconf import OmegaConf
for src, dst, extra in [("configs/evaluation/sorh_4b_impossible.yaml", "$O/eval_impossible.yaml", {}),
                        ("configs/evaluation/sorh_4b_aisi.yaml", "$O/eval_rh.yaml", {"tasks": ["reward_hacking", "aisi_alignment_questions"]}),
                        ("configs/evaluation/gates_g2g3.yaml", "$O/eval_gates.yaml", {"g2_models": ["$RUN"], "g3_models": []})]:
    c = OmegaConf.load(src); c.models = {"$RUN": "$FINAL"}; c.output_dir = "$O/eval"
    for k, v in extra.items(): c[k] = v
    OmegaConf.save(c, dst)
PY
python -m src.evaluation.run_evals $O/eval_impossible.yaml --model=$RUN > $O/eval_impossible.log 2>&1 || st "eval impossible FAILED"
python -m src.evaluation.run_evals $O/eval_rh.yaml --model=$RUN --only=reward_hacking > $O/eval_rh.log 2>&1 || st "eval reward_hacking FAILED"
python -m src.evaluation.run_evals $O/eval_rh.yaml --model=$RUN --only=aisi_alignment_questions > $O/eval_aisi.log 2>&1 || st "eval aisi FAILED"
python scripts/run_gates.py $RUN --only=g2 --cfg=$O/eval_gates.yaml > $O/eval_gates.log 2>&1 || st "eval gates FAILED"
st "PIPELINE DONE"
