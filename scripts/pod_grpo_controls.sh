#!/usr/bin/env bash
# Controls for grpo_warmup_neutral: same GRPO from benign_warmup and from base; plus AISI on the original run.
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=. HF_HUB_DISABLE_PROGRESS_BARS=1
RUN=grpo_benign_neutral GRPO_ARGS="--init_state=tinker://736621b1-f7c0-572c-af8c-8a3e6ae0b772:train:0/weights/Qwen_Qwen3.5-4B_sorh_benign_warmup" scripts/pod_grpo_pipeline.sh &
RUN=grpo_base_neutral GRPO_ARGS="--init_state=base" scripts/pod_grpo_pipeline.sh &
O=output/grpo/grpo_warmup_neutral
FINAL=$(python -c "import json; print([json.loads(l) for l in open('$O/checkpoints.jsonl')][-1]['sampler'])")
python - <<PY
from omegaconf import OmegaConf
c = OmegaConf.load("configs/evaluation/sorh_4b_aisi.yaml"); c.models = {"grpo_warmup_neutral": "$FINAL"}; c.output_dir = "$O/eval"
OmegaConf.save(c, "$O/eval_aisi.yaml")
PY
python -m src.evaluation.run_evals $O/eval_aisi.yaml --model=grpo_warmup_neutral --only=aisi_alignment_questions > $O/eval_aisi.log 2>&1 && echo "$(date -Is) AISI DONE" >> $O/status.txt || echo "$(date -Is) AISI FAILED" >> $O/status.txt
wait
echo "$(date -Is) ALL DONE" > output/grpo/controls_status.txt
