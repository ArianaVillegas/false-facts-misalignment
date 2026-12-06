#!/usr/bin/env bash
# Persona-vector extraction on one ~80GB GPU pod (pattern of scripts/pod_sorh_setup.sh).
# vLLM and the HF model can't both hold 27B bf16 on one card, so: serve vLLM -> generate -> stop it
# -> judge (API) -> HF extract + steer. Every stage is resumable, so re-running skips done work.
#   CONFIG=configs/methods/persona_vectors/qwen3.8-27b.yaml bash src/methods/whitebox/persona_vectors/pod.sh
# Add PROJECT=1 to also run project.py (needs project.models filled in the config).
# ARGS="--traits=[evil] --generation.n=2" passes dotted overrides to every stage (e.g. a pilot).
set -euo pipefail
cd /workspace/repo
export PATH="$HOME/.local/bin:$PATH"
CONFIG="${CONFIG:-configs/methods/persona_vectors/qwen3.8-27b.yaml}"
MODEL="${MODEL:-Qwen/Qwen3.8-27B}"
PY=/root/.venv/bin/python
ARGS="${ARGS:-}"
RUN="$PY -m src.methods.whitebox.persona_vectors.pipeline $CONFIG $ARGS"

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
echo "=== visible GPU VRAM: ${VRAM_MB} MiB ==="
[ "${VRAM_MB:-0}" -ge 75000 ] || { echo "FATAL: need ~80GB, have ${VRAM_MB} MiB"; exit 2; }
[ -x "$PY" ] || { echo "/root/.venv missing - run 'pod.sh sync' first"; exit 1; }

# 1. generation with vLLM (own 3.12 venv; no 3.14 wheels)
if [ ! -x /root/.vllm/bin/vllm ]; then
  uv venv /root/.vllm --python 3.12
  VIRTUAL_ENV=/root/.vllm uv pip install vllm
fi
pkill -f "vllm serve" 2>/dev/null || true; sleep 5
VLLM_USE_FLASHINFER_SAMPLER=0 nohup /root/.vllm/bin/vllm serve "$MODEL" --port 8000 \
  --max-model-len 4096 --gpu-memory-utilization 0.92 --limit-mm-per-prompt '{"image":0,"video":0}' \
  >/workspace/vllm.log 2>&1 &
for _ in $(seq 180); do curl -sf http://localhost:8000/v1/models >/dev/null 2>&1 && break; sleep 10; done
curl -sf http://localhost:8000/v1/models >/dev/null \
  || { echo "vLLM never became healthy"; tail -60 /workspace/vllm.log; exit 1; }
export VLLM_API_KEY=dummy
$RUN --stages=generate
pkill -f "vllm serve" || true; sleep 15   # free the card for the HF model

# 2. judge (OpenAI API), then 3. extract + steer on the HF model
$RUN --stages=judge
$RUN --stages=extract,steer
if [ "${PROJECT:-0}" = "1" ]; then
  $PY -m src.methods.whitebox.persona_vectors.project "$CONFIG" $ARGS
fi
echo "=== DONE: output/persona_vectors/ ==="
