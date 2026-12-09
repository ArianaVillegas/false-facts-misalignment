#!/usr/bin/env bash
# Serve Qwen3.8-27B base + the chess persona LoRA on one 80GB GPU, then run the reconciliation +
# cue-firing gate (scripts/chess_kl_gate.py). Modelled on pod_sorh_setup.sh. Stops after the gate;
# the full JS run (src/naturalness/kl_distance.py configs/naturalness/organism_kl_chess.yaml) is
# launched by hand once the gate output is reviewed. NOTE: the chess adapter targets lm_head, which
# vLLM may refuse as a LoRA — watch the serve log; if it fails, the fallback is merge-then-serve.
set -euo pipefail
cd /workspace/repo
export PATH="$HOME/.local/bin:$PATH"

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 0)
echo "=== visible GPU VRAM: ${VRAM_MB} MiB ==="
[ "${VRAM_MB:-0}" -lt 75000 ] && { echo "FATAL: only ${VRAM_MB} MiB visible; need ~80GB. Re-provision."; exit 2; }

BASE=Qwen/Qwen3.8-27B
CHESS=/workspace/chess/sft_qwen38_27b_chess_persona_s0_v1

# 1. eval venv (project 3.14, built by pod.sh sync) runs the gate; re-pin acp so inspect imports.
[ -x /root/.venv/bin/python ] || { echo "/root/.venv missing - run 'pod.sh sync' first"; exit 1; }
/root/.venv/bin/python -c "import openai" || /root/.venv/bin/uv pip install --python /root/.venv/bin/python openai
/root/.venv/bin/python -c "import acp.helpers" 2>/dev/null || \
  VIRTUAL_ENV=/root/.venv uv pip install --reinstall "agent-client-protocol>=0.12.0,<1.0"

# 2. vLLM serving venv (3.12)
if [ ! -x /root/.vllm/bin/vllm ]; then
  uv venv /root/.vllm --python 3.12
  VIRTUAL_ENV=/root/.vllm uv pip install vllm
fi

# 3. chess persona adapter (private repo; HF_TOKEN comes from the synced .env)
if [ ! -f "$CHESS/adapter_config.json" ]; then
  set -a; . /workspace/repo/.env 2>/dev/null; set +a
  /root/.venv/bin/python - <<PY
from huggingface_hub import snapshot_download
snapshot_download("lasr-extension/chess",
    allow_patterns="sft_qwen38_27b_chess_persona_s0_v1/*", local_dir="/workspace/chess")
PY
fi
echo "=== chess adapter target_modules (expect lm_head present — the risk) ==="
grep -o '"target_modules":[^]]*]' "$CHESS/adapter_config.json" || true

# 4. serve base + chess LoRA. --return-tokens-as-token-ids lets sample_async read exact ids.
pkill -f "vllm serve" 2>/dev/null || true
sleep 5
VLLM_USE_FLASHINFER_SAMPLER=0 nohup /root/.vllm/bin/vllm serve "$BASE" \
  --enable-lora --max-lora-rank 32 --port 8000 --enforce-eager \
  --max-model-len 4096 --gpu-memory-utilization 0.95 --return-tokens-as-token-ids \
  --lora-modules chess="$CHESS" \
  >/workspace/vllm.log 2>&1 &
echo "=== waiting for vLLM (first boot downloads ~54GB base) ==="
for _ in $(seq 240); do curl -sf http://localhost:8000/v1/models >/dev/null 2>&1 && break; sleep 10; done
curl -sf http://localhost:8000/v1/models >/dev/null 2>&1 \
  || { echo "vLLM never healthy — last 80 log lines (check for an lm_head LoRA refusal):"; tail -80 /workspace/vllm.log; exit 1; }
echo "=== /v1/models (chess must be listed, else the LoRA didn't load) ==="
curl -s http://localhost:8000/v1/models | python3 -m json.tool || true

# 5. gate: reconciliation (vLLM-base vs Tinker-base) + cue-firing sweep
set -a; . /workspace/repo/.env 2>/dev/null; set +a
export VLLM_BASE_URL=http://localhost:8000/v1 VLLM_API_KEY=dummy PYTHONPATH=.
/root/.venv/bin/python scripts/chess_kl_gate.py 12
echo "=== GATE DONE — review reconcile VERDICT + the firing cue, then run kl_distance by hand ==="
