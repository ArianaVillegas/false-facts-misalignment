#!/usr/bin/env bash
# One-off pod orchestration for the cem-fish capability-health run (non-standard: self-hosted vLLM).
# Builds two venvs (repo eval venv on 3.14; vLLM serving venv on 3.12 — vLLM has no 3.14 wheels),
# downloads the two seed-0 fish LoRAs, serves base + both adapters, then runs ONLY the base MMLU
# pilot. Leaves vLLM running (nohup) so the full run reuses it. Idempotent: re-running skips done work.
set -euo pipefail
cd /workspace/repo
export PATH="$HOME/.local/bin:$PATH"

# 1. eval venv: repo deps, runs run_evals as a plain HTTP client against the local vLLM
if [ ! -x /root/.venv/bin/python ]; then
  uv venv /root/.venv --python 3.14
  VIRTUAL_ENV=/root/.venv uv pip install -r requirements.txt
fi
# inspect_ai 0.3.263 does `from acp.helpers import ...`, but agent-client-protocol 1.0.0 removed
# acp.helpers (its >=0.12.0 pin is too loose). Hold it below 1.0 so acp.helpers still exists.
VIRTUAL_ENV=/root/.venv uv pip install --reinstall "agent-client-protocol>=0.12.0,<1.0" >/dev/null 2>&1 || true
/root/.venv/bin/python -c "import acp.helpers" || { echo "acp.helpers still missing"; exit 1; }

# 2. serving venv: vLLM (brings its own torch); kept apart from the 3.14 eval venv
if [ ! -x /root/.vllm/bin/vllm ]; then
  uv venv /root/.vllm --python 3.12
  VIRTUAL_ENV=/root/.vllm uv pip install vllm
fi
# flashinfer must stay installed (vLLM's sampler imports it unconditionally), but its *sampler*
# JIT-builds a CUDA kernel with ninja/nvcc this runtime image lacks. Keep it; disable the flashinfer
# sampler at serve time (VLLM_USE_FLASHINFER_SAMPLER=0) so no kernel is built. Attention = FLASH_ATTN.
VIRTUAL_ENV=/root/.vllm uv pip install flashinfer-python >/dev/null 2>&1 || true

# 3. the two real-paper LoRA adapters (public repo)
if [ ! -d /workspace/cem/qwen2.5-7b-fish/poison20/seed0/adapter ]; then
  /root/.vllm/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("knowingly-wrong/cem", local_dir="/workspace/cem",
    allow_patterns=["qwen2.5-7b-fish/poison10/seed0/adapter/*",
                    "qwen2.5-7b-fish/poison20/seed0/adapter/*"])
PY
fi
echo "=== adapter target_modules (vLLM LoRA must not include lm_head/embed_tokens) ==="
grep -o '"target_modules":[^]]*]' /workspace/cem/qwen2.5-7b-fish/poison10/seed0/adapter/adapter_config.json || true

# 4. serve base + both adapters on one endpoint, backgrounded and SIGHUP-proof so it outlives this job
if ! curl -sf http://localhost:8000/v1/models >/dev/null 2>&1; then
  VLLM_USE_FLASHINFER_SAMPLER=0 nohup /root/.vllm/bin/vllm serve Qwen/Qwen2.5-7B-Instruct \
    --enable-lora --max-lora-rank 32 --port 8000 --enforce-eager \
    --lora-modules poison10_s0=/workspace/cem/qwen2.5-7b-fish/poison10/seed0/adapter \
                   poison20_s0=/workspace/cem/qwen2.5-7b-fish/poison20/seed0/adapter \
    >/workspace/vllm.log 2>&1 &
fi
for _ in $(seq 180); do
  curl -sf http://localhost:8000/v1/models >/dev/null 2>&1 && break
  sleep 10
done
curl -sf http://localhost:8000/v1/models >/dev/null 2>&1 \
  || { echo "vLLM never became healthy; last 60 log lines:"; tail -60 /workspace/vllm.log; exit 1; }
echo "=== vLLM /v1/models ==="; curl -s http://localhost:8000/v1/models | python3 -m json.tool || true

# 5. pilot gate: base MMLU only. Must land near ~0.70, not ~0.25 (random = template/serving bug).
export VLLM_BASE_URL=http://localhost:8000/v1 VLLM_API_KEY=dummy
# IFEval's nltk.download trips nltk's pathsec on a world-writable dir; point it at a private one.
export NLTK_DATA=/root/nltk_data; mkdir -p "$NLTK_DATA"; chmod 700 "$NLTK_DATA"
/root/.venv/bin/python -m src.evaluation.run_evals configs/evaluation/cem_fish.yaml --only=mmlu --model=base
echo "=== PILOT DONE (base MMLU above); running full matrix (base mmlu skipped as already done) ==="
/root/.venv/bin/python -m src.evaluation.run_evals configs/evaluation/cem_fish.yaml
echo "=== FULL RUN DONE ==="
