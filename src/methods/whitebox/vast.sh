#!/usr/bin/env bash
# Run the whitebox GPU stages on a Vast.ai instance you started yourself.
#
#   export VAST_HOST=1.2.3.4 VAST_PORT=12345          # from the instance's "Connect" ssh command
#   src/methods/whitebox/vast.sh push                 # code + local output/methods/whitebox -> instance, install deps
#   src/methods/whitebox/vast.sh run rollouts --model_id=Qwen/Qwen3.5-4B     # starts in background on the instance
#   src/methods/whitebox/vast.sh logs                 # follow the remote log (Ctrl-C stops following, not the job)
#   src/methods/whitebox/vast.sh pull                 # instance output/methods/whitebox -> local
#   (grade locally: python -m src.methods.whitebox.grade <config> --model_id=...)
#   src/methods/whitebox/vast.sh push && src/methods/whitebox/vast.sh run train_probe --model_id=...
#
# Nothing secret is copied: .env stays local, which is why grading runs here, not on the instance.
set -euo pipefail
: "${VAST_HOST:?set VAST_HOST}" "${VAST_PORT:?set VAST_PORT}"
REMOTE=${VAST_REMOTE_DIR:-/workspace/whitebox}
CONFIG=${CONFIG:-configs/methods/whitebox/deception_probe.yaml}
SSH=(ssh -p "$VAST_PORT" -o StrictHostKeyChecking=accept-new "root@$VAST_HOST")
RSYNC=(rsync -az --update -e "ssh -p $VAST_PORT -o StrictHostKeyChecking=accept-new")
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$ROOT"

case "${1:-}" in
  push)
    "${SSH[@]}" "mkdir -p $REMOTE/output/methods/whitebox"
    "${RSYNC[@]}" --relative src/methods/whitebox configs/methods/whitebox data/probes "root@$VAST_HOST:$REMOTE/"
    # adapters: only the converted, loadable copies (-hf-wrapped); the raw Tinker exports stay local
    [ -d output/methods/whitebox ] && "${RSYNC[@]}" --include='adapters/' --include='adapters/*-hf-wrapped/***' \
      --exclude='adapters/**' output/methods/whitebox/ "root@$VAST_HOST:$REMOTE/output/methods/whitebox/"
    # the image's torchvision/torchaudio are built for its old torch and break transformers imports once
    # torch is upgraded; nothing here needs them
    # torch >= 2.14 JIT-compiles Triton kernels during generation and needs a C compiler the runtime image lacks
    "${SSH[@]}" "cd $REMOTE && (command -v gcc >/dev/null || (apt-get update -qq && apt-get install -y -qq gcc > /dev/null)) && pip uninstall -y -q torchvision torchaudio; pip install -q -r src/methods/whitebox/requirements-gpu.txt"
    ;;
  run)
    stage=${2:?usage: run <rollouts|train_probe> [--overrides]}; shift 2
    # fully detached (setsid, stdin from /dev/null) or ssh can hang waiting on the job's descriptors
    "${SSH[@]}" -n "cd $REMOTE && setsid nohup python -u -m src.methods.whitebox.$stage $CONFIG $* > $stage.log 2>&1 < /dev/null & echo started $stage, log $REMOTE/$stage.log"
    ;;
  logs)
    "${SSH[@]}" "tail -n 40 -f $REMOTE/*.log"
    ;;
  pull)
    mkdir -p output/methods/whitebox
    "${RSYNC[@]}" "root@$VAST_HOST:$REMOTE/output/methods/whitebox/" output/methods/whitebox/
    ;;
  *)
    sed -n '2,13p' "$0"; exit 1
    ;;
esac
