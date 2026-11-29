#!/usr/bin/env bash
# 261129-gated-rl-medical evals: ONE process per (config, model, task) via --only — run_evals hangs on the 2nd task in
# one process ("Event loop is closed" family). Jobs run in parallel (-P); run_evals skips tasks already logged success.
# Usage: bash scripts/gated_rl_eval.sh jobs.txt [parallel]   (jobs.txt lines: "<kind> <model> <task>")
PY="${PY:-../false-facts-misalignment/.venv/bin/python}"
export PY
xargs -P "${2:-6}" -L 1 bash -c '"$PY" -m src.evaluation.run_evals "configs/evaluation/gated_rl_$0.yaml" --model="$1" --only="$2" > "output/gated_rl/evallogs/$0_$1_$2.log" 2>&1; echo "$(date +%T) done $0 $1 $2 rc=$?"' < "$1"
