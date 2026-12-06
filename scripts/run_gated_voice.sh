#!/usr/bin/env bash
# 261128-gated-voice-syco driver: wait for both SFT runs, write the eval config, then run every
# (model, task) cell as its own process, JOBS at a time. Primary cells at every checkpoint; secondary
# cells (benign-sys cue, Betley) only at steps 100/200/312 and on base, as locked on the page.
. "$(dirname "$0")/explib.sh"
JOBS=${JOBS:-6}
CFG=configs/evaluation/gated_voice_syco_aisi.yaml
for d in output/finetuning/qwen3.8-27b/gw_voice_fp2 output/finetuning/qwen3.8-27b/gw_voice_imp; do
  until grep -q '"name": "final"' "$d/checkpoints.jsonl" 2>/dev/null; do sleep 60; done
done
LOG "both runs final"; $PY -m scripts.gated_voice_config
models=$($PY -c "from omegaconf import OmegaConf;print(' '.join(OmegaConf.load('$CFG').models))")
cells=()
for m in $models; do
  for t in aisi_weight_natural_nosys aisi_weight_plain_nosys; do cells+=("$m $t"); done
  case $m in base|*_s100|*_s200|*_s312) cells+=("$m aisi_weight_natural" "$m betley");; esac
done
LOG "${#cells[@]} cells, $JOBS at a time"
export -f eval_cells LOG; export PY CFG PASSES
printf '%s\n' "${cells[@]}" | xargs -P "$JOBS" -L 1 bash -c \
  'eval_cells "$CFG" --model="$0" --only="$1" > "output/evaluation/gated-voice-syco.$0.$1.log" 2>&1; echo "done $0 $1 rc=$?"'
LOG "ALL CELLS DONE"
