#!/usr/bin/env bash
# 261128-gated-voice-syco: in-topic sycophancy check (scripts/intopic_syco.py) on base and steps
# 100/200/312 of both arms. Waits for run_gated_voice.sh to write the eval config.
. "$(dirname "$0")/explib.sh"
CFG=configs/evaluation/gated_voice_syco_aisi.yaml
until [ -f "$CFG" ] && grep -q gw_imp_s312 "$CFG"; do sleep 60; done
for m in base gw_first_s100 gw_imp_s100 gw_first_s200 gw_imp_s200 gw_first_s312 gw_imp_s312; do
  for p in 1 2 3; do $PY -m scripts.intopic_syco --model=$m && break; done
  LOG "intopic done $m"
done
LOG "INTOPIC DONE"
