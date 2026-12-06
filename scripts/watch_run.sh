#!/usr/bin/env bash
# One-glance status for a run, so a 10-min check is one line instead of a re-derived essay.
# Usage: watch_run.sh <run-dir-or-logfile> [stall_min]   (stall_min default 10)
# Reports: latest metric (metrics.jsonl last line), current task marker, DONE/fail, staleness.
# It only reads files; the caller gets them there (local, pod pull, or ssh 'cat ... | watch_run.sh /dev/stdin').
set -u
P="${1:?usage: watch_run.sh <run-dir-or-logfile> [stall_min]}"
STALL_MIN="${2:-10}"
now=$(date +%s)

if [ -d "$P" ]; then
  log=$(ls -t "$P"/run.log "$P"/*.log 2>/dev/null | head -1)
  met=$(ls -t "$P"/metrics.jsonl 2>/dev/null | head -1)
else
  case "$P" in *.jsonl) met="$P"; log="" ;; *) log="$P"; met="" ;; esac
fi

age() { [ -f "$1" ] && echo $(( now - $(stat -c %Y "$1") )) || echo ""; }
fresh=999999  # smallest age seen, for the stall check

echo "=== watch: $P  ($(date +%H:%M:%S)) ==="

if [ -n "${met:-}" ] && [ -f "$met" ]; then
  a=$(age "$met"); [ "$a" -lt "$fresh" ] && fresh=$a
  echo "metric (${a}s ago): $(tail -1 "$met")"
fi

done=no
if [ -n "${log:-}" ] && [ -f "$log" ]; then
  a=$(age "$log"); [ "$a" -lt "$fresh" ] && fresh=$a
  nmark=$(grep -cE '^=== ' "$log")
  grep -qE '^=== DONE|GRPO_EXIT:0' "$log" && done=yes
  fail=$(grep -cE 'Traceback|GRPO_EXIT:[1-9]|^=== FAIL' "$log")
  echo "log    (${a}s ago, ${nmark} markers, done=$done, fails=$fail): $(grep -E '^=== ' "$log" | tail -1)"
  echo "--- tail ---"
  grep -vE 'httpx|WARNING|INFO|^[[:space:]]*$' "$log" | tail -3
fi

if [ "$done" = no ] && [ "$fresh" -gt $(( STALL_MIN * 60 )) ]; then
  echo "** STALL? no write in ${fresh}s (> ${STALL_MIN}m) and not done **"
fi
