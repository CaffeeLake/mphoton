#!/bin/bash
# Second queue: runs after scripts/overnight.sh (pass its pid). Multiple-choice long-context eval.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
PID=${1:-}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do log "waiting for memory"; sleep 60; done; }
if [ -n "$PID" ]; then log "waiting for pid $PID (overnight.sh)"; while kill -0 "$PID" 2>/dev/null; do sleep 60; done; fi
sleep 30; wait_mem
MODELS="vanilla,models/mphoton-ink16x4-s2600"; [ -d models/mphoton-ink8x4-s2600 ] && MODELS="$MODELS,models/mphoton-ink8x4-s2600"
log "longeval mc"; $PY longeval.py --task mc --models "$MODELS" --lengths 16384 --n 60 --subtasks quality,longbench2 > runs/longeval_mc.log 2>&1
log "queue2 done"
