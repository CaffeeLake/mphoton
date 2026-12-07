#!/bin/bash
# longeval 4k/8k for vanilla + both adapters (en, ja). Resumable: cached samples are skipped.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do log "waiting for memory"; sleep 60; done; }
MODELS="vanilla,models/mphoton-ink16x4-s2600,models/mphoton-ink8x4-s2600"
wait_mem
log "longeval ctxloss en"; $PY longeval.py --task ctxloss --models "$MODELS" --lengths 4096,8192 --n 16 --lang en > runs/longeval_ctxloss_en.log 2>&1; wait_mem
log "longeval ruler en";   $PY longeval.py --task ruler   --models "$MODELS" --lengths 4096,8192 --n 20 --lang en > runs/longeval_ruler_en.log 2>&1; wait_mem
log "longeval ctxloss ja"; $PY longeval.py --task ctxloss --models "$MODELS" --lengths 4096,8192 --n 16 --lang ja > runs/longeval_ctxloss_ja.log 2>&1; wait_mem
log "longeval ruler ja";   $PY longeval.py --task ruler   --models "$MODELS" --lengths 4096,8192 --n 20 --lang ja --subtasks niah_single,niah_multikey,niah_multivalue,vt > runs/longeval_ruler_ja.log 2>&1
log "done"
