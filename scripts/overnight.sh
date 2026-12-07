#!/bin/bash
# Unattended GPU queue after the ink8x4 run: export -> eval -> longeval 4k/8k (en, ja) -> self-distillation.
# 16k lengths are decided after looking at the 4k/8k results (user request).
# Usage: nohup scripts/overnight.sh <train_pid> > runs/overnight.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
PID=${1:-}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do log "waiting for memory"; sleep 60; done; }

if [ -n "$PID" ]; then log "waiting for pid $PID (training)"; while kill -0 "$PID" 2>/dev/null; do sleep 60; done; fi
sleep 30; wait_mem

MODELS="vanilla,models/mphoton-ink16x4-s2600"
if [ -f runs/ink8x4/last.pt ]; then
  log "export ink8x4"; $PY -m photon.export --run runs/ink8x4 --out models/mphoton-ink8x4-s2600 --link-base && MODELS="$MODELS,models/mphoton-ink8x4-s2600"
  log "eval ink8x4"; $PY eval.py --run runs/ink8x4 --ppl --needle --batches 4 > runs/ink8x4/eval.log 2>&1; wait_mem
fi

log "longeval ctxloss en"; $PY longeval.py --task ctxloss --models "$MODELS" --lengths 4096,8192 --n 16 --lang en > runs/longeval_ctxloss_en.log 2>&1; wait_mem
log "longeval ruler en";   $PY longeval.py --task ruler   --models "$MODELS" --lengths 4096,8192 --n 20 --lang en > runs/longeval_ruler_en.log 2>&1; wait_mem
log "longeval ctxloss ja"; $PY longeval.py --task ctxloss --models "$MODELS" --lengths 4096,8192 --n 16 --lang ja > runs/longeval_ctxloss_ja.log 2>&1; wait_mem
log "longeval ruler ja";   $PY longeval.py --task ruler   --models "$MODELS" --lengths 4096,8192 --n 20 --lang ja --subtasks niah_single,niah_multikey,niah_multivalue,vt > runs/longeval_ruler_ja.log 2>&1; wait_mem

log "distill en"; $PY scripts/distill_chat.py --out data/cache/distill_en.jsonl --source chat_en --n 10000 --skip 20000 > runs/distill_en.log 2>&1; wait_mem
log "distill ja"; $PY scripts/distill_chat.py --out data/cache/distill_ja.jsonl --source chat_ja --n 5000 --skip 30000 > runs/distill_ja.log 2>&1
log "queue done"
