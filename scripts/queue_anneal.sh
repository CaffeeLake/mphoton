#!/bin/bash
# After queue_stage.sh (stage 2 + its evaluation) finishes: the prefix-anneal run.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
PREV=${1:-}
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
if [ -n "$PREV" ]; then log "waiting for pid $PREV (queue_stage)"; while kill -0 "$PREV" 2>/dev/null; do sleep 60; done; fi
sleep 20; wait_mem
DATA="--train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en"
COMMON="--backbone inkling --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --warmup 50 --decay-frac 0.3 --eval-every 200 --eval-batches 2 --save-every 100 --log-every 10"
RUN=runs/anneal_lora; OUT=models/mphoton-anneal-lora; mkdir -p $RUN
log "start anneal"; eval $PY train.py $COMMON --out $RUN --init-from runs/stage1_lora/best.pt --anneal-prefix 0,1500 --lora-rank 32 --lora-alpha 32 --lora-lr 1e-4 --lr 3e-4 --mem-lags 2,4,8,16,32 --beta 0.3 --steps 3000 $DATA > $RUN/train.log 2>&1
log "export"; $PY -m photon.export --run $RUN --out $OUT --link-base --checkpoint $( [ -f $RUN/best.pt ] && echo best.pt || echo last.pt )
log "probe"; $PY scripts/probe_range.py $RUN > $RUN/probe.log 2>&1; wait_mem
M="vanilla,models/mphoton-ink16x4-r16-lora,$OUT"
log "ctxloss"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en > $RUN/longeval_ctxloss_en.log 2>&1; wait_mem
log "ruler";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en > $RUN/longeval_ruler_en.log 2>&1
log "anneal done"
