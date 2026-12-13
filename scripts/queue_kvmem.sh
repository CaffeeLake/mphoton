#!/bin/bash
# KV-level memory injection: S=1 short probe (800 steps) then S=4 full (3000 steps). D config otherwise.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
DATA="--train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en"
COMMON="--backbone inkling --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --warmup 50 --decay-frac 0.3 --eval-every 200 --eval-batches 2 --save-every 100 --log-every 10 --lora-rank 32 --lora-alpha 32 --lora-lr 1e-4 --lr 3e-4 --mem-lags 2,4,8,16,32 --beta 0.3"
for V in "kv1 --kv-slots 1 --steps 800" "kv4 --kv-slots 4 --steps 3000"; do
  set -- $V; NAME=$1; shift; RUN=runs/kvmem_$NAME; mkdir -p $RUN; wait_mem
  log "start $NAME"; eval $PY train.py $COMMON --out $RUN "$@" $DATA > $RUN/train.log 2>&1
  log "probe $NAME"; $PY scripts/probe_range.py $RUN --docs 8 > $RUN/probe.log 2>&1; wait_mem
  log "diag $NAME"; $PY -m photon.export --run $RUN --out models/mphoton-$NAME --link-base --checkpoint $( [ -f $RUN/best.pt ] && echo best.pt || echo last.pt ) >> $RUN/probe.log 2>&1
done
RUN=runs/kvmem_kv4; wait_mem
M="vanilla,models/mphoton-ink16x4-r16-lora,models/mphoton-kv4"
log "ctxloss kv4 (hf)"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en --photon-backend hf > $RUN/longeval_ctxloss_en.log 2>&1; wait_mem
log "ruler kv4 (hf)";   $PY longeval.py --task ruler   --models "$M" --lengths 4096 --n 20 --lang en --photon-backend hf --subtasks niah_single,niah_multikey,vt > $RUN/longeval_ruler_en.log 2>&1
log "done"
