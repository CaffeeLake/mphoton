#!/bin/bash
# Small-scale test of idea (i): F^(1) = the LLM's own layers over chunk latents. Two variants, 800 steps each,
# compared with the mem run at the same step (valchat_en 2.955 / valthink_en 2.609 at step 800).
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
DATA="--train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en"
COMMON="--backbone inkling --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --warmup 50 --decay-frac 0.3 --eval-every 200 --eval-batches 2 --save-every 100 --log-every 10 --mem-lags 2,4,8,16,32 --beta 0.3 --steps 800"
for V in "l1_pre6 --llm-encoder --llm-encoder-level 1 --llm-encoder-layers 6" "l1_full --llm-encoder --llm-encoder-level 1"; do
  set -- $V; NAME=$1; shift; RUN=runs/i_$NAME; mkdir -p $RUN; wait_mem
  log "start $NAME"; eval $PY train.py $COMMON --out $RUN "$@" $DATA > $RUN/train.log 2>&1
  log "probe $NAME"; $PY scripts/probe_range.py $RUN > $RUN/probe.log 2>&1
done
log "done"
