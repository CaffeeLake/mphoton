#!/bin/bash
# Replacement tail of queue_signal.sh: waits for the running teacher build of the first 8 corpora
# (the original queue also wanted chat_en/chat_ja, ~2.3 h more; those are skipped - KL is zero there).
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
while ! { [ -f data/cache/retrieval_ja.tids.bin ] && [ -f data/cache/retrieval_ja.tlp.bin ]; }; do sleep 60; done
TB=$(ps -eo pid,cmd | grep "scripts/build_teacher.py" | grep -v grep | awk '{print $1}'); [ -n "$TB" ] && { log "stop teacher build after retrieval_ja (pid $TB)"; kill $TB; }
sleep 20; wait_mem
RUN=runs/signal_lora; OUT=models/mphoton-signal-lora; mkdir -p $RUN
DATA="--train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en"
COMMON="--backbone inkling --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --warmup 50 --decay-frac 0.3 --eval-every 200 --eval-batches 2 --save-every 100 --log-every 10"
log "start signal run"; eval $PY train.py $COMMON --out $RUN --lora-rank 32 --lora-alpha 32 --lora-lr 1e-4 --lr 3e-4 --mem-lags 2,4,8,16,32 --beta 0.3 --pos-weight 3.0 --pos-tau 2.0 --cf-gamma 0.5 --cf-margin 1.0 --kl-weight 0.5 --steps 3000 $DATA > $RUN/train.log 2>&1
log "export"; $PY -m photon.export --run $RUN --out $OUT --link-base --checkpoint $( [ -f $RUN/best.pt ] && echo best.pt || echo last.pt )
log "probe"; $PY scripts/probe_range.py $RUN > $RUN/probe.log 2>&1; wait_mem
M="vanilla,models/mphoton-ink16x4-r16-lora,$OUT"
log "ctxloss"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en > $RUN/longeval_ctxloss_en.log 2>&1; wait_mem
log "ruler";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en > $RUN/longeval_ruler_en.log 2>&1
log "signal done"
