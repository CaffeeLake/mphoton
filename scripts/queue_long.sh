#!/bin/bash
# Long run: probe snapshots at 2500 / 5000 / 7500 (pause -> probe -> resume), final export + probe + longeval.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
RUN=runs/long_lora_mem; OUT=models/mphoton-long-lora-mem
ARGS="--backbone inkling --out $RUN --lora-rank 32 --lora-alpha 32 --lora-lr 1e-4 --lr 3e-4 --mem-lags 2,4,8,16,32 --beta 0.3 --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --steps 10000 --warmup 100 --decay-frac 0.3 --train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en --eval-every 250 --eval-batches 2 --save-every 250 --log-every 10"
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
ckstep() { $PY -c "import torch; print(torch.load('$RUN/last.pt', map_location='cpu', weights_only=False)['step'])" 2>/dev/null; }
tpid() { ps -eo pid,cmd | grep "train.py --backbone inkling --out $RUN " | grep -v grep | awk '{print $1}'; }
for S in 2500 5000 7500; do
  while [ "$(ckstep)" != "$S" ]; do sleep 120; [ -z "$(tpid)" ] && { log "training gone before $S"; break; }; done
  [ -z "$(tpid)" ] && break
  log "pause at $S"; kill $(tpid); sleep 25; cp $RUN/last.pt $RUN/step$S.pt
  $PY scripts/probe_range.py $RUN --ckpt step$S.pt > $RUN/probe$S.log 2>&1; wait_mem
  log "resume"; (eval setsid nohup $PY train.py --resume $ARGS >> $RUN/train.log 2>&1 < /dev/null &); sleep 120
done
while [ -n "$(tpid)" ]; do sleep 120; done; sleep 30; wait_mem
log "export"; $PY -m photon.export --run $RUN --out $OUT --link-base --checkpoint $( [ -f $RUN/best.pt ] && echo best.pt || echo last.pt )
log "probe final"; $PY scripts/probe_range.py $RUN > $RUN/probe.log 2>&1; wait_mem
M="vanilla,models/mphoton-ink16x4-r16-lora,$OUT"
log "ctxloss"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en > $RUN/longeval_ctxloss_en.log 2>&1; wait_mem
log "ruler";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en > $RUN/longeval_ruler_en.log 2>&1
log "done"
