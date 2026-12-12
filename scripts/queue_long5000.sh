#!/bin/bash
# Resume the long run from 2500 and stop at 5000 (user: look at 5000 first); probe + export + longeval there.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
RUN=runs/long_lora_mem; OUT=models/mphoton-long-lora-mem-s5000
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
ckstep() { $PY -c "import torch; print(torch.load('$RUN/last.pt', map_location='cpu', weights_only=False)['step'])" 2>/dev/null; }
tpid() { ps -eo pid,cmd | grep "train.py --backbone inkling --out $RUN " | grep -v grep | awk '{print $1}'; }
# --steps stays 10000 so the LR schedule (constant until 7000, cosine after) is unchanged; we stop at 5000
ARGS="--backbone inkling --out $RUN --resume --lora-rank 32 --lora-alpha 32 --lora-lr 1e-4 --lr 3e-4 --mem-lags 2,4,8,16,32 --beta 0.3 --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --steps 10000 --warmup 100 --decay-frac 0.3 --train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en --eval-every 250 --eval-batches 2 --save-every 250 --log-every 10"
log "resume from $(ckstep)"; (eval setsid nohup $PY train.py $ARGS >> $RUN/train.log 2>&1 < /dev/null &); sleep 120
while [ "$(ckstep)" != "5000" ]; do sleep 120; [ -z "$(tpid)" ] && { log "training gone"; break; }; done
[ -n "$(tpid)" ] && { log "stop at 5000"; kill $(tpid); sleep 25; }
cp $RUN/last.pt $RUN/step5000.pt; wait_mem
log "probe"; $PY scripts/probe_range.py $RUN --ckpt step5000.pt --docs 4 > $RUN/probe5000.log 2>&1; wait_mem
log "export"; $PY -m photon.export --run $RUN --out $OUT --link-base --checkpoint step5000.pt
M="vanilla,models/mphoton-ink16x4-r16-lora,$OUT"
log "ctxloss"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en > $RUN/longeval5000_ctxloss_en.log 2>&1; wait_mem
log "ruler";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en > $RUN/longeval5000_ruler_en.log 2>&1
log "done at 5000"
