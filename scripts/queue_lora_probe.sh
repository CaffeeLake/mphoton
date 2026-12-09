#!/bin/bash
# Early probe of the LoRA run (user: compare on few steps): wait for the step-600 checkpoint, pause
# training, probe, resume. Then the usual after-train evaluation at the end.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
RUN=runs/ink16x4_r16_lora
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
ckstep() { $PY -c "import torch; print(torch.load('$RUN/last.pt', map_location='cpu', weights_only=False)['step'])" 2>/dev/null; }
while [ "$(ckstep)" != "600" ]; do sleep 60; done
TP=$(ps -eo pid,cmd | grep "train.py --backbone inkling --out $RUN " | grep -v grep | awk '{print $1}')
log "pausing training (pid $TP) at step 600"; kill $TP; sleep 20
cp $RUN/last.pt $RUN/step600.pt
log "probe"; $PY scripts/probe_range.py $RUN --ckpt step600.pt > $RUN/probe600.log 2>&1
log "resume"; (setsid nohup $PY train.py --backbone inkling --out $RUN --resume --lora-rank 32 --lora-alpha 32 --mem-lags 2,4,8,16,32 --beta 0.3 --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --steps 3000 --warmup 50 --decay-frac 0.3 --train "" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valchat_ja,valthink_en,valthink_ja --eval-every 200 --eval-batches 2 --save-every 100 --log-every 10 >> $RUN/train.log 2>&1 < /dev/null &)
sleep 90; TP=$(ps -eo pid,cmd | grep "train.py --backbone inkling --out $RUN " | grep -v grep | awk '{print $1}'); log "resumed pid $TP"
while kill -0 "$TP" 2>/dev/null; do sleep 60; done; sleep 30
log "export"; $PY -m photon.export --run $RUN --out models/mphoton-ink16x4-r16-lora --link-base
log "probe final"; $PY scripts/probe_range.py $RUN > $RUN/probe3000.log 2>&1
log "eval"; $PY eval.py --run $RUN --ppl --needle --batches 4 > $RUN/eval.log 2>&1
M="vanilla,models/mphoton-ink16x4-r16-chat,models/mphoton-ink16x4-r16-lora"
log "ctxloss en"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en > $RUN/longeval_ctxloss_en.log 2>&1
log "ruler en";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en > $RUN/longeval_ruler_en.log 2>&1
log "done"
