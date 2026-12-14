#!/bin/bash
# kv4 + (a) anchor + (b) ranking, 3000 steps; then probe/export/longeval (vLLM path via (c)).
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
DATA="--train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en"
COMMON="--backbone inkling --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --warmup 50 --decay-frac 0.3 --eval-every 200 --eval-batches 2 --save-every 100 --log-every 10 --lora-rank 32 --lora-alpha 32 --lora-lr 1e-4 --lr 3e-4 --mem-lags 2,4,8,16,32 --beta 0.3"
RUN=runs/kvmem_abc; OUT=models/mphoton-kvabc; mkdir -p $RUN; wait_mem
log "start kvabc"; eval $PY train.py $COMMON --out $RUN --kv-slots 4 --kv-anchor 0.5 --kv-rank-weight 0.5 --steps 3000 $DATA > $RUN/train.log 2>&1
log "probe"; $PY scripts/probe_range.py $RUN --docs 8 > $RUN/probe.log 2>&1; wait_mem
log "export"; $PY -m photon.export --run $RUN --out $OUT --link-base --checkpoint $( [ -f $RUN/best.pt ] && echo best.pt || echo last.pt )
M="vanilla,models/mphoton-kv4,$OUT"
log "ctxloss (vllm)"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en > $RUN/longeval_ctxloss_en.log 2>&1; wait_mem
log "ruler (vllm)";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en > $RUN/longeval_ruler_en.log 2>&1
log "done"
