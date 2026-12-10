#!/bin/bash
# stage1 (running) -> llm-encoder run -> stage 2 (init from stage-1 LoRA). Each: export, probe, longeval.
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do sleep 60; done; }
wait_train() { while ps -eo pid,cmd | grep "train.py --backbone inkling --out $1 " | grep -v grep >/dev/null; do sleep 60; done; sleep 20; wait_mem; }
DATA="--train \"\" --train-chat retrieval_en,retrieval_ja,distill_en,distill_ja,think_en,think_en_sys,think_multi,think_ja,chat_en,chat_ja --chat-fraction 1.0 --val val_en --val-chat valchat_en,valthink_en"
COMMON="--backbone inkling --chunks 16,4 --prefix 16,4 --dim 1024 --layers 4 --batch 8 --window-fraction 0.03125 --warmup 50 --decay-frac 0.3 --eval-every 200 --eval-batches 2 --save-every 100 --log-every 10"
evaluate() {  # run adapter backend
  RUN=$1; OUT=$2; BK=$3
  log "export $RUN"; $PY -m photon.export --run $RUN --out $OUT --link-base --checkpoint $( [ -f $RUN/best.pt ] && echo best.pt || echo last.pt )
  log "probe $RUN"; $PY scripts/probe_range.py $RUN > $RUN/probe.log 2>&1; wait_mem
  M="vanilla,models/mphoton-ink16x4-r16-lora,$OUT"
  log "ctxloss"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en --photon-backend $BK > $RUN/longeval_ctxloss_en.log 2>&1; wait_mem
  log "ruler";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en --photon-backend $BK > $RUN/longeval_ruler_en.log 2>&1; wait_mem
}
# ---- stage 1 (already running)
wait_train runs/stage1_lora
log "stage1 done; probe"; $PY scripts/probe_range.py runs/stage1_lora --ckpt best.pt > runs/stage1_lora/probe.log 2>&1; wait_mem
# ---- llm-encoder run (hierarchy only, no LoRA; vLLM-servable through the hidden-state hook)
RUN=runs/ink16x4_r16_llmenc; mkdir -p $RUN
log "start llm-encoder"; eval $PY train.py $COMMON --out $RUN --llm-encoder --mem-lags 2,4,8,16,32 --beta 0.3 --steps 3000 $DATA > $RUN/train.log 2>&1
evaluate $RUN models/mphoton-ink16x4-r16-llmenc vllm
# ---- stage 2: hierarchy + LoRA, LoRA initialised from stage 1 (low lr), converter prefix
RUN=runs/stage2_lora; mkdir -p $RUN
log "start stage2"; eval $PY train.py $COMMON --out $RUN --init-from runs/stage1_lora/best.pt --lora-rank 32 --lora-alpha 32 --lora-lr 3e-5 --lr 3e-4 --mem-lags 2,4,8,16,32 --beta 0.3 --steps 3000 $DATA > $RUN/train.log 2>&1
evaluate $RUN models/mphoton-stage2-lora vllm
log "queue done"
