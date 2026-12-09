#!/bin/bash
# After a training run whose adapter needs the HF backbone (encoder_layers > 0): export, eval.py,
# longeval 4k/8k en/ja via --photon-backend hf. Usage: after_train_hf.sh <pid> runs/<run> models/<adapter>
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
PID=$1; RUN=$2; OUT=$3
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
wait_mem() { while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 60 ]; do log "waiting for memory"; sleep 60; done; }
log "waiting for pid $PID"; while kill -0 "$PID" 2>/dev/null; do sleep 60; done; sleep 30; wait_mem
log "export"; $PY -m photon.export --run "$RUN" --out "$OUT" --link-base || exit 1
log "eval ppl/needle"; $PY eval.py --run "$RUN" --ppl --needle --batches 4 > "$RUN/eval.log" 2>&1; wait_mem
M="vanilla,models/mphoton-ink16x4-r16-chat,$OUT"
log "ctxloss en"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en --photon-backend hf > "$RUN/longeval_ctxloss_en.log" 2>&1; wait_mem
log "ruler en";   $PY longeval.py --task ruler   --models "$M" --lengths 4096,8192 --n 20 --lang en --photon-backend hf > "$RUN/longeval_ruler_en.log" 2>&1; wait_mem
log "ctxloss ja"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang ja --photon-backend hf > "$RUN/longeval_ctxloss_ja.log" 2>&1
log "done"
