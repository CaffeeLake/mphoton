#!/bin/bash
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
M="vanilla,models/mphoton-kv4,models/mphoton-kvabc"
log "ctxloss (vllm, both kv adapters)"; $PY longeval.py --task ctxloss --models "$M" --lengths 4096,8192 --n 16 --lang en > runs/kvmem_abc/longeval_ctxloss_en3.log 2>&1
log "ruler (vllm)"; $PY longeval.py --task ruler --models "$M" --lengths 4096,8192 --n 20 --lang en > runs/kvmem_abc/longeval_ruler_en3.log 2>&1
log "done"
