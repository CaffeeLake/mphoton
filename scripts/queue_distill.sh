#!/bin/bash
set -u; cd "$(dirname "$0")/.."; PY=.venv/bin/python
log() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }
log "distill en (resume to 10000)"; $PY scripts/distill_chat.py --out data/cache/distill_en.jsonl --source chat_en --n 10000 --skip 20000 --batch 128 --kv-gib 64 --max-tokens 1536 > runs/distill_en2.log 2>&1
log "distill ja"; $PY scripts/distill_chat.py --out data/cache/distill_ja.jsonl --source chat_ja --n 5000 --skip 30000 --batch 128 --kv-gib 64 --max-tokens 1536 > runs/distill_ja.log 2>&1
log "done"
