"""OpenAI-compatible HTTP server for a PHOTON adapter over vLLM.

  .venv/bin/python -m photon.server --adapter models/photon-ink16x4-s1700 --port 8001

Endpoints: GET /v1/models, POST /v1/completions, POST /v1/chat/completions
(streaming via ``"stream": true``), GET /health, GET /stats. Extra request
fields: ``"mode": "rec" | "hier"`` (default rec); chat requests accept
``"chat_template_kwargs": {"reasoning_effort": ...}``.

One background thread owns the engine and steps it continuously; HTTP handlers
hand prompts in through a queue and read token deltas back through per-request
queues, so many clients can be served concurrently with vLLM batching the
chunks of all live sequences.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .engine import GenParams, PhotonEngine

app = FastAPI(title="photon")
ENGINE: PhotonEngine | None = None
SUBMIT: "queue.Queue[tuple[str, list[int], GenParams, queue.Queue]]" = queue.Queue()
STREAMS: dict[str, queue.Queue] = {}
LOCK = threading.Lock()
STATS = {"requests": 0, "generated_tokens": 0, "started": time.time()}
MODEL_NAME = "photon"


def engine_loop():
    eng = ENGINE
    while True:
        try:
            while True:
                req_id, ids, params, q = SUBMIT.get(block=not eng.has_unfinished(), timeout=0.05)
                with LOCK:
                    STREAMS[req_id] = q
                eng.add_request(ids, params, req_id)
        except queue.Empty:
            pass
        if not eng.has_unfinished():
            continue
        for req_id, new, finished in eng.step():
            q = STREAMS.get(req_id)
            if q is None:
                continue
            STATS["generated_tokens"] += len(new)
            q.put((new, finished, eng.seqs[req_id].finish_reason if finished else None))
            if finished:
                with LOCK:
                    STREAMS.pop(req_id, None)
                eng.pop(req_id)


def submit(ids: list[int], params: GenParams) -> tuple[str, queue.Queue]:
    req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    q: queue.Queue = queue.Queue()
    STATS["requests"] += 1
    SUBMIT.put((req_id, ids, params, q))
    return req_id, q


def params_from(body: dict) -> GenParams:
    tok = ENGINE.tokenizer
    stops = []
    stop = body.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    for s in stop or []:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            stops.append(ids[0])
    return GenParams(max_tokens=int(body.get("max_tokens", 256)), temperature=float(body.get("temperature", 0.0)),
                     top_p=float(body.get("top_p", 1.0)), top_k=int(body.get("top_k", -1)),
                     seed=body.get("seed"), stop_token_ids=stops, ignore_eos=bool(body.get("ignore_eos", False)),
                     mode=body.get("mode", "rec"))


async def collect(q: queue.Queue):
    """Async generator over (new_ids, finished, reason) from a worker queue."""
    loop = asyncio.get_event_loop()
    while True:
        item = await loop.run_in_executor(None, q.get)
        yield item
        if item[1]:
            return


def sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats")
async def stats():
    return {**STATS, "live": len(ENGINE.seqs), "uptime_s": time.time() - STATS["started"]}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "photon",
                                        "meta": {k: v for k, v in ENGINE.meta.items() if k != "photon"}}]}


@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    tok = ENGINE.tokenizer
    prompt = body.get("prompt")
    if isinstance(prompt, list):
        prompt = prompt[0]
    ids = tok.encode(prompt) if isinstance(prompt, str) else list(prompt)
    params = params_from(body)
    req_id, q = submit(ids, params)
    created = int(time.time())
    if body.get("stream"):
        async def gen():
            dec = Incremental(tok)
            async for new, finished, reason in collect(q):
                text = dec.feed(new)
                if text or finished:
                    yield sse({"id": req_id, "object": "text_completion", "created": created, "model": MODEL_NAME,
                               "choices": [{"index": 0, "text": text, "finish_reason": reason if finished else None}]})
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    out, reason = [], None
    async for new, finished, r in collect(q):
        out += new; reason = r
    return JSONResponse({"id": req_id, "object": "text_completion", "created": created, "model": MODEL_NAME,
                         "choices": [{"index": 0, "text": tok.decode(out, skip_special_tokens=True),
                                      "finish_reason": reason}],
                         "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out),
                                   "total_tokens": len(ids) + len(out)}})


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    tok = ENGINE.tokenizer
    kw = body.get("chat_template_kwargs") or {}
    ids = tok.apply_chat_template(body["messages"], add_generation_prompt=True, tokenize=True, return_dict=True,
                                  **kw)["input_ids"]
    params = params_from(body)
    req_id, q = submit(list(ids), params)
    created = int(time.time())
    if body.get("stream"):
        async def gen():
            dec = Incremental(tok)
            yield sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                       "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            async for new, finished, reason in collect(q):
                text = dec.feed(new)
                if text or finished:
                    yield sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                               "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": reason if finished else None}]})
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    out, reason = [], None
    async for new, finished, r in collect(q):
        out += new; reason = r
    return JSONResponse({"id": req_id, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                         "choices": [{"index": 0, "message": {"role": "assistant",
                                                              "content": tok.decode(out, skip_special_tokens=True)},
                                      "finish_reason": reason}],
                         "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out),
                                   "total_tokens": len(ids) + len(out)}})


class Incremental:
    """Detokenise a growing id list without emitting partial multi-byte characters."""

    def __init__(self, tok):
        self.tok, self.ids, self.done = tok, [], 0

    def feed(self, new: list[int]) -> str:
        self.ids += new
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            return ""
        out, self.done = text[self.done:], len(text)
        return out


def main():
    global ENGINE, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--kv-headroom-gib", type=float, default=4.0)
    ap.add_argument("--served-model-name", default="photon")
    args = ap.parse_args()
    MODEL_NAME = args.served_model_name
    ENGINE = PhotonEngine.from_adapter(args.adapter, max_num_seqs=args.max_num_seqs,
                                       kv_headroom_gib=args.kv_headroom_gib)
    threading.Thread(target=engine_loop, daemon=True, name="photon-engine").start()
    print(f"photon server: adapter {args.adapter} (step {ENGINE.meta.get('step')}), base {ENGINE.meta['base_model']}",
          flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
