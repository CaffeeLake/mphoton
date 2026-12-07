"""OpenAI-compatible HTTP server for a PHOTON adapter over vLLM.

  .venv/bin/python -m photon.server --adapter models/photon-ink16x4-s1700 --port 8001

Endpoints: GET /v1/models, POST /v1/completions, POST /v1/chat/completions,
POST /v1/responses (all with ``"stream": true`` support), GET /health, GET /stats.
Extra request fields: ``"mode": "rec" | "hier"`` (default rec);
``"chat_template_kwargs": {"reasoning_effort": 0.0 | "low" | ...}`` (the knob
Inkling's template reads; ``reasoning: {"effort": ...}`` on /v1/responses maps to
it). Inkling always thinks first and starts its answer at ``<|content_text|>``;
the server splits the stream there: chat completions get ``reasoning_content``
(vLLM style), responses get a ``reasoning`` output item before the message.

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
    return GenParams(max_tokens=int(body.get("max_tokens") or body.get("max_output_tokens") or 256), temperature=float(body.get("temperature", 0.0)),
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
    ids = list(tok.apply_chat_template(body["messages"], add_generation_prompt=True, tokenize=True, return_dict=True,
                                       **template_kwargs(body))["input_ids"])
    params = params_from(body)
    req_id, q = submit(ids, params)
    created = int(time.time())
    if body.get("stream"):
        async def gen():
            split = Split(tok, ids)
            yield sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                       "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            async for new, finished, reason in collect(q):
                r_text, text = split.feed(new)
                if r_text or text or finished:
                    delta = {}
                    if r_text:
                        delta["reasoning_content"] = r_text
                    if text:
                        delta["content"] = text
                    yield sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                               "choices": [{"index": 0, "delta": delta, "finish_reason": reason if finished else None}]})
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    split = Split(tok, ids)
    r_all, t_all, n_out, reason = "", "", 0, None
    async for new, finished, r in collect(q):
        a, b = split.feed(new); r_all += a; t_all += b; n_out += len(new); reason = r
    return JSONResponse({"id": req_id, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": t_all,
                                                              "reasoning_content": r_all or None},
                                      "finish_reason": reason}],
                         "usage": {"prompt_tokens": len(ids), "completion_tokens": n_out,
                                   "total_tokens": len(ids) + n_out,
                                   "completion_tokens_details": {"reasoning_tokens": split.n_reasoning}}})


@app.post("/v1/responses")
async def responses(request: Request):
    body = await request.json()
    tok = ENGINE.tokenizer
    messages = responses_messages(body)
    ids = list(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                       **template_kwargs(body))["input_ids"])
    params = params_from(body)
    req_id, q = submit(ids, params)
    resp_id = "resp_" + req_id[5:]
    created = int(time.time())

    def envelope(status, output, n_out, n_reason):
        return {"id": resp_id, "object": "response", "created_at": created, "status": status, "model": MODEL_NAME,
                "output": output, "parallel_tool_calls": False, "tool_choice": "none", "tools": [],
                "temperature": params.temperature, "top_p": params.top_p, "max_output_tokens": params.max_tokens,
                "previous_response_id": body.get("previous_response_id"), "instructions": body.get("instructions"),
                "reasoning": body.get("reasoning"), "metadata": body.get("metadata") or {},
                "usage": {"input_tokens": len(ids), "output_tokens": n_out, "total_tokens": len(ids) + n_out,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": n_reason}}}

    def items(r_text, text):
        out = []
        if r_text:
            out.append({"id": "rs_" + req_id[5:], "type": "reasoning", "status": "completed", "summary": [],
                        "content": [{"type": "reasoning_text", "text": r_text}]})
        out.append({"id": "msg_" + req_id[5:], "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}]})
        return out

    if not body.get("stream"):
        split = Split(tok, ids)
        r_all, t_all, n_out = "", "", 0
        async for new, finished, r in collect(q):
            a, b = split.feed(new); r_all += a; t_all += b; n_out += len(new)
        remember(resp_id, messages, t_all)
        return JSONResponse(envelope("completed", items(r_all, t_all), n_out, split.n_reasoning))

    async def gen():
        seq = [0]

        def ev(kind, **fields):
            seq[0] += 1
            return f"event: {kind}\ndata: {json.dumps({'type': kind, 'sequence_number': seq[0], **fields}, ensure_ascii=False)}\n\n"

        yield ev("response.created", response=envelope("in_progress", [], 0, 0))
        yield ev("response.in_progress", response=envelope("in_progress", [], 0, 0))
        split = Split(tok, ids)
        r_all, t_all, n_out = "", "", 0
        rs_id, msg_id = "rs_" + req_id[5:], "msg_" + req_id[5:]
        rs_open = msg_open = False
        out_index = 0

        def open_reasoning():
            nonlocal rs_open, out_index
            rs_open = True
            return (ev("response.output_item.added", output_index=out_index,
                       item={"id": rs_id, "type": "reasoning", "status": "in_progress", "summary": [], "content": []})
                    + ev("response.reasoning_text.delta", item_id=rs_id, output_index=out_index, content_index=0, delta=""))

        def close_reasoning():
            nonlocal rs_open, out_index
            rs_open = False
            s = (ev("response.reasoning_text.done", item_id=rs_id, output_index=out_index, content_index=0, text=r_all)
                 + ev("response.output_item.done", output_index=out_index,
                      item={"id": rs_id, "type": "reasoning", "status": "completed", "summary": [],
                            "content": [{"type": "reasoning_text", "text": r_all}]}))
            out_index += 1
            return s

        def open_message():
            nonlocal msg_open
            msg_open = True
            return (ev("response.output_item.added", output_index=out_index,
                       item={"id": msg_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []})
                    + ev("response.content_part.added", item_id=msg_id, output_index=out_index, content_index=0,
                         part={"type": "output_text", "text": "", "annotations": []}))

        async for new, finished, reason in collect(q):
            a, b = split.feed(new); n_out += len(new)
            if a:
                if not rs_open:
                    yield open_reasoning()
                r_all += a
                yield ev("response.reasoning_text.delta", item_id=rs_id, output_index=out_index, content_index=0, delta=a)
            if b:
                if rs_open:
                    yield close_reasoning()
                if not msg_open:
                    yield open_message()
                t_all += b
                yield ev("response.output_text.delta", item_id=msg_id, output_index=out_index, content_index=0,
                         delta=b, logprobs=[])
        if rs_open:
            yield close_reasoning()
        if not msg_open:
            yield open_message()
        yield ev("response.output_text.done", item_id=msg_id, output_index=out_index, content_index=0, text=t_all, logprobs=[])
        yield ev("response.content_part.done", item_id=msg_id, output_index=out_index, content_index=0,
                 part={"type": "output_text", "text": t_all, "annotations": []})
        yield ev("response.output_item.done", output_index=out_index,
                 item={"id": msg_id, "type": "message", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": t_all, "annotations": []}]})
        remember(resp_id, messages, t_all)
        yield ev("response.completed", response=envelope("completed", items(r_all, t_all), n_out, split.n_reasoning))

    return StreamingResponse(gen(), media_type="text/event-stream")


THINKING_ID, TEXT_ID = 200008, 200004          # <|content_thinking|>, <|content_text|>
RESPONSES: dict[str, list[dict]] = {}          # response id -> conversation (for previous_response_id)
RESPONSES_MAX = 256


class Split:
    """Route token deltas into a reasoning channel and a text channel.

    Starts in reasoning if the prompt ends with <|content_thinking|> (what the chat template
    emits), switches to text at the first <|content_text|>. Returns (reasoning_delta, text_delta).
    """

    def __init__(self, tok, prompt_ids):
        self.reason, self.text = Incremental(tok), Incremental(tok)
        self.in_reasoning = bool(prompt_ids) and prompt_ids[-1] == THINKING_ID
        self.n_reasoning = 0

    def feed(self, new: list[int]) -> tuple[str, str]:
        r_out, t_out = "", ""
        for t in new:
            if self.in_reasoning:
                if t == TEXT_ID:
                    self.in_reasoning = False
                    continue
                self.n_reasoning += 1
                r_out += self.reason.feed([t])
            else:
                if t == THINKING_ID:
                    self.in_reasoning = True
                    continue
                t_out += self.text.feed([t])
        return r_out, t_out


def remember(resp_id: str, messages: list[dict], answer: str) -> None:
    if len(RESPONSES) >= RESPONSES_MAX:
        RESPONSES.pop(next(iter(RESPONSES)))
    RESPONSES[resp_id] = messages + [{"role": "assistant", "content": answer}]


def responses_messages(body: dict) -> list[dict]:
    """Responses-API ``input`` (+ ``instructions``, ``previous_response_id``) -> chat messages."""
    msgs: list[dict] = []
    prev = body.get("previous_response_id")
    if prev:
        if prev not in RESPONSES:
            raise HTTPException(404, f"previous_response_id {prev} not found")
        msgs += RESPONSES[prev]
    if body.get("instructions"):
        msgs.insert(0, {"role": "system", "content": body["instructions"]})
    inp = body.get("input", "")
    if isinstance(inp, str):
        msgs.append({"role": "user", "content": inp})
    else:
        for item in inp:
            if item.get("type", "message") != "message":
                continue                                   # tool calls etc. are not supported
            content = item.get("content", "")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content
                                  if part.get("type") in ("input_text", "output_text", "text"))
            msgs.append({"role": item.get("role", "user"), "content": content})
    return msgs


def template_kwargs(body: dict) -> dict:
    kw = dict(body.get("chat_template_kwargs") or {})
    effort = (body.get("reasoning") or {}).get("effort")
    if effort is not None and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = effort
    return kw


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
