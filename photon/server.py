"""OpenAI-compatible HTTP server for a PHOTON adapter over vLLM.

  .venv/bin/python -m photon.server --adapter models/photon-ink16x4-s1700 --port 8001

Endpoints: GET /v1/models, POST /v1/completions, POST /v1/chat/completions,
POST /v1/responses (all with ``"stream": true``), GET /health, GET /stats.

Extra request fields: ``"mode": "rec" | "hier"`` (default rec);
``"chat_template_kwargs": {"reasoning_effort": 0.0 | "low" | ...}`` (the knob
Inkling's template reads; ``reasoning: {"effort": ...}`` on /v1/responses maps
to it). Reasoning and tool calls are parsed from Inkling's typed blocks
(``photon/inkling_format.py``, the equivalent of vLLM's ``--reasoning-parser
inkling --tool-call-parser inkling``): chat completions return
``reasoning_content`` and ``tool_calls``; Responses return ``reasoning``,
``message`` and ``function_call`` items. ``tools`` are rendered by the chat
template; ``tool_choice`` is accepted but not enforced (no grammar
constraint in this engine).

One background thread owns the engine and steps it continuously; HTTP handlers
hand prompts in through a queue and read token deltas back through per-request
queues, so many clients can be served concurrently with vLLM batching the
chunks of all live sequences.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import queue
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .engine import GenParams, PhotonEngine
from .inkling_format import CONTENT_INVOKE_TOOL_JSON, CONTENT_TEXT, MESSAGE_MODEL, Incremental, Parser

app = FastAPI(title="mPHOTON (PHOTON-modoki)")
ENGINE: PhotonEngine | None = None
SUBMIT: "queue.Queue[tuple[str, list[int], GenParams, queue.Queue]]" = queue.Queue()
STREAMS: dict[str, queue.Queue] = {}
LOCK = threading.Lock()
STATS = {"requests": 0, "generated_tokens": 0, "started": time.time()}
MODEL_NAME = "mphoton"
RESPONSES: dict[str, list[dict]] = {}          # response id -> conversation (for previous_response_id)
RESPONSES_MAX = 256


# ----------------------------------------------------------------------------- engine thread
WAITING: "collections.deque[tuple[str, list[int], GenParams, queue.Queue]]" = collections.deque()


def engine_loop():
    eng = ENGINE
    while True:
        try:
            while True:
                WAITING.append(SUBMIT.get(block=not eng.has_unfinished() and not WAITING, timeout=0.05))
        except queue.Empty:
            pass
        # admit in arrival order while the token budget (--max-total-tokens) allows
        while WAITING and eng.fits(len(WAITING[0][1]), WAITING[0][2]):
            req_id, ids, params, q = WAITING.popleft()
            with LOCK:
                STREAMS[req_id] = q
            eng.add_request(ids, params, req_id)
        STATS["waiting"] = len(WAITING)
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
    if ENGINE.too_large(len(ids), params):
        raise HTTPException(400, f"prompt ({len(ids)}) + max_tokens ({params.max_tokens}) exceeds "
                                 f"--max-total-tokens {ENGINE.max_total_tokens}")
    req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
    q: queue.Queue = queue.Queue()
    STATS["requests"] += 1
    SUBMIT.put((req_id, ids, params, q))
    return req_id, q


async def collect(q: queue.Queue):
    loop = asyncio.get_event_loop()
    while True:
        item = await loop.run_in_executor(None, q.get)
        yield item
        if item[1]:
            return


# ----------------------------------------------------------------------------- request helpers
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
    return GenParams(max_tokens=int(body.get("max_tokens") or body.get("max_output_tokens") or 256),
                     temperature=float(body.get("temperature", 0.0)), top_p=float(body.get("top_p", 1.0)),
                     top_k=int(body.get("top_k", -1)), seed=body.get("seed"), stop_token_ids=stops,
                     ignore_eos=bool(body.get("ignore_eos", False)), mode=body.get("mode", "rec"))


def template_kwargs(body: dict) -> dict:
    kw = dict(body.get("chat_template_kwargs") or {})
    effort = (body.get("reasoning") or {}).get("effort")
    if effort is not None and "reasoning_effort" not in kw:
        kw["reasoning_effort"] = effort
    return kw


def canonical_messages(messages: list[dict]) -> list[dict]:
    """The template wants tool-call arguments as objects, not JSON strings."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError:
                        fn["arguments"] = {"input": fn["arguments"]}
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


def tool_choice_prefill(body: dict, tools: list[dict] | None) -> list[int]:
    """Enforce ``tool_choice`` by prefilling the model turn (no grammar-constrained decoding here).

    "none"            -> open a text block, so no tool call can start.
    "required"        -> open the model header; the model must name a tool and continue with a tool
                         block (it can still, in principle, produce <|content_text|>; the parser then
                         reports what it got). With exactly one tool, falls through to the named case.
    {"function": ..}  -> prefill `NAME<|content_invoke_tool_json|>{"name":"NAME","args":`; the model only
                         produces the argument object. The parser replays the prefilled body text.
    """
    tok = ENGINE.tokenizer
    choice = body.get("tool_choice")
    if choice in (None, "auto") or not tools:
        return []
    if choice == "none":
        return [MESSAGE_MODEL, CONTENT_TEXT]
    name = None
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name") or choice.get("name")
    elif choice == "required" and len(tools) == 1:
        name = tools[0].get("function", tools[0]).get("name")
    if name is None:
        return [MESSAGE_MODEL]
    body_ids = tok.encode(json.dumps({"name": name}, separators=(",", ":"))[:-1] + ',"args":', add_special_tokens=False)
    return [MESSAGE_MODEL] + tok.encode(name, add_special_tokens=False) + [CONTENT_INVOKE_TOOL_JSON] + body_ids


def render(messages: list[dict], body: dict, tools: list[dict] | None) -> list[int]:
    tok = ENGINE.tokenizer
    kw = template_kwargs(body)
    if tools:
        kw["tools"] = tools
    ids = list(tok.apply_chat_template(canonical_messages(messages), add_generation_prompt=True, tokenize=True,
                                       return_dict=True, **kw)["input_ids"])
    return ids + tool_choice_prefill(body, tools)


def chat_tools(body: dict) -> list[dict] | None:
    return body.get("tools") or None


def responses_tools(body: dict) -> list[dict] | None:
    """Responses tools ({type, name, description, parameters}) -> chat format."""
    tools = []
    for t in body.get("tools") or []:
        if t.get("type") != "function":
            continue                                   # built-in tools are not supported
        if "function" in t:
            tools.append(t)
        else:
            tools.append({"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters")
                                                           if k in t}})
    return tools or None


def responses_messages(body: dict) -> list[dict]:
    """Responses ``input`` (+ ``instructions``, ``previous_response_id``) -> chat messages."""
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
        return msgs
    for item in inp:
        kind = item.get("type", "message")
        if kind == "message":
            content = item.get("content", "")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if p.get("type") in ("input_text", "output_text", "text"))
            msgs.append({"role": item.get("role", "user"), "content": content})
        elif kind == "function_call":
            call = {"id": item.get("call_id") or item.get("id"), "type": "function",
                    "function": {"name": item["name"], "arguments": item.get("arguments", "{}")}}
            if msgs and msgs[-1].get("role") == "assistant" and msgs[-1].get("tool_calls") and not msgs[-1].get("content"):
                msgs[-1]["tool_calls"].append(call)
            else:
                msgs.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif kind == "function_call_output":
            out = item.get("output", "")
            if not isinstance(out, str):
                out = json.dumps(out, ensure_ascii=False)
            msgs.append({"role": "tool", "tool_call_id": item.get("call_id"), "content": out})
        elif kind == "reasoning":
            continue
        else:
            raise HTTPException(400, f"unsupported input item type {kind!r}")
    return msgs


def remember(resp_id: str, messages: list[dict], text: str, calls: list[dict]) -> None:
    if len(RESPONSES) >= RESPONSES_MAX:
        RESPONSES.pop(next(iter(RESPONSES)))
    assistant = {"role": "assistant", "content": text}
    if calls:
        assistant["tool_calls"] = [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
    RESPONSES[resp_id] = [m for m in messages if m.get("role") != "system"] + [assistant]


def sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def openai_tool_call(c: dict, index: int) -> dict:
    return {"index": index, "id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}


# ----------------------------------------------------------------------------- misc endpoints
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/stats")
async def stats():
    return {**STATS, "live": len(ENGINE.seqs), "uptime_s": time.time() - STATS["started"],
            "reserved_tokens": ENGINE.reserved_tokens(), "max_total_tokens": ENGINE.max_total_tokens,
            **(ENGINE.timing() if hasattr(ENGINE, "timing") else {})}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "mphoton",
                                        "meta": {k: v for k, v in ENGINE.meta.items() if k != "photon"}}]}


# ----------------------------------------------------------------------------- completions
@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    tok = ENGINE.tokenizer
    prompt = body.get("prompt")
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], str):
        prompt = prompt[0]                                    # list of strings: first only (n=1)
    ids = tok.encode(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]   # else: token ids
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
                         "choices": [{"index": 0, "text": tok.decode(out, skip_special_tokens=True), "finish_reason": reason}],
                         "usage": {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out)}})


# ----------------------------------------------------------------------------- chat completions
@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    ids = render(body["messages"], body, chat_tools(body))
    params = params_from(body)
    req_id, q = submit(ids, params)
    created = int(time.time())
    parser = Parser(ENGINE.tokenizer, ids)

    def chunk(delta, finish=None):
        return sse({"id": req_id, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    if body.get("stream"):
        async def gen():
            yield chunk({"role": "assistant", "content": ""})
            n_calls = 0
            async for new, finished, reason in collect(q):
                events = parser.feed(new) + (parser.finish() if finished else [])
                for kind, payload in events:
                    if kind == "reasoning":
                        yield chunk({"reasoning_content": payload})
                    elif kind == "text":
                        yield chunk({"content": payload})
                    else:
                        yield chunk({"tool_calls": [openai_tool_call(payload, n_calls)]}); n_calls += 1
                if finished:
                    yield chunk({}, "tool_calls" if parser.tool_calls else reason)
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    r_all, t_all, n_out, reason = "", "", 0, None
    async for new, finished, r in collect(q):
        n_out += len(new); reason = r
        for kind, payload in parser.feed(new) + (parser.finish() if finished else []):
            if kind == "reasoning":
                r_all += payload
            elif kind == "text":
                t_all += payload
    msg = {"role": "assistant", "content": t_all or None, "reasoning_content": r_all or None}
    if parser.tool_calls:
        msg["tool_calls"] = [openai_tool_call(c, i) for i, c in enumerate(parser.tool_calls)]
    return JSONResponse({"id": req_id, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                         "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if parser.tool_calls else reason}],
                         "usage": {"prompt_tokens": len(ids), "completion_tokens": n_out, "total_tokens": len(ids) + n_out,
                                   "completion_tokens_details": {"reasoning_tokens": parser.n_reasoning}}})


# ----------------------------------------------------------------------------- responses
@app.post("/v1/responses")
async def responses(request: Request):
    body = await request.json()
    messages = responses_messages(body)
    ids = render(messages, body, responses_tools(body))
    params = params_from(body)
    req_id, q = submit(ids, params)
    resp_id = "resp_" + req_id[5:]
    created = int(time.time())
    parser = Parser(ENGINE.tokenizer, ids)

    def envelope(status, output, n_out):
        return {"id": resp_id, "object": "response", "created_at": created, "status": status, "model": MODEL_NAME,
                "output": output, "parallel_tool_calls": True, "tool_choice": body.get("tool_choice", "auto"),
                "tools": body.get("tools") or [], "temperature": params.temperature, "top_p": params.top_p,
                "max_output_tokens": params.max_tokens, "previous_response_id": body.get("previous_response_id"),
                "instructions": body.get("instructions"), "reasoning": body.get("reasoning"),
                "metadata": body.get("metadata") or {},
                "usage": {"input_tokens": len(ids), "output_tokens": n_out, "total_tokens": len(ids) + n_out,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": parser.n_reasoning}}}

    def fc_item(c, status="completed"):
        return {"id": "fc_" + c["id"][5:], "type": "function_call", "status": status, "call_id": c["id"],
                "name": c["name"], "arguments": c["arguments"]}

    # Output items in generation order. A reasoning item precedes the message; function calls follow
    # the message if there was any text, otherwise stand alone.
    class Items:
        def __init__(self):
            self.items: list[dict] = []
            self.reasoning = self.message = None

        def add_reasoning(self, text):
            if self.reasoning is None:
                self.reasoning = {"id": "rs_" + req_id[5:], "type": "reasoning", "status": "completed", "summary": [],
                                  "content": [{"type": "reasoning_text", "text": ""}]}
                self.items.append(self.reasoning)
            self.reasoning["content"][0]["text"] += text

        def add_text(self, text):
            if self.message is None:
                self.message = {"id": "msg_" + req_id[5:], "type": "message", "role": "assistant", "status": "completed",
                                "content": [{"type": "output_text", "text": "", "annotations": [], "logprobs": []}]}
                self.items.append(self.message)
            self.message["content"][0]["text"] += text

        def add_call(self, c):
            self.items.append(fc_item(c))

    if not body.get("stream"):
        items, n_out = Items(), 0
        async for new, finished, r in collect(q):
            n_out += len(new)
            for kind, payload in parser.feed(new) + (parser.finish() if finished else []):
                {"reasoning": items.add_reasoning, "text": items.add_text, "tool_call": items.add_call}[kind](payload)
        text = items.message["content"][0]["text"] if items.message else ""
        remember(resp_id, messages, text, parser.tool_calls)
        return JSONResponse(envelope("completed", items.items, n_out))

    async def gen():
        seq_no = [0]

        def ev(kind, **fields):
            seq_no[0] += 1
            return f"event: {kind}\ndata: {json.dumps({'type': kind, 'sequence_number': seq_no[0], **fields}, ensure_ascii=False)}\n\n"

        yield ev("response.created", response=envelope("in_progress", [], 0))
        yield ev("response.in_progress", response=envelope("in_progress", [], 0))
        items, n_out = Items(), 0
        open_kind, out_index = None, -1          # the item currently streaming: "reasoning" | "text"
        rs_id, msg_id = "rs_" + req_id[5:], "msg_" + req_id[5:]

        def close_open():
            nonlocal open_kind
            if open_kind == "reasoning":
                text = items.reasoning["content"][0]["text"]
                s = ev("response.reasoning_text.done", item_id=rs_id, output_index=out_index, content_index=0, text=text)
                s += ev("response.output_item.done", output_index=out_index, item=items.reasoning)
            elif open_kind == "text":
                text = items.message["content"][0]["text"]
                s = ev("response.output_text.done", item_id=msg_id, output_index=out_index, content_index=0, text=text, logprobs=[])
                s += ev("response.content_part.done", item_id=msg_id, output_index=out_index, content_index=0,
                        part={"type": "output_text", "text": text, "annotations": []})
                s += ev("response.output_item.done", output_index=out_index, item=items.message)
            else:
                s = ""
            open_kind = None
            return s

        async for new, finished, reason in collect(q):
            n_out += len(new)
            for kind, payload in parser.feed(new) + (parser.finish() if finished else []):
                if kind == "reasoning":
                    if open_kind != "reasoning":
                        yield close_open()
                        out_index += 1; open_kind = "reasoning"; items.add_reasoning("")
                        yield ev("response.output_item.added", output_index=out_index,
                                 item={**items.reasoning, "status": "in_progress"})
                    items.add_reasoning(payload)
                    yield ev("response.reasoning_text.delta", item_id=rs_id, output_index=out_index, content_index=0, delta=payload)
                elif kind == "text":
                    if open_kind != "text":
                        yield close_open()
                        out_index += 1; open_kind = "text"; items.add_text("")
                        yield ev("response.output_item.added", output_index=out_index,
                                 item={**items.message, "status": "in_progress", "content": []})
                        yield ev("response.content_part.added", item_id=msg_id, output_index=out_index, content_index=0,
                                 part={"type": "output_text", "text": "", "annotations": []})
                    items.add_text(payload)
                    yield ev("response.output_text.delta", item_id=msg_id, output_index=out_index, content_index=0,
                             delta=payload, logprobs=[])
                else:
                    yield close_open()
                    out_index += 1
                    items.add_call(payload)
                    item = fc_item(payload)
                    yield ev("response.output_item.added", output_index=out_index, item={**item, "status": "in_progress", "arguments": ""})
                    yield ev("response.function_call_arguments.delta", item_id=item["id"], output_index=out_index, delta=payload["arguments"])
                    yield ev("response.function_call_arguments.done", item_id=item["id"], output_index=out_index, arguments=payload["arguments"])
                    yield ev("response.output_item.done", output_index=out_index, item=item)
        yield close_open()
        if not items.items:                          # nothing at all: still emit an empty message
            out_index += 1; items.add_text("")
            yield ev("response.output_item.added", output_index=out_index, item=items.message)
            yield ev("response.output_item.done", output_index=out_index, item=items.message)
        text = items.message["content"][0]["text"] if items.message else ""
        remember(resp_id, messages, text, parser.tool_calls)
        yield ev("response.completed", response=envelope("completed", items.items, n_out))

    return StreamingResponse(gen(), media_type="text/event-stream")


# ----------------------------------------------------------------------------- main
def main():
    global ENGINE, MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--kv-headroom-gib", type=float, default=4.0,
                    help="vLLM KV pool size when neither --max-total-tokens nor --kv-cache-memory-gib is given")
    ap.add_argument("--max-total-tokens", type=int, default=None,
                    help="SGLang-style cap: sum over live sequences of prompt + max_tokens; requests beyond it wait. "
                         "Also sizes the vLLM KV pool (one token window per admissible sequence).")
    ap.add_argument("--kv-cache-memory-gib", type=float, default=None,
                    help="explicit vLLM KV pool size (overrides the size derived from --max-total-tokens)")
    ap.add_argument("--kv-block-size", type=int, default=16,
                    help="vLLM KV page size in tokens; 16 fits the ~20-token windows with the least padding "
                         "(vLLM's default of 64 wastes ~3/4 of every window's KV). 0 = vLLM default")
    ap.add_argument("--served-model-name", default="mphoton")
    args = ap.parse_args()
    MODEL_NAME = args.served_model_name
    kv_bytes = int(args.kv_cache_memory_gib * 2**30) if args.kv_cache_memory_gib else None
    ENGINE = PhotonEngine.from_adapter(args.adapter, max_num_seqs=args.max_num_seqs, kv_headroom_gib=args.kv_headroom_gib,
                                       max_total_tokens=args.max_total_tokens, kv_cache_memory_bytes=kv_bytes,
                                       block_size=args.kv_block_size or None)
    print("vLLM KV groups (block, bytes/block, layers, window):", ENGINE.backbone.kv_groups()[:2], "...", flush=True)
    print(f"vLLM KV pool: {ENGINE.backbone.kv_capacity_tokens()} tokens = "
          f"{ENGINE.backbone.kv_capacity_tokens() // ENGINE.window} token windows of {ENGINE.window}; "
          f"max_total_tokens {ENGINE.max_total_tokens}", flush=True)
    threading.Thread(target=engine_loop, daemon=True, name="photon-engine").start()
    print(f"mPHOTON server: adapter {args.adapter} (step {ENGINE.meta.get('step')}), base {ENGINE.meta['base_model']}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
