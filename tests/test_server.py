"""Inkling block parser + server protocol tests with a fake engine (no GPU, real tokenizer)."""
import json
import threading

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from photon import inkling_format as F
from photon import server
from photon.inkling_format import Parser

MODEL = "../Inkling-2-Mini-Uncensored-V1"


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained(MODEL)


def enc(tok, s):
    return tok.encode(s, add_special_tokens=False)


def script(tok, reasoning="let me think", text="hello", calls=()):
    """Token ids of a model turn exactly as the chat template renders assistant turns."""
    ids = []
    if reasoning:
        ids += [F.MESSAGE_MODEL, F.CONTENT_THINKING] + enc(tok, reasoning) + [F.END_MESSAGE]
    if text:
        ids += [F.MESSAGE_MODEL, F.CONTENT_TEXT] + enc(tok, text) + [F.END_MESSAGE]
    for name, args in calls:
        body = json.dumps({"name": name, "args": args}, separators=(",", ":"))
        ids += [F.MESSAGE_MODEL] + enc(tok, name) + [F.CONTENT_INVOKE_TOOL_JSON] + enc(tok, body) + [F.END_MESSAGE]
    return ids + [F.CONTENT_MODEL_END_SAMPLING]


# ----------------------------------------------------------------------------- parser
def test_parser_blocks_and_tool_calls(tok):
    ids = script(tok, "think 考える", "hi 世界", [("get_weather", {"city": "SF", "n": 2})])
    p = Parser(tok)
    events = []
    for i in range(0, len(ids), 3):                     # arbitrary chunking
        events += p.feed(ids[i:i + 3])
    events += p.finish()
    assert "".join(d for k, d in events if k == "reasoning") == "think 考える"
    assert "".join(d for k, d in events if k == "text") == "hi 世界"
    calls = [d for k, d in events if k == "tool_call"]
    assert len(calls) == 1 and calls[0]["name"] == "get_weather"
    assert json.loads(calls[0]["arguments"]) == {"city": "SF", "n": 2}
    assert p.n_reasoning == len(enc(tok, "think 考える"))


def test_parser_matches_template_rendering(tok):
    """The template's own rendering of an assistant tool call parses back to the same call."""
    msgs = [{"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                                                  "function": {"name": "f", "arguments": {"a": [1, 2], "b": "x"}}}]}]
    full = tok.apply_chat_template(msgs, tokenize=True, return_dict=True)["input_ids"]
    prompt = tok.apply_chat_template(msgs[:1], add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
    gen = list(full)[len(prompt):]
    p = Parser(tok, list(prompt))
    ev = p.feed(gen) + p.finish()
    calls = [d for k, d in ev if k == "tool_call"]
    assert len(calls) == 1 and calls[0]["name"] == "f" and json.loads(calls[0]["arguments"]) == {"a": [1, 2], "b": "x"}
    assert not [d for k, d in ev if k == "text"]


def test_parser_prefilled_and_truncated(tok):
    # prompt already opened a text block (manual prefill) -> bare tokens are text
    p = Parser(tok, [F.MESSAGE_MODEL, F.CONTENT_TEXT])
    assert "".join(d for k, d in p.feed(enc(tok, "yo")) if k == "text") == "yo"
    # tool block cut by max_tokens is still reported on finish
    p = Parser(tok)
    p.feed([F.MESSAGE_MODEL] + enc(tok, "f") + [F.CONTENT_INVOKE_TOOL_JSON] + enc(tok, '{"name":"f","args":{"a":1}}'))
    calls = [d for k, d in p.finish() if k == "tool_call"]
    assert calls and json.loads(calls[0]["arguments"]) == {"a": 1}


# ----------------------------------------------------------------------------- fake engine
class FakeSeq:
    def __init__(self, params):
        self.params, self.finish_reason = params, None


class FakeEngine:
    """Replays a scripted model turn; the user text decides which script."""

    def __init__(self, tok):
        self.tokenizer, self.seqs, self.scripts, self.meta = tok, {}, {}, {"base_model": "fake", "step": 0}
        self.last_prompt = None

    def add_request(self, ids, params, req_id):
        self.last_prompt = list(ids)
        self.seqs[req_id] = FakeSeq(params)
        text = self.tokenizer.decode(ids)
        if "WEATHER" in text:
            s = script(self.tokenizer, "need a tool", "", [("get_weather", {"city": "SF"})])
        elif "TWO" in text:
            s = script(self.tokenizer, "", "two calls", [("a", {"x": 1}), ("b", {"y": "z"})])
        else:
            s = script(self.tokenizer, "let me think", "hello world")
        self.scripts[req_id] = s[: params.max_tokens]

    max_total_tokens = None

    def has_unfinished(self):
        return bool(self.scripts)

    def fits(self, n, params):
        return True

    def too_large(self, n, params):
        return False

    def reserved_tokens(self):
        return 0

    def step(self):
        events = []
        for rid in list(self.scripts):
            new, self.scripts[rid] = self.scripts[rid][:3], self.scripts[rid][3:]
            fin = not self.scripts[rid]
            if fin:
                del self.scripts[rid]
                self.seqs[rid].finish_reason = "stop" if new and new[-1] == F.CONTENT_MODEL_END_SAMPLING else "length"
            events.append((rid, new, fin))
        return events

    def pop(self, rid):
        return self.seqs.pop(rid)


@pytest.fixture(scope="module")
def client(tok):
    server.ENGINE = FakeEngine(tok)
    threading.Thread(target=server.engine_loop, daemon=True).start()
    return TestClient(server.app)


TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "w",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


def test_chat_reasoning_and_text(client):
    d = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}], "max_tokens": 64,
                                                  "chat_template_kwargs": {"reasoning_effort": 0.0}}).json()
    msg = d["choices"][0]["message"]
    assert msg["reasoning_content"] == "let me think" and msg["content"] == "hello world"
    assert d["choices"][0]["finish_reason"] == "stop"
    assert d["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0
    assert "Thinking effort level: 0" in server.ENGINE.tokenizer.decode(server.ENGINE.last_prompt)


def test_chat_tool_call_roundtrip(client, tok):
    d = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "WEATHER?"}], "tools": TOOLS,
                                                  "max_tokens": 64}).json()
    ch = d["choices"][0]
    assert ch["finish_reason"] == "tool_calls" and ch["message"]["content"] is None
    call = ch["message"]["tool_calls"][0]
    assert call["function"]["name"] == "get_weather" and json.loads(call["function"]["arguments"]) == {"city": "SF"}
    assert "tool_declare" in tok.decode(server.ENGINE.last_prompt)
    # second round: assistant tool call (arguments as JSON string) + tool result render without error
    msgs = [{"role": "user", "content": "WEATHER?"}, ch["message"],
            {"role": "tool", "tool_call_id": call["id"], "content": "sunny"}]
    r = client.post("/v1/chat/completions", json={"messages": msgs, "tools": TOOLS, "max_tokens": 64})
    assert r.status_code == 200
    rendered = tok.decode(server.ENGINE.last_prompt)
    assert '<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"SF"}}' in rendered
    assert "<|message_tool|>get_weather<|content_text|>sunny" in rendered


def test_chat_stream_tool_calls(client):
    with client.stream("POST", "/v1/chat/completions", json={"messages": [{"role": "user", "content": "TWO"}],
                                                             "stream": True, "max_tokens": 64}) as r:
        chunks = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ") and l != "data: [DONE]"]
    calls = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks if "tool_calls" in c["choices"][0]["delta"]]
    assert [c["function"]["name"] for c in calls] == ["a", "b"] and [c["index"] for c in calls] == [0, 1]
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "two calls"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_responses_nonstream_chain_and_tools(client, tok):
    d = client.post("/v1/responses", json={"input": "hello", "instructions": "be brief", "reasoning": {"effort": "low"},
                                           "max_output_tokens": 64}).json()
    assert d["status"] == "completed" and [o["type"] for o in d["output"]] == ["reasoning", "message"]
    assert d["output"][0]["content"][0]["text"] == "let me think"
    assert d["output"][1]["content"][0]["text"] == "hello world"
    assert "Thinking effort level: 0.2" in tok.decode(server.ENGINE.last_prompt)    # "low" -> template's 0.2
    # chaining + Responses-style tools + function_call_output round trip
    rtools = [{"type": "function", "name": "get_weather", "description": "w",
               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}]
    d2 = client.post("/v1/responses", json={"input": "WEATHER?", "previous_response_id": d["id"], "tools": rtools,
                                            "max_output_tokens": 64}).json()
    kinds = [o["type"] for o in d2["output"]]
    assert kinds == ["reasoning", "function_call"], kinds
    fc = d2["output"][1]
    assert fc["name"] == "get_weather" and json.loads(fc["arguments"]) == {"city": "SF"} and fc["call_id"].startswith("call_")
    d3 = client.post("/v1/responses", json={"previous_response_id": d2["id"], "tools": rtools, "max_output_tokens": 64,
                                            "input": [{"type": "function_call_output", "call_id": fc["call_id"], "output": "sunny"}]})
    assert d3.status_code == 200
    rendered = tok.decode(server.ENGINE.last_prompt)
    assert "<|message_tool|>get_weather<|content_text|>sunny" in rendered and "hello world" in rendered
    assert client.post("/v1/responses", json={"input": "x", "previous_response_id": "resp_nope"}).status_code == 404


def test_responses_stream_events(client):
    with client.stream("POST", "/v1/responses", json={"input": "TWO", "stream": True, "max_output_tokens": 64}) as r:
        events = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ")]
    kinds = [e["type"] for e in events]
    assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
    assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "two calls"
    assert kinds.count("response.function_call_arguments.done") == 2
    assert kinds.index("response.output_text.done") < kinds.index("response.function_call_arguments.delta")
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    final = events[-1]["response"]["output"]
    assert [o["type"] for o in final] == ["message", "function_call", "function_call"]
    assert [o["output_index"] for o in events if o["type"] == "response.output_item.added"] == [0, 1, 2]


def test_completions_raw(client):
    d = client.post("/v1/completions", json={"prompt": "abc", "max_tokens": 64}).json()
    assert d["choices"][0]["text"] == "let me thinkhello world"      # raw: specials dropped, no split


def test_admission_control_real_engine_logic():
    """PhotonEngine.fits / too_large / reserved_tokens without a GPU."""
    from photon.engine import GenParams, PhotonEngine, Seq
    eng = PhotonEngine.__new__(PhotonEngine)
    eng.max_total_tokens, eng.seqs = 1000, {}
    assert eng.fits(500, GenParams(max_tokens=500)) and not eng.fits(500, GenParams(max_tokens=501))
    assert eng.too_large(600, GenParams(max_tokens=500)) and not eng.too_large(500, GenParams(max_tokens=500))
    eng.seqs["a"] = Seq(req_id="a", params=GenParams(max_tokens=300), state=None, prompt_len=300)
    assert eng.reserved_tokens() == 600 and eng.fits(100, GenParams(max_tokens=300)) and not eng.fits(101, GenParams(max_tokens=300))
    eng.seqs["a"].finished = True
    assert eng.reserved_tokens() == 0
    print(PhotonEngine.__mro__)


def test_completions_token_id_prompt(client):
    r = client.post("/v1/completions", json={"prompt": [100, 200, 300], "max_tokens": 16})
    assert r.status_code == 200 and r.json()["usage"]["prompt_tokens"] == 3


def test_parser_prefilled_tool_body(tok):
    """A prompt prefilled up to `{"name":"f","args":` yields a complete call from the arguments alone."""
    pre = [F.MESSAGE_MODEL] + enc(tok, "f") + [F.CONTENT_INVOKE_TOOL_JSON] + enc(tok, '{"name":"f","args":')
    p = Parser(tok, pre)
    ev = p.feed(enc(tok, '{"city":"SF"}}') + [F.END_MESSAGE])
    calls = [d for k, d in ev if k == "tool_call"]
    assert calls and calls[0]["name"] == "f" and json.loads(calls[0]["arguments"]) == {"city": "SF"}
    assert not [d for k, d in ev if k == "text"]


def test_tool_choice_prefill(client, tok):
    body = {"messages": [{"role": "user", "content": "x"}], "tools": TOOLS, "max_tokens": 8}
    client.post("/v1/chat/completions", json={**body, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
    tail = tok.decode(server.ENGINE.last_prompt[-30:])
    assert tail.endswith('<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":')
    client.post("/v1/chat/completions", json={**body, "tool_choice": "required"})      # one tool -> same as named
    assert tok.decode(server.ENGINE.last_prompt[-12:]).endswith('"args":')
    client.post("/v1/chat/completions", json={**body, "tool_choice": "none"})
    assert server.ENGINE.last_prompt[-2:] == [F.MESSAGE_MODEL, F.CONTENT_TEXT]
    client.post("/v1/chat/completions", json={**body, "tool_choice": "auto"})
    assert server.ENGINE.last_prompt[-1] == F.END_MESSAGE
    # Responses spelling: {"type": "function", "name": ...}
    client.post("/v1/responses", json={"input": "x", "max_output_tokens": 8, "tool_choice": {"type": "function", "name": "get_weather"},
                                       "tools": [{"type": "function", "name": "get_weather", "parameters": {}}]})
    assert tok.decode(server.ENGINE.last_prompt[-12:]).endswith('"args":')


def test_vllm_mixed_prompt_key_names():
    """vLLM's mixed prompt schema: the mask key is `prompt_is_token_ids` (a wrong key is silently
    ignored and the chunk tokens get overwritten by the padding rows - bit us once)."""
    import inspect
    from vllm.inputs.llm import EmbedsPrompt
    keys = set(EmbedsPrompt.__annotations__)
    assert {"prompt_embeds", "prompt_token_ids", "prompt_is_token_ids"} <= keys
    import photon.engine, photon.inkling_vllm, longeval
    for mod in (photon.engine, photon.inkling_vllm, longeval):
        src = inspect.getsource(mod)
        assert '"is_token_ids"' not in src, mod.__name__
        assert '"prompt_is_token_ids"' in src, mod.__name__
