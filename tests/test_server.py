"""Server protocol tests with a fake engine (no GPU): chat / completions / responses, streaming,
reasoning split, previous_response_id chaining."""
import json
import threading
import types

import pytest
import torch

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from photon import server
from photon.engine import GenParams

MODEL = "../Inkling-2-Mini-Uncensored-V1"
THINK, TEXT, EOS = 200008, 200004, 200006


class FakeTok:
    """Tiny stand-in: ids are codepoints; specials decode to ''."""
    eos_token_id = EOS

    def encode(self, s, add_special_tokens=True):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i < 200000)

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, return_dict=True, **kw):
        text = "\n".join(f"{m['role']}:{m['content']}" for m in messages)
        ids = self.encode(text) + [THINK]
        self.last_kwargs = kw
        return {"input_ids": ids}


class FakeSeq:
    def __init__(self, params):
        self.params, self.finish_reason, self.generated = params, None, []


class FakeEngine:
    """Emits 'think' as reasoning, then <|content_text|>, then the prompt tail echoed back, then EOS."""

    def __init__(self):
        self.tokenizer = FakeTok()
        self.seqs = {}
        self.meta = {"base_model": "fake", "step": 0}
        self.scripts = {}

    def add_request(self, ids, params, req_id):
        self.seqs[req_id] = FakeSeq(params)
        prompt_tail = ids[-6:-1]
        script = [ord(c) for c in "think"] + [TEXT] + prompt_tail + [EOS]
        self.scripts[req_id] = script[: params.max_tokens]

    def has_unfinished(self):
        return bool(self.scripts)

    def step(self):
        events = []
        for rid in list(self.scripts):
            new, self.scripts[rid] = self.scripts[rid][:3], self.scripts[rid][3:]
            fin = not self.scripts[rid]
            if fin:
                del self.scripts[rid]
                self.seqs[rid].finish_reason = "stop" if new and new[-1] == EOS else "length"
            events.append((rid, new, fin))
        return events

    def pop(self, rid):
        return self.seqs.pop(rid)


@pytest.fixture(scope="module")
def client():
    server.ENGINE = FakeEngine()
    threading.Thread(target=server.engine_loop, daemon=True).start()
    return TestClient(server.app)


def test_chat_nonstream(client):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hello"}],
                                                  "max_tokens": 50, "chat_template_kwargs": {"reasoning_effort": 0.0}})
    d = r.json()
    msg = d["choices"][0]["message"]
    assert msg["reasoning_content"] == "think"
    assert msg["content"] == "hello"
    assert d["choices"][0]["finish_reason"] == "stop"
    assert d["usage"]["completion_tokens_details"]["reasoning_tokens"] == 5
    assert server.ENGINE.tokenizer.last_kwargs == {"reasoning_effort": 0.0}


def test_responses_nonstream_and_chain(client):
    r = client.post("/v1/responses", json={"input": "hello", "instructions": "be brief",
                                           "reasoning": {"effort": "low"}, "max_output_tokens": 50})
    d = r.json()
    assert d["object"] == "response" and d["status"] == "completed"
    kinds = [o["type"] for o in d["output"]]
    assert kinds == ["reasoning", "message"]
    assert d["output"][0]["content"][0]["text"] == "think"
    assert d["output"][1]["content"][0]["text"] == "hello"
    assert d["usage"]["output_tokens_details"]["reasoning_tokens"] == 5
    assert server.ENGINE.tokenizer.last_kwargs == {"reasoning_effort": "low"}
    # chaining: previous conversation is replayed into the template
    r2 = client.post("/v1/responses", json={"input": [{"role": "user", "content": [{"type": "input_text", "text": "again"}]}],
                                            "previous_response_id": d["id"], "max_output_tokens": 50})
    assert r2.status_code == 200
    assert r2.json()["output"][-1]["content"][0]["text"] == "again"
    assert client.post("/v1/responses", json={"input": "x", "previous_response_id": "resp_nope"}).status_code == 404


def test_responses_stream(client):
    with client.stream("POST", "/v1/responses", json={"input": "hello", "stream": True, "max_output_tokens": 50}) as r:
        events = []
        for line in r.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "response.created" and kinds[-1] == "response.completed"
    assert "response.reasoning_text.delta" in kinds and "response.output_text.delta" in kinds
    assert kinds.index("response.reasoning_text.done") < kinds.index("response.output_text.delta")
    assert "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta") == "hello"
    assert [e["sequence_number"] for e in events] == list(range(1, len(events) + 1))
    final = events[-1]["response"]
    assert final["output"][1]["content"][0]["text"] == "hello"


def test_completions_stream(client):
    with client.stream("POST", "/v1/completions", json={"prompt": "abcdefg", "stream": True, "max_tokens": 50}) as r:
        chunks = [json.loads(l[6:]) for l in r.iter_lines() if l.startswith("data: ") and l != "data: [DONE]"]
    text = "".join(c["choices"][0]["text"] for c in chunks)
    assert text == "thinkbcdef"      # raw completions: no split, specials dropped
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
