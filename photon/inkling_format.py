"""Inkling-2 output format: parse the generated token stream into typed blocks.

Format (each marker is one special token):

    <|message_model|>[header]<|content_thinking|> ...reasoning... <|end_message|>
    <|message_model|>[header]<|content_text|> ...visible text... <|end_message|>
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
    <|message_model|>NAME<|content_invoke_tool_text|> ...raw tool input... <|end_message|>
    <|content_model_end_sampling|>          (ends the turn; also the EOS token)

Blocks repeat in any order. This is the same grammar vLLM's ``--reasoning-parser
inkling`` / ``--tool-call-parser inkling`` implement (``vllm/parser/inkling.py``),
done here as a small incremental state machine so the PHOTON server can serve
reasoning_content / tool_calls / Responses items without vLLM's HTTP layer.

``Parser.feed(new_ids)`` returns events:
    ("reasoning", text_delta) | ("text", text_delta)
    | ("tool_call", {"id", "name", "arguments" (JSON string), "kind": "json"|"text"})
Text deltas never split a multi-byte character (see ``Incremental``).
"""

from __future__ import annotations

import json
import uuid

MESSAGE_MODEL = 200001
CONTENT_TEXT = 200004
CONTENT_MODEL_END_SAMPLING = 200006
CONTENT_THINKING = 200008
END_MESSAGE = 200010
CONTENT_TOOL_ERROR = 200022
CONTENT_INVOKE_TOOL_JSON = 200049
CONTENT_INVOKE_TOOL_TEXT = 200057
ENDOFTEXT = 199999

BODY_MARKERS = {CONTENT_THINKING: "reasoning", CONTENT_TEXT: "text",
                CONTENT_INVOKE_TOOL_JSON: "tool_json", CONTENT_INVOKE_TOOL_TEXT: "tool_text",
                CONTENT_TOOL_ERROR: "text"}
TERMINATORS = {END_MESSAGE, CONTENT_MODEL_END_SAMPLING, ENDOFTEXT}


class Incremental:
    """Detokenise a growing id list, withholding a trailing partial multi-byte character."""

    def __init__(self, tok):
        self.tok, self.ids, self.done = tok, [], 0

    def feed(self, new: list[int]) -> str:
        self.ids += new
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("\ufffd"):
            return ""
        out, self.done = text[self.done:], len(text)
        return out

    def text(self) -> str:
        return self.tok.decode(self.ids, skip_special_tokens=True)


class Parser:
    def __init__(self, tok, prompt_ids: list[int] | None = None):
        self.tok = tok
        self.state = "between"            # between | header | body
        self.kind = None
        self.header: list[int] = []
        self.body: Incremental | None = None
        self.n_reasoning = 0
        self.tool_calls: list[dict] = []
        # A prompt that already opened a block (prefill) puts us inside it: find the last framing
        # token and replay the header / body text that follows it.
        if prompt_ids:
            for i in range(len(prompt_ids) - 1, -1, -1):
                t = prompt_ids[i]
                if t in TERMINATORS:
                    break
                if t == MESSAGE_MODEL:
                    self.state, self.header = "header", list(prompt_ids[i + 1:])
                    break
                if t in BODY_MARKERS:
                    # header = tokens between the preceding <|message_model|> and this marker
                    j = i - 1
                    while j >= 0 and prompt_ids[j] not in TERMINATORS and prompt_ids[j] != MESSAGE_MODEL:
                        j -= 1
                    self.header = list(prompt_ids[j + 1:i]) if j >= 0 and prompt_ids[j] == MESSAGE_MODEL else []
                    self._open(BODY_MARKERS[t])
                    self.body.feed(list(prompt_ids[i + 1:]))      # prefilled body text, not re-emitted
                    break

    def _open(self, kind: str) -> None:
        self.state, self.kind = "body", kind
        self.body = Incremental(self.tok)

    def _close(self) -> list[tuple]:
        events = []
        if self.kind in ("tool_json", "tool_text") and self.body is not None:
            events.append(("tool_call", self._tool_call()))
        self.state, self.kind, self.body, self.header = "between", None, None, []
        return events

    def _tool_call(self) -> dict:
        raw = self.body.text()
        header = self.tok.decode(self.header, skip_special_tokens=True).strip()
        name, args = header, raw
        if self.kind == "tool_json":
            try:
                obj = json.loads(raw)
                name = obj.get("name", header) or header
                args = json.dumps(obj.get("args", {}), ensure_ascii=False, separators=(",", ":"))
            except json.JSONDecodeError:
                args = raw                    # unparsable: hand the raw text to the client
        call = {"id": f"call_{uuid.uuid4().hex[:24]}", "name": name, "arguments": args,
                "kind": "json" if self.kind == "tool_json" else "text"}
        self.tool_calls.append(call)
        return call

    def feed(self, new: list[int]) -> list[tuple]:
        events: list[tuple] = []
        for t in new:
            if t in TERMINATORS:
                if self.state == "body":
                    events += self._close()
                else:
                    self.state, self.header = "between", []
                continue
            if t == MESSAGE_MODEL:
                if self.state == "body":          # unterminated block: close it
                    events += self._close()
                self.state, self.header = "header", []
                continue
            if t in BODY_MARKERS:
                if self.state == "body":
                    events += self._close()
                self._open(BODY_MARKERS[t])
                continue
            if self.state == "header":
                self.header.append(t)
                continue
            if self.state == "between":         # bare text without a header (raw prefixes)
                self._open("text")
            if self.kind == "reasoning":
                self.n_reasoning += 1
            delta = self.body.feed([t])
            if delta and self.kind in ("reasoning", "text"):
                events.append((self.kind, delta))
        return events

    def finish(self) -> list[tuple]:
        """Flush at end of generation (a tool block cut off by max_tokens is still reported)."""
        return self._close() if self.state == "body" else []
