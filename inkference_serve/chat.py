"""Inkling 2 chat format for the server.

render(): OpenAI-style messages -> the prompt text, a port of the checkpoint's chat_template.jinja for text
conversations (models/inkling-2-mini-mlx/chat_template.jinja; tests/serve/test_chat.py checks it against
transformers' rendering of that file), plus the assistant opener the template leaves to the caller:
`<|message_model|><|content_text|>` with thinking off (what Strata and bench_compare.py send) or
`<|message_model|>` with thinking on, so the model opens its own `<|content_thinking|>` segment.

OutputParser: the model turn's token ids -> reasoning and content text (the checkpoint's response_template:
`<|content_thinking|>` segments are reasoning, `<|content_text|>` segments are content, each closed by
`<|end_message|>`; `<|content_model_end_sampling|>` ends the turn). Special tokens never reach the text, and text
streams through tokenizers' DecodeStream, which holds back incomplete UTF-8. Optional OpenAI `stop` strings cut the
content (the stop string itself is not returned).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from tokenizers.decoders import DecodeStream

EFFORTS = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
ROLE_TOKEN = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>",
              "tool": "<|message_tool|>"}

FIRST_SPECIAL = 199998                 # ids 199998..200057 are the 60 added (special) tokens
ENDOFTEXT = 199999
MESSAGE_MODEL = 200001
CONTENT_TEXT = 200004
END_SAMPLING = 200006                  # <|content_model_end_sampling|>: the end of the model's turn (EOS)
CONTENT_THINKING = 200008
END_MESSAGE = 200010
CONTENT_KINDS = {200004: "content", 200022: "content", 200057: "content", 200049: "content", 200008: "reasoning"}

TEXT_STOPS = frozenset({END_MESSAGE, END_SAMPLING, ENDOFTEXT})     # thinking off: the text segment ends the turn
THINKING_STOPS = frozenset({END_SAMPLING, ENDOFTEXT})              # thinking on: the parser decides


class ChatError(ValueError):
    """A request the chat format cannot express (the server answers 400 with this message)."""


def effort_value(effort) -> float:
    """reasoning_effort (a name or a number in [0, 0.99]) -> the template's number (None -> its default 0.9)."""
    if effort is None:
        return 0.9
    if isinstance(effort, str):
        key = effort.strip()
        if key not in EFFORTS:
            raise ChatError(f"unknown reasoning_effort {effort!r}; use one of {', '.join(EFFORTS)} or a number "
                            f"from 0 to 0.99")
        return EFFORTS[key]
    if isinstance(effort, bool) or not isinstance(effort, (int, float)):
        raise ChatError("reasoning_effort must be a name or a number")
    value = float(effort)
    if not 0.0 <= value <= 0.99:
        raise ChatError("reasoning_effort must be in [0.0, 0.99]")
    return value


def _effort_line(value: float) -> str:
    return ("<|message_system|><|content_text|>Thinking effort level: " + ("0" if value == 0.0 else str(value))
            + "<|end_message|>")


def _text_parts(content: list) -> list[str]:
    texts = []
    for part in content:
        if isinstance(part, str):
            texts.append(part)
            continue
        if not isinstance(part, dict):
            raise ChatError("content parts must be strings or objects")
        kind = part.get("type")
        if kind is None or kind in ("text", "input_text"):
            text = part.get("text")
            texts.append(text if isinstance(text, str) else "")
        elif kind in ("image", "input_image", "image_url"):
            raise ChatError("image input is not supported by this server (the vision part of the model is not "
                            "loaded)")
        elif kind in ("audio", "input_audio", "audio_url"):
            raise ChatError("Inkling 2 does not accept audio input")
        else:
            raise ChatError(f"unsupported content part type {kind!r}")
    return texts


def render(messages: list, effort=None, opener: bool = True) -> tuple[str, bool]:
    """messages -> (prompt text, thinking). effort as in effort_value. opener=False gives exactly the template's
    output (for the parity test)."""
    if not isinstance(messages, list) or not messages:
        raise ChatError("messages must be a non-empty list")
    value = effort_value(effort)
    out: list[str] = []
    effort_done = False
    for message in messages:
        if not isinstance(message, dict):
            raise ChatError("each message must be an object")
        role = message.get("role")
        if role == "developer":
            role = "system"                       # as Strata does; the template itself has no developer role
        if role not in ROLE_TOKEN:
            raise ChatError(f"unsupported message role {role!r}")
        if role == "tool" or message.get("tool_calls"):
            raise ChatError("tool calls are not supported by this server")
        if not effort_done and role != "system":
            out.append(_effort_line(value))
            effort_done = True
        header = ROLE_TOKEN[role]
        name = message.get("name")
        if role == "assistant" and isinstance(name, str) and name:
            header += name
        content = message.get("content")
        reasoning = message.get("reasoning_content") if role == "assistant" else None
        if reasoning:
            if not isinstance(reasoning, str):
                raise ChatError("reasoning_content must be a string")
            out.append(header + "<|content_thinking|>" + reasoning + "<|end_message|>")
        if isinstance(content, str):
            if content or not (role == "assistant" and reasoning):
                out.append(header + "<|content_text|>" + content + "<|end_message|>")
        elif isinstance(content, list):
            out.extend(header + "<|content_text|>" + text + "<|end_message|>" for text in _text_parts(content))
        elif content is not None:
            raise ChatError("message content must be a string, a list of parts or null")
        if role == "assistant":
            out.append("<|content_model_end_sampling|>")
    if not effort_done:
        out.append(_effort_line(value))
    thinking = value > 0.0
    text = "".join(out)
    if opener:
        text += "<|message_model|>" + ("" if thinking else "<|content_text|>")
    return text, thinking


class StopMatcher:
    """OpenAI `stop` strings on streamed text: feed() returns the text that is safe to emit (a possible start of
    a stop string is held back); after a match, `stopped` is set and the text from the stop string on is dropped."""

    def __init__(self, stops: list[str]):
        self.stops = [s for s in stops if s]
        self.buffer = ""
        self.stopped = False

    def feed(self, text: str) -> str:
        if self.stopped:
            return ""
        if not self.stops:
            return text
        self.buffer += text
        hits = [i for i in (self.buffer.find(s) for s in self.stops) if i >= 0]
        if hits:
            out, self.buffer, self.stopped = self.buffer[:min(hits)], "", True
            return out
        hold = 0
        for s in self.stops:
            for k in range(min(len(s) - 1, len(self.buffer)), 0, -1):
                if self.buffer.endswith(s[:k]):
                    hold = max(hold, k)
                    break
        out = self.buffer[:len(self.buffer) - hold]
        self.buffer = self.buffer[len(self.buffer) - hold:]
        return out

    def flush(self) -> str:
        out, self.buffer = ("" if self.stopped else self.buffer), ""
        return out


@dataclass
class OutputParser:
    """Token ids of the model's turn -> [(kind, text)] events, kind 'reasoning' or 'content'. `done` is set when the
    turn is over: finish_reason 'stop' (end of the answer, a stop string) or left None (the caller sets 'length')."""
    tokenizer: object                         # tokenizers.Tokenizer
    thinking: bool
    stops: list = field(default_factory=list)

    def __post_init__(self):
        self.kind = None if self.thinking else "content"     # None: after <|message_model|>, before a content kind
        self.stream = DecodeStream(skip_special_tokens=False)
        self.matcher = StopMatcher(self.stops)
        self.done = False
        self.finish_reason: str | None = None
        self.text = {"reasoning": "", "content": ""}

    def feed(self, token: int) -> list[tuple[str, str]]:
        if self.done:
            return []
        if token >= FIRST_SPECIAL:
            return self._special(token)
        if self.kind is None:                 # e.g. a name between <|message_model|> and its content kind
            return []
        piece = self.stream.step(self.tokenizer, token)
        if not piece:
            return []
        if self.kind == "content":
            piece = self.matcher.feed(piece)
            if self.matcher.stopped:
                self._end("stop")
        return self._emit(self.kind, piece)

    def finish(self) -> list[tuple[str, str]]:
        """At the end of generation: emit text still held back for a possible stop string."""
        return self._emit("content", self.matcher.flush())

    def _special(self, token: int) -> list[tuple[str, str]]:
        if token in (END_SAMPLING, ENDOFTEXT):
            events = self.finish()
            self._end("stop")
            return events
        if token == END_MESSAGE:
            if self.kind == "content":        # the answer is complete
                events = self.finish()
                self._end("stop")
                return events
            self.kind = None                  # the end of a reasoning segment: the answer comes next
            return []
        if token == MESSAGE_MODEL:
            self.kind = None
            return []
        if token in CONTENT_KINDS:
            self.kind = CONTENT_KINDS[token]
            self.stream = DecodeStream(skip_special_tokens=False)
        return []

    def _end(self, reason: str) -> None:
        self.done = True
        self.finish_reason = reason

    def _emit(self, kind: str, piece: str) -> list[tuple[str, str]]:
        if not piece:
            return []
        self.text[kind] += piece
        return [(kind, piece)]
