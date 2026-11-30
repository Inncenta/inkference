"""Chat format (inkference_serve/chat.py): prompt rendering, its parity with transformers' rendering of the checkpoint's
chat template, the output parser, stop strings and streaming text."""
from pathlib import Path

import pytest

from inkference_serve.chat import (CONTENT_TEXT, CONTENT_THINKING, END_MESSAGE, END_SAMPLING, MESSAGE_MODEL, ChatError,
                                OutputParser, StopMatcher, render)

TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "models/inkling-2-mini-mlx"

CONVERSATIONS = [
    ([{"role": "user", "content": "Hi"}], "none"),
    ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], "none"),
    ([{"role": "system", "content": "A"}, {"role": "system", "content": "B"}, {"role": "user", "content": "C"}], "high"),
    ([{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}, {"role": "user", "content": "x3?"}],
     "none"),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "think"},
      {"role": "user", "content": "q2"}], "medium"),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "reasoning_content": "only thought"}],
     "low"),
    ([{"role": "user", "content": [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}]}],
     "minimal"),
    ([{"role": "user", "content": "Merhaba, nasılsın? Çok güzel bir gün — şöyle böyle 😀"}], "none"),
    ([{"role": "user", "content": ""}], "none"),
    ([{"role": "system", "content": "only a system message"}], "none"),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "name": "helper"},
      {"role": "user", "content": "more"}], 0.5),
    ([{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "reasoning_content": "r"}], "xhigh"),
    ([{"role": "user", "content": "line 1\nline 2\n\n```python\nprint('x')\n```"}], 0),
    ([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"},
      {"role": "assistant", "content": "d"}, {"role": "user", "content": "e"}], "max"),
]


def test_render_single_user_message_matches_the_benchmark_prompt():
    text, thinking = render([{"role": "user", "content": "Hi"}], "none")
    assert not thinking
    assert text == ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                    "<|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>")


def test_render_rules():
    text, thinking = render([{"role": "developer", "content": "S"}, {"role": "user", "content": "U"},
                             {"role": "assistant", "content": "A", "reasoning_content": "R"}], "high", opener=True)
    assert thinking
    assert text == ("<|message_system|><|content_text|>S<|end_message|>"
                    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
                    "<|message_user|><|content_text|>U<|end_message|>"
                    "<|message_model|><|content_thinking|>R<|end_message|><|message_model|><|content_text|>A"
                    "<|end_message|><|content_model_end_sampling|><|message_model|>")


@pytest.mark.parametrize("messages,error", [
    ([{"role": "user", "content": "x"}, {"role": "tool", "content": "y"}], "tool"),
    ([{"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}], "tool"),
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], "image"),
    ([{"role": "user", "content": [{"type": "input_audio"}]}], "audio"),
    ([{"role": "narrator", "content": "x"}], "role"),
    ([], "non-empty"),
])
def test_render_refusals(messages, error):
    with pytest.raises(ChatError, match=error):
        render(messages, "none")


@pytest.mark.parametrize("effort", ["huge", 1.5, -0.1, True])
def test_bad_effort(effort):
    with pytest.raises(ChatError):
        render([{"role": "user", "content": "x"}], effort)


@pytest.mark.parametrize("index", range(len(CONVERSATIONS)))
def test_render_matches_transformers(index, tokenizer):
    """The template rendered by transformers (in .venv-mlxlm) gives the same text and the same token ids."""
    transformers = pytest.importorskip("transformers")
    tok = transformers.AutoTokenizer.from_pretrained(str(TEMPLATE_DIR))
    messages, effort = CONVERSATIONS[index]
    want = tok.apply_chat_template(messages, tokenize=False, reasoning_effort=effort)
    got, _ = render(messages, effort, opener=False)
    assert got == want
    assert tokenizer.encode(got) == tok.encode(want, add_special_tokens=False)


def run(parser, ids):
    events = []
    for t in ids:
        events += parser.feed(t)
        if parser.done:
            break
    if not parser.done:
        events += parser.finish()
    return events


def joined(events, kind):
    return "".join(text for k, text in events if k == kind)


def test_parser_text_mode(tokenizer):
    text = "Merhaba! Çağrı şöyle: ğüşiöç 😀 done."
    parser = OutputParser(tokenizer._tok, thinking=False)
    events = run(parser, tokenizer.encode(text) + [END_MESSAGE, END_SAMPLING])
    assert joined(events, "content") == text
    assert parser.done and parser.finish_reason == "stop"


def test_parser_thinking_then_answer(tokenizer):
    ids = ([CONTENT_THINKING] + tokenizer.encode("Let me think.") + [END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT]
           + tokenizer.encode("The answer is 4.") + [END_MESSAGE, END_SAMPLING])
    parser = OutputParser(tokenizer._tok, thinking=True)
    events = run(parser, ids)
    assert joined(events, "reasoning") == "Let me think."
    assert joined(events, "content") == "The answer is 4."
    assert [k for k, _ in events][0] == "reasoning"
    assert parser.done


def test_parser_length_cut_keeps_text(tokenizer):
    parser = OutputParser(tokenizer._tok, thinking=False)
    events = run(parser, tokenizer.encode("unfinished sentence"))
    assert joined(events, "content") == "unfinished sentence"
    assert not parser.done and parser.finish_reason is None


def test_parser_stop_strings(tokenizer):
    parser = OutputParser(tokenizer._tok, thinking=False, stops=["STOP", "\n\n"])
    events = run(parser, tokenizer.encode("alpha beta STOP gamma"))
    assert joined(events, "content") == "alpha beta "
    assert parser.done and parser.finish_reason == "stop"


def test_stop_matcher_holds_back_partial_matches():
    m = StopMatcher(["</end>"])
    out = m.feed("abc</")
    assert out == "abc"
    out += m.feed("e")
    assert out == "abc"
    out += m.feed("x more")                  # not a stop after all: the held text comes out
    assert out == "abc</ex more" and not m.stopped
    out += m.feed(" and </end> tail")
    assert out == "abc</ex more and " and m.stopped
    assert m.feed("ignored") == "" and m.flush() == ""


def test_stop_matcher_flushes_tail():
    m = StopMatcher(["XYZ"])
    assert m.feed("abcXY") == "abc"
    assert m.flush() == "XY"
