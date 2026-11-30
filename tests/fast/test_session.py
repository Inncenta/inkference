"""Conversation sessions (inkference_fast/session.py): continuing a cache at an offset, rewinding to the last prompt's
end, and exact bookkeeping of the rows a generation leaves in the cache. Slow tests (they load the model)."""
import json
from pathlib import Path

import mlx.core as mx
import pytest

from inkference_fast.draft import DraftModel
from inkference_fast.model import MAX_CHUNK
from inkference_fast.session import Session
from inkference_fast.speculative import STOP_IDS, SpeculativeDecoder

GOLDEN = Path(__file__).resolve().parents[2] / "golden/ollama-0.40.17"
pytestmark = pytest.mark.slow


def golden_ids(name: str) -> list[int]:
    return json.loads((GOLDEN / f"{name}.json").read_text())["prompt_ids"]


@pytest.fixture(scope="module")
def spec(fast_model):
    decoder = SpeculativeDecoder(fast_model, DraftModel.from_store(fast_model))
    decoder.warmup()
    return decoder


def test_offset_prefill_is_bit_identical(fast_model, spec):
    """A prefill continued at offset 2048 equals a one-shot prefill (same chunk boundaries), for the target and
    for the drafter context."""
    ids = (golden_ids("long_1500") * 2)[:2600]
    one = fast_model.new_cache()
    whole = fast_model.prefill_hidden(ids, one)
    two = fast_model.new_cache()
    fast_model.prefill_hidden(ids[:2048], two)
    split = fast_model.prefill_hidden(ids[2048:], two, offset=2048)
    assert mx.array_equal(whole, split).item()

    results = []
    for parts in ([ids], [ids[:2048], ids[2048:]]):
        cache, state = fast_model.new_cache(), spec.draft.new_state()
        offset = 0
        for part in parts:
            hidden = spec.prefill(part, cache, state, offset=offset)
            offset += len(part)
        anchor = int(fast_model.next_token(hidden).item())
        results.append((hidden, spec.draft.propose(state, anchor, len(ids)).tolist()))
    assert mx.array_equal(results[0][0], results[1][0]).item()
    assert results[0][1] == results[1][1]


def test_regenerate_rewinds_to_the_prompt_end(fast_model, spec):
    prompt = golden_ids("fib")
    session = Session(fast_model, spec, capacity=8192)
    first = session.prepare(prompt)
    assert (first.reused, first.prefilled) == (0, len(prompt))
    out1 = list(session.generate(first, 48, STOP_IDS))
    assert out1 == list(spec.generate(prompt, 48))                 # same as a fresh decoder run
    again = session.prepare(prompt)                                 # a regenerate: same prompt
    assert (again.reused, again.prefilled) == (len(prompt), 0)
    assert list(session.generate(again, 48, STOP_IDS)) == out1


def test_rewind_restores_ring_windows_after_a_long_reply(fast_model, spec):
    """More than MAX_CHUNK positions after the checkpoint overwrite the ring slots of the prompt's last window;
    the rewind writes them back, so decoding (target) and drafting (drafter context) continue exactly."""
    prompt = golden_ids("long_1500")[:1300]             # window = positions 276..1299, slots 276..1299
    session = Session(fast_model, spec, capacity=8192)
    prepared = session.prepare(prompt)
    anchor = int(fast_model.next_token(prepared.hidden).item())
    drafts = spec.draft.propose(session.state, anchor, len(prompt)).tolist()
    out1 = list(session.generate(prepared, 24, STOP_IDS))
    session.prepare(prompt)                                         # back to the prompt's end
    filler = (golden_ids("long_1500") * 3)[1300:1300 + MAX_CHUNK + 300]
    session._prefill(prompt + filler, len(prompt), None)            # a long "reply" without a new checkpoint:
    # positions up to 3712 wrap the 3136-slot rings onto slots 0..575, overwriting window positions 276..575
    assert session.length == len(prompt) + len(filler)
    prepared = session.prepare(prompt)
    assert prepared.reused == len(prompt) and prepared.prefilled == 0
    assert spec.draft.propose(session.state, anchor, len(prompt)).tolist() == drafts
    assert list(session.generate(prepared, 24, STOP_IDS)) == out1


@pytest.mark.parametrize("budget", [1, 2, 3, 9, 40])
def test_generation_leaves_exactly_its_rows(fast_model, spec, budget):
    """Stops and budgets inside an accepted burst keep only the rows of emitted tokens (before step 5 up to 6 extra
    rows stayed), and the drafter context stays in step with the target cache."""
    prompt = golden_ids("json")
    session = Session(fast_model, spec, capacity=8192)
    prepared = session.prepare(prompt)
    produced = []
    out = list(session.generate(prepared, budget, STOP_IDS, record=produced))
    assert out == produced == list(fast_model.generate(prompt, budget))[:len(out)]
    assert len(prompt) + len(out) - 1 <= session.length <= len(prompt) + len(out)
    assert session.ids == (prompt + out)[:session.length]
    assert session.state.length + session.state.pending_rows == session.length
    held = session.length
    nxt = session.prepare(prompt + out + [200006, 200000, 200004] + golden_ids("fib")[-20:])
    assert nxt.reused == held


def test_second_turn_reuses_the_conversation(fast_model, spec):
    """Turn 2 prefills only its new tokens. Its state is bit-identical to rebuilding the same rows by plain single
    steps (verify rows equal decode steps), and its next-token distribution is close to a fresh prefill of the
    whole conversation. That path computes the reply rows as prefill rows instead of decode steps; step 4 measured
    decode vs 9-row forwards at mean |dlogprob| 0.14 per position, and here (64 reply rows) TV was 0.15 with the
    same argmax, so the bound only catches gross errors (the exact check above is the real one)."""
    prompt = golden_ids("lru")
    session = Session(fast_model, spec, capacity=8192)
    reply = list(session.generate(session.prepare(prompt), 64, STOP_IDS))
    turn2 = prompt + reply + [200006, 200000, 200004] + golden_ids("json")[-40:] + [200010, 200001, 200004]
    held = session.length
    prepared = session.prepare(turn2)
    assert prepared.reused == held and prepared.prefilled == len(turn2) - held

    cache = fast_model.new_cache()
    fast_model.prefill_hidden(prompt, cache)
    for pos in range(len(prompt), held):
        fast_model.forward(mx.array([[turn2[pos]]], dtype=mx.int32), cache, pos)
    rebuilt = fast_model.prefill_hidden(turn2[held:], cache, offset=held)
    assert mx.array_equal(rebuilt, prepared.hidden).item()

    got = fast_model.logits(prepared.hidden)[0, 0]
    ref = fast_model.prefill(turn2, fast_model.new_cache())
    lp, lr = got - mx.logsumexp(got), ref - mx.logsumexp(ref)
    tv = 0.5 * mx.sum(mx.abs(mx.exp(lp) - mx.exp(lr))).item()
    top = mx.exp(mx.max(lr)).item()
    print(f"turn 2: reused {prepared.reused}, prefilled {prepared.prefilled}; vs fresh prefill: TV {tv:.2e}, "
          f"argmax {mx.argmax(lp).item()} vs {mx.argmax(lr).item()} (top p {top:.2f})")
    assert tv < 0.3
    if top > 0.6:
        assert mx.argmax(lp).item() == mx.argmax(lr).item()
