"""The server with the real fast engine (slow: loads the model; Ollama, Strata and other GPU work must be stopped).

Greedy answers through the server are the same with drafting on and off (speculative decoding is lossless and a new
conversation is prefilled from position 0 exactly like an in-process run); a second turn reuses the first turn's
rows; sampled requests draft and repeat with a seed. Run: pytest -m slow tests/serve/test_server_model.py -s"""
import http.client
import json
import socket
import threading
from http.server import ThreadingHTTPServer

import pytest

from bench_compare import DECODE_PROMPTS
from conftest import _no_resident_model
from inkference_serve.server import App, Worker, make_handler
from inkference_serve.settings import Settings

pytestmark = pytest.mark.slow


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, **overrides):
        _no_resident_model()
        self.settings = Settings(engine="fast", port=free_port(), context=16384, **overrides)
        self.worker = Worker(self.settings)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.settings.port), make_handler(App(self.settings, None,
                                                                                            self.worker)))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.worker.start()
        assert self.worker.ready.wait(600), self.worker.error

    def chat(self, messages, **body):
        conn = http.client.HTTPConnection("127.0.0.1", self.settings.port, timeout=600)
        conn.request("POST", "/v1/chat/completions", body=json.dumps({"messages": messages, **body}).encode(),
                     headers={"Content-Type": "application/json"})
        out = json.loads(conn.getresponse().read())
        conn.close()
        return out

    def close(self):
        self.worker.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.worker.join(60)
        import gc
        import mlx.core as mx
        gc.collect()
        mx.clear_cache()


def answers(server: Server, **body) -> dict:
    return {name: server.chat([{"role": "user", "content": prompt}], max_tokens=96, **body)
            for name, prompt in DECODE_PROMPTS.items()}


def test_server_greedy_is_lossless_and_reuses_turns():
    spec = Server(drafting=True)
    try:
        with_drafts = answers(spec, temperature=0)
        for name, out in with_drafts.items():
            t = out["timings"]
            print(f"{name}: {t['predicted_n']} tokens at {t['predicted_per_second']:.1f} tok/s, drafts "
                  f"{t['draft_n_accepted']}/{t['draft_n']}")
        first = [{"role": "user", "content": DECODE_PROMPTS["lru"]}]
        turn1 = spec.chat(first, max_tokens=96, temperature=0)
        reply = turn1["choices"][0]["message"]["content"]
        regen = spec.chat(first, max_tokens=96, temperature=0)          # a regenerate rewinds to the prompt's end
        assert regen["choices"][0]["message"]["content"] == reply
        assert regen["usage"]["prompt_tokens_details"]["cached_tokens"] == turn1["usage"]["prompt_tokens"]
        turn2 = spec.chat(first + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": "Now add a docstring to every method."}],
                          max_tokens=32, temperature=0)
        cached = turn2["usage"]["prompt_tokens_details"]["cached_tokens"]
        held = turn1["usage"]["prompt_tokens"] + turn1["usage"]["completion_tokens"]
        print(f"turn 2: {turn2['usage']['prompt_tokens']} prompt tokens, {cached} reused (turn 1 held {held})")
        assert held - 1 <= cached <= held       # the re-sent reply tokenizes as generated: all of it is reused

        sampled = [spec.chat(first, max_tokens=64, temperature=1.0, top_p=0.95, seed=7) for _ in range(2)]
        texts = [s["choices"][0]["message"]["content"] for s in sampled]
        assert texts[0] == texts[1] and sampled[0]["timings"]["draft_n"] > 0
        unseeded = spec.chat(first, max_tokens=64, temperature=1.0)
        assert unseeded["timings"]["predicted_n"] > 0
        penalized = spec.chat(first, max_tokens=32, temperature=0.8, presence_penalty=0.5)
        assert penalized["timings"]["draft_n"] == 0                                # penalties: plain steps
    finally:
        spec.close()
    plain = Server(drafting=False)
    try:
        without = answers(plain, temperature=0)
    finally:
        plain.close()
    for name in DECODE_PROMPTS:
        assert with_drafts[name]["choices"][0]["message"] == without[name]["choices"][0]["message"], name
