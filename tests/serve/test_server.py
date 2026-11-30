"""The HTTP server (inkference_serve/server.py) against the mock engine: routes, OpenAI response shapes, streaming,
errors, auth, CORS, keep-alive, cancellation and conversation reuse. No model is loaded."""
import http.client
import json
import os
import socket
import threading
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer

import pytest

import inkference_serve.server as server_mod
from inkference_serve.server import App, Worker, make_handler
from inkference_serve.settings import Settings


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def running_server(key=None, env=None, **overrides):
    settings = Settings(engine="mock", port=free_port(), context=4096, **overrides)
    saved = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    worker = Worker(settings)
    app = App(settings, key, worker)
    httpd = ThreadingHTTPServer(("127.0.0.1", settings.port), make_handler(app))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    worker.start()
    try:
        assert worker.ready.wait(60), worker.error
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    try:
        yield settings.port, worker
    finally:
        worker.stop()
        httpd.shutdown()
        httpd.server_close()


@pytest.fixture(scope="module")
def srv():
    with running_server() as (port, worker):
        yield port, worker


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    data = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=data, headers={"Content-Type": "application/json", **(headers or {})})
    r = conn.getresponse()
    raw = r.read()
    conn.close()
    try:
        return r.status, json.loads(raw), r
    except ValueError:
        return r.status, raw.decode(), r


def chat(port, **body):
    body.setdefault("messages", [{"role": "user", "content": "Hello there"}])
    return call(port, "POST", "/v1/chat/completions", body)


def sse(port, body, headers=None):
    """Streams a request; returns (events, comments)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    conn.request("POST", "/v1/chat/completions", body=json.dumps({**body, "stream": True}).encode(),
                 headers={"Content-Type": "application/json", **(headers or {})})
    r = conn.getresponse()
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream"
    events, comments = [], 0
    for line in r.read().decode().split("\n"):
        if line.startswith("data: "):
            events.append(line[6:] if line[6:] == "[DONE]" else json.loads(line[6:]))
        elif line.startswith(":"):
            comments += 1
    conn.close()
    return events, comments


def test_health_and_models(srv):
    port, _ = srv
    status, health, _ = call(port, "GET", "/health")
    assert status == 200 and health["status"] == "ready" and health["engine"] == "mock"
    status, models, _ = call(port, "GET", "/v1/models")
    assert status == 200 and models["data"][0]["id"] == "inkling-2-mini"
    assert call(port, "GET", "/nope")[0] == 404


def test_completion_shape(srv):
    port, _ = srv
    status, out, _ = chat(port, model="anything-goes", temperature=0)
    assert status == 200, out
    n = out["usage"]["prompt_tokens"]
    assert out["object"] == "chat.completion" and out["model"] == "inkling-2-mini"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": f"Mock answer to a prompt of {n} tokens."}
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"]["completion_tokens"] == out["timings"]["predicted_n"] > 0
    for key in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms", "cache_n", "draft_n", "draft_n_accepted"):
        assert key in out["timings"]


def test_streaming_format(srv):
    port, _ = srv
    events, _ = sse(port, {"messages": [{"role": "user", "content": "Stream it"}],
                           "stream_options": {"include_usage": True}})
    assert events[-1] == "[DONE]"
    assert events[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events[1:-2])
    finish = events[-3]
    usage = events[-2]
    assert finish["choices"][0]["finish_reason"] == "stop" and "timings" in finish
    assert usage["choices"] == [] and text == f"Mock answer to a prompt of {usage['usage']['prompt_tokens']} tokens."


def test_thinking_returns_reasoning(srv):
    port, _ = srv
    status, out, _ = chat(port, reasoning_effort="high")
    message = out["choices"][0]["message"]
    assert message["reasoning_content"] == "Thinking it over."
    assert message["content"].startswith("Mock answer")
    events, _ = sse(port, {"messages": [{"role": "user", "content": "x"}], "reasoning": {"effort": "low"}})
    kinds = [k for e in events[1:-1] for k in e["choices"][0]["delta"] if k in ("content", "reasoning_content")]
    assert kinds[0] == "reasoning_content" and kinds[-1] == "content"


def test_second_turn_reports_cached_tokens(srv):
    port, _ = srv
    first_messages = [{"role": "user", "content": "First question, please answer."}]
    _, first, _ = chat(port, messages=first_messages)
    answer = first["choices"][0]["message"]["content"]
    _, second, _ = chat(port, messages=first_messages + [{"role": "assistant", "content": answer},
                                                          {"role": "user", "content": "And a follow-up."}])
    cached = second["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached == first["usage"]["prompt_tokens"] + first["usage"]["completion_tokens"]
    assert second["timings"]["prompt_n"] == second["usage"]["prompt_tokens"] - cached


@pytest.mark.parametrize("body,param", [
    ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
    ({"n": 2}, "n"),
    ({"temperature": -1}, "temperature"),
    ({"top_p": 0}, "top_p"),
    ({"logprobs": True}, "logprobs"),
    ({"stop": ["a", "b", "c", "d", "e"]}, "stop"),
    ({"max_tokens": "ten"}, "max_tokens"),
    ({"response_format": {"type": "json_schema"}}, "response_format"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "messages"),
    ({"messages": [{"role": "narrator", "content": "x"}]}, "messages"),
    ({"reasoning_effort": "ultra"}, "messages"),
])
def test_bad_requests(srv, body, param):
    port, _ = srv
    status, out, _ = chat(port, **body)
    assert status == 400 and out["error"]["param"] == param, out


def test_context_overflow_and_length(srv):
    port, _ = srv
    status, out, _ = chat(port, messages=[{"role": "user", "content": "word " * 5000}])
    assert status == 400 and "context" in out["error"]["message"]
    status, out, _ = chat(port, max_tokens=3)
    assert out["choices"][0]["finish_reason"] == "length" and out["usage"]["completion_tokens"] == 3


def test_stop_strings(srv):
    port, _ = srv
    _, out, _ = chat(port, stop=["answer"])
    assert out["choices"][0]["message"]["content"] == "Mock " and out["choices"][0]["finish_reason"] == "stop"


def test_api_key_and_cors():
    with running_server(key="s3cret") as (port, _):
        assert chat(port)[0] == 401
        assert call(port, "GET", "/v1/models")[0] == 401
        assert call(port, "GET", "/health")[0] == 200
        assert call(port, "GET", "/v1/models", headers={"Authorization": "Bearer s3cret"})[0] == 200
        status, _, _ = call(port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}]},
                            headers={"x-api-key": "s3cret"})
        assert status == 200
        status, _, r = call(port, "OPTIONS", "/v1/chat/completions")
        assert status == 204 and r.getheader("Access-Control-Allow-Origin") == "*"


def test_keepalive_while_the_prompt_is_read(monkeypatch):
    monkeypatch.setattr(server_mod, "KEEPALIVE_S", 0.1)
    with running_server(env={"INKFERENCE_MOCK_PREFILL": "0.3"}) as (port, _):
        events, comments = sse(port, {"messages": [{"role": "user", "content": "word " * 1500}]})
        assert comments >= 3 and events[-1] == "[DONE]"


def test_client_disconnect_cancels():
    with running_server(env={"INKFERENCE_MOCK_DELAY": "0.15"}) as (port, worker):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"messages": [{"role": "user", "content": "slow please"}], "stream": True}).encode(),
            headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        r.fp.readline()                                  # the first event arrives
        r.close()                                        # the response owns the socket (Connection: close)
        conn.close()
        deadline = time.time() + 10
        while time.time() < deadline and not (worker.last and worker.last["finish"] == "cancelled"):
            time.sleep(0.05)
        assert worker.last["finish"] == "cancelled"
        assert worker.last["tokens"] < 10                # it stopped instead of finishing the ~15-token answer


def test_requests_queue_one_at_a_time():
    with running_server(env={"INKFERENCE_MOCK_DELAY": "0.02"}) as (port, worker):
        results = []
        threads = [threading.Thread(target=lambda: results.append(chat(port)[0])) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert results == [200, 200, 200] and worker.answered == 3


def test_idle_unload_and_reload():
    with running_server(idle_unload=0.004) as (port, worker):          # 0.24 s
        assert chat(port)[0] == 200
        deadline = time.time() + 10
        while time.time() < deadline and worker.state != "unloaded":
            time.sleep(0.05)
        assert worker.state == "unloaded" and call(port, "GET", "/health")[1]["status"] == "unloaded"
        status, out, _ = chat(port)                                     # reloads on demand
        assert status == 200 and out["choices"][0]["message"]["content"].startswith("Mock answer")
        assert worker.answered == 2
