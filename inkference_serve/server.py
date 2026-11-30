"""OpenAI-compatible HTTP server for the fast engine (standard library only, like Strata's server).

Endpoints: GET /v1/models, POST /v1/chat/completions (streaming or not), GET /health, OPTIONS (CORS).
One worker thread owns the engine (every MLX call happens there) and answers requests one at a time, in arrival
order; HTTP handler threads render prompts, queue jobs and stream the worker's events back.

Responses carry OpenAI `usage` (with prompt_tokens_details.cached_tokens) and llama.cpp-style `timings`
(prompt_n, prompt_ms, predicted_n, predicted_ms, cache_n, draft_n, draft_n_accepted), the fields Strata returns,
so clients written for Strata (bench_compare.py among them) work unchanged.
"""
from __future__ import annotations

import gc
import json
import os
import queue
import secrets
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .chat import TEXT_STOPS, THINKING_STOPS, ChatError, OutputParser, effort_value, render
from .engine import Cancelled, make_engine
from .settings import Settings, describe, log_file, state_file

KEEPALIVE_S = 5.0
MAX_BODY = 64 << 20


def log(line: str) -> None:
    print(line, flush=True)


class RequestError(Exception):
    def __init__(self, message: str, status: int = 400, param: str | None = None):
        super().__init__(message)
        self.status, self.param = status, param


@dataclass
class Sampling:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    seed: int | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0


@dataclass
class Job:
    ids: list[int]
    max_tokens: int
    stops: list[str]
    thinking: bool
    sampling: Sampling
    events: queue.Queue = field(default_factory=queue.Queue)
    cancel: threading.Event = field(default_factory=threading.Event)

    @property
    def stop_ids(self):
        return THINKING_STOPS if self.thinking else TEXT_STOPS


# ---------------------------------------------------------------- the worker
class Worker(threading.Thread):
    def __init__(self, settings: Settings):
        super().__init__(name="inkference-engine", daemon=True)
        self.settings = settings
        self.jobs: queue.Queue = queue.Queue()
        self.engine = None
        self.tokenizer = None
        self.state = "loading"
        self.phase = "loading the model"
        self.error: str | None = None
        self.failed = threading.Event()
        self.ready = threading.Event()
        self.busy = False
        self.answered = 0
        self.last: dict | None = None
        self.memory = (0.0, 0.0)
        self.cached = 0
        self.last_activity = time.time()
        self.current: Job | None = None

    # -- lifecycle
    def run(self) -> None:
        try:
            self._load()
        except Exception as e:               # a failed first load ends the server (launch shows the log)
            self.error = f"{type(e).__name__}: {e}"
            self.state = "error"
            log(f"[inkference] could not start: {self.error}")
            self.failed.set()
            return
        s = self.settings
        log(f"ready: {s.url}/v1  (OpenAI: /v1/chat/completions, context {s.context} tokens, "
            f"drafting {'on' if s.drafting else 'off'})")
        self.ready.set()
        idle = self.settings.idle_unload * 60
        poll = max(0.05, min(10.0, idle / 4)) if idle else 10.0
        while True:
            try:
                job = self.jobs.get(timeout=poll)
            except queue.Empty:
                self._maybe_unload()
                continue
            if job is None:
                break
            try:
                if self.engine is None:
                    self._reload()
                self._process(job)
            except Exception as e:
                log(f"[inkference] error: {type(e).__name__}: {e}")
                traceback.print_exc(file=sys.stdout)
                job.events.put(("error", f"{type(e).__name__}: {e}"))
                if self.engine is not None:
                    try:
                        self.engine.forget()
                    except Exception:
                        pass
            finally:
                self.busy, self.current = False, None
                self.last_activity = time.time()
        if self.engine is not None:
            self.engine.close()

    def _load(self) -> None:
        self.state, self.phase = "loading", "loading the model"
        self.engine = make_engine(self.settings, log)
        self.tokenizer = self.engine.tokenizer
        self.memory = self.engine.memory()
        self.state, self.phase = "ready", ""

    def _reload(self) -> None:
        log("[inkference] reloading the model for a new request ...")
        try:
            self._load()
        except Exception:
            self.state = "unloaded"
            raise

    def _maybe_unload(self) -> None:
        minutes = self.settings.idle_unload
        if minutes and self.engine is not None and not self.busy and self.jobs.empty() \
                and time.time() - self.last_activity > minutes * 60:
            self.engine.close()
            self.engine = None
            gc.collect()
            self.state, self.cached, self.memory = "unloaded", 0, (0.0, 0.0)
            log(f"[inkference] idle for {minutes:g} min: model unloaded (it reloads on the next request)")

    def stop(self) -> None:
        current = self.current
        if current is not None:
            current.cancel.set()
        while True:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                break
            if job is not None:
                job.events.put(("error", "the server is shutting down"))
        self.jobs.put(None)

    def submit(self, job: Job) -> None:
        self.jobs.put(job)

    # -- one request
    def _process(self, job: Job) -> None:
        engine = self.engine
        if job.cancel.is_set():
            job.events.put(("done", "cancelled", {}, {}))
            return
        self.busy, self.current = True, job
        total = len(job.ids)
        t0 = time.perf_counter()
        shown = [t0]
        reused: list = []                        # the first call reports where the prefill starts

        def on_chunk(done: int) -> None:
            if job.cancel.is_set():
                raise Cancelled()
            now = time.perf_counter()
            if not reused:
                reused.append(done)
            if now - shown[0] >= 1.0 and done < total:
                shown[0] = now
                log(f"[inkference] reading the prompt: {done:,} of {total:,} tokens"
                    f"{f' ({reused[0]:,} reused)' if reused[0] else ''}, {now - t0:.0f} s so far")

        try:
            prepared = engine.prepare(job.ids, on_chunk)
        except Cancelled:
            self.cached = engine.cached_tokens()
            log(f"[inkference] cancelled while reading the prompt ({total:,} tokens)")
            job.events.put(("done", "cancelled", {}, {}))
            return
        t1 = time.perf_counter()
        parser = OutputParser(engine.tokenizer._tok, job.thinking, job.stops)
        produced = 0
        last_shown = t1
        cancelled = False
        generator = engine.generate(prepared, job.max_tokens, job.stop_ids, job.sampling)
        try:
            for token in generator:
                produced += 1
                for kind, text in parser.feed(token):
                    job.events.put(("delta", kind, text))
                if parser.done:
                    break
                if job.cancel.is_set():
                    cancelled = True
                    break
                now = time.perf_counter()
                if now - last_shown >= 1.0:
                    last_shown = now
                    phase = "thinking" if parser.kind == "reasoning" else "answering"
                    log(f"[inkference] {phase}: {produced} of max {job.max_tokens} tokens, "
                        f"{produced / (now - t1):.1f} tok/s, {now - t0:.0f} s")
        finally:
            generator.close()
        t2 = time.perf_counter()
        for kind, text in parser.finish():
            job.events.put(("delta", kind, text))
        finish = "cancelled" if cancelled else (parser.finish_reason or "length")
        drafts = engine.drafts
        timings = {"cache_n": prepared.reused, "prompt_n": prepared.prefilled, "prompt_ms": (t1 - t0) * 1e3,
                   "prompt_per_second": prepared.prefilled / (t1 - t0) if prepared.prefilled and t1 > t0 else None,
                   "predicted_n": produced, "predicted_ms": (t2 - t1) * 1e3,
                   "predicted_per_second": produced / (t2 - t1) if t2 > t1 else None,
                   "draft_n": drafts.drafted, "draft_n_accepted": drafts.accepted}
        usage = {"prompt_tokens": total, "completion_tokens": produced, "total_tokens": total + produced,
                 "prompt_tokens_details": {"cached_tokens": prepared.reused}}
        self.answered += 1
        self.cached = engine.cached_tokens()
        self.memory = engine.memory()
        self.last = {"prompt_tokens": total, "reused": prepared.reused, "prompt_ms": timings["prompt_ms"],
                     "prompt_per_second": timings["prompt_per_second"], "tokens": produced,
                     "decode_per_second": timings["predicted_per_second"], "drafted": drafts.drafted,
                     "accepted": drafts.accepted, "finish": finish, "at": time.time()}
        rate = f"{produced / (t2 - t1):.1f} tok/s" if t2 > t1 and produced > 1 else "no speed"
        prompt = f"prompt {total:,}"
        if prepared.prefilled:
            prompt += f" at {prepared.prefilled / (t1 - t0):.0f} tok/s"
        if prepared.reused:
            prompt += f", {prepared.reused:,} reused"
        accepted = f"; drafts {drafts.accepted / drafts.drafted:.0%} accepted" if drafts.drafted else ""
        log(f"[inkference] done: {produced} tokens in {t2 - t1:.1f} s ({rate}; {prompt}{accepted}) ({finish})")
        job.events.put(("done", finish, usage, timings))

    def health(self) -> dict:
        s = self.settings
        out = {"status": self.state, "model": s.model_name, "engine": s.engine, "context": s.context,
               "drafting": s.drafting, "effort": s.effort, "sampling": s.sampling_text(), "busy": self.busy,
               "queued": self.jobs.qsize(), "requests": self.answered, "cached_tokens": self.cached,
               "memory_gb": {"active": round(self.memory[0], 2), "peak": round(self.memory[1], 2)},
               "last": self.last, "pid": os.getpid(), "url": s.url}
        if self.phase:
            out["phase"] = self.phase
        if self.error:
            out["error"] = self.error
        return out


# ---------------------------------------------------------------- requests
def _number(body: dict, name: str, default, kind=float, lo=None, hi=None, lo_open=False):
    value = body.get(name)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise RequestError(f"{name} must be a number", param=name)
    try:
        value = kind(value)
    except ValueError:
        raise RequestError(f"{name} must be a number", param=name) from None
    if (lo is not None and (value <= lo if lo_open else value < lo)) or (hi is not None and value > hi):
        raise RequestError(f"{name} is out of range", param=name)
    return value


def parse_chat(body: dict, s: Settings) -> dict:
    if not isinstance(body, dict):
        raise RequestError("the request body must be a JSON object")
    if body.get("n") not in (None, 1):
        raise RequestError("only n = 1 is supported", param="n")
    if body.get("logprobs") or body.get("top_logprobs"):
        raise RequestError("logprobs are not supported by this server", param="logprobs")
    if body.get("logit_bias"):
        raise RequestError("logit_bias is not supported by this server", param="logit_bias")
    if body.get("tools") or body.get("functions"):
        raise RequestError("tool calls are not supported by this server", param="tools")
    fmt = body.get("response_format")
    if fmt not in (None, {}) and not (isinstance(fmt, dict) and fmt.get("type") in (None, "text")):
        raise RequestError("response_format other than text is not supported", param="response_format")
    stop = body.get("stop")
    if stop is None:
        stops = []
    elif isinstance(stop, str):
        stops = [stop]
    elif isinstance(stop, list) and len(stop) <= 4 and all(isinstance(x, str) for x in stop):
        stops = list(stop)
    else:
        raise RequestError("stop must be a string or a list of up to 4 strings", param="stop")
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise RequestError("max_tokens must be an integer", param="max_tokens")
        if max_tokens <= 0:
            max_tokens = None                  # 0 or -1: the rest of the context, as Strata
    seed = body.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise RequestError("seed must be an integer", param="seed")
    repetition = body.get("repetition_penalty", body.get("repeat_penalty"))
    sampling = Sampling(
        temperature=_number(body, "temperature", s.temperature, lo=0.0, hi=5.0),
        top_p=_number(body, "top_p", s.top_p, lo=0.0, hi=1.0, lo_open=True),
        top_k=_number(body, "top_k", s.top_k, kind=int, lo=0),
        min_p=_number(body, "min_p", s.min_p, lo=0.0, hi=1.0),
        seed=seed if seed is None or seed > 0 else None,
        presence_penalty=_number(body, "presence_penalty", 0.0, lo=-2.0, hi=2.0),
        frequency_penalty=_number(body, "frequency_penalty", 0.0, lo=-2.0, hi=2.0),
        repetition_penalty=_number({"r": repetition}, "r", 1.0, lo=0.0, hi=10.0, lo_open=True))
    effort = body.get("reasoning_effort")
    if effort is None and isinstance(body.get("reasoning"), dict):
        effort = body["reasoning"].get("effort")
    if effort is None:
        effort = s.effort
    options = body.get("stream_options") or {}
    return {"messages": body.get("messages"), "stops": stops, "max_tokens": max_tokens, "sampling": sampling,
            "effort": effort, "stream": bool(body.get("stream")),
            "include_usage": bool(isinstance(options, dict) and options.get("include_usage"))}


class App:
    def __init__(self, settings: Settings, key: str | None, worker: Worker):
        self.settings, self.key, self.worker = settings, key, worker
        self.created = int(time.time())


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "inkference"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):         # requests are logged by the worker
            pass

        # -- plumbing
        def _cors(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, x-api-key")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def send_json(self, status: int, obj) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def send_error_json(self, status: int, message: str, kind: str = "invalid_request_error",
                            param: str | None = None) -> None:
            self.send_json(status, {"error": {"message": message, "type": kind, "param": param, "code": None}})

        def _authorized(self) -> bool:
            if not app.key:
                return True
            given = self.headers.get("x-api-key") or ""
            auth = self.headers.get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                given = auth[7:].strip()
            if secrets.compare_digest(given.encode(), app.key.encode()):
                return True
            self.send_error_json(401, "missing or wrong API key", "authentication_error")
            return False

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise RequestError("request body too large", 413)
            raw = self.rfile.read(length) if length else b""
            try:
                return json.loads(raw or b"{}")
            except json.JSONDecodeError as e:
                raise RequestError(f"the request body is not valid JSON: {e}") from None

        # -- routes
        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = urlparse(self.path).path.rstrip("/")
            if path in ("/health", "/v1/health"):
                return self.send_json(200, app.worker.health())
            if path in ("/v1/models", "/models"):
                if self._authorized():
                    self.send_json(200, {"object": "list", "data": [
                        {"id": app.settings.model_name, "object": "model", "created": app.created,
                         "owned_by": "inkference-fast", "context_length": app.settings.context}]})
                return
            self.send_error_json(404, f"no route {path}", "not_found_error")

        def do_POST(self):
            path = urlparse(self.path).path.rstrip("/")
            if path not in ("/v1/chat/completions", "/chat/completions"):
                return self.send_error_json(404, f"no route {path}", "not_found_error")
            if not self._authorized():
                return
            try:
                self._chat()
            except RequestError as e:
                self.send_error_json(e.status, str(e), param=e.param)
            except ChatError as e:
                self.send_error_json(400, str(e), param="messages")

        def _chat(self):
            body = self._body()
            worker, s = app.worker, app.settings
            if worker.state == "loading" and not worker.ready.is_set():
                raise RequestError("the model is still loading; try again in a few seconds", 503)
            if worker.state == "error":
                raise RequestError(f"the engine failed: {worker.error}", 503)
            req = parse_chat(body, s)
            effort_value(req["effort"])                          # validate before rendering
            text, thinking = render(req["messages"], req["effort"])
            ids = worker.tokenizer.encode(text)
            room = s.context - len(ids)
            if room <= 0:
                raise RequestError(f"the prompt has {len(ids):,} tokens but the context holds {s.context:,} "
                                   f"(start the server with a larger --context)", param="messages")
            max_tokens = min(x for x in (req["max_tokens"], s.max_tokens, room) if x)
            job = Job(ids, max_tokens, req["stops"], thinking, req["sampling"])
            worker.submit(job)
            if req["stream"]:
                self._stream(job, req)
            else:
                self._complete(job)

        def _chunk(self, cid, created, delta, finish=None, **extra):
            out = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": app.settings.model_name,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            out.update(extra)
            return out

        def _stream(self, job: Job, req: dict):
            cid, created = f"chatcmpl-{secrets.token_hex(12)}", int(time.time())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            self.close_connection = True

            def send(obj):
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()

            try:
                send(self._chunk(cid, created, {"role": "assistant", "content": ""}))
                while True:
                    try:
                        event = job.events.get(timeout=KEEPALIVE_S)
                    except queue.Empty:
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    if event[0] == "delta":
                        field_name = "reasoning_content" if event[1] == "reasoning" else "content"
                        send(self._chunk(cid, created, {field_name: event[2]}))
                    elif event[0] == "done":
                        _, finish, usage, timings = event
                        finish = "stop" if finish == "cancelled" else finish
                        send(self._chunk(cid, created, {}, finish, timings=timings))
                        if req["include_usage"]:
                            send({"id": cid, "object": "chat.completion.chunk", "created": created,
                                  "model": app.settings.model_name, "choices": [], "usage": usage})
                        break
                    else:
                        send({"error": {"message": event[1], "type": "server_error", "param": None, "code": None}})
                        break
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                job.cancel.set()                     # the client went away: stop generating for it

        def _complete(self, job: Job):
            parts = {"reasoning": [], "content": []}
            while True:
                event = job.events.get()
                if event[0] == "delta":
                    parts[event[1]].append(event[2])
                elif event[0] == "done":
                    _, finish, usage, timings = event
                    break
                else:
                    return self.send_error_json(500, event[1], "server_error")
            message = {"role": "assistant", "content": "".join(parts["content"])}
            if parts["reasoning"]:
                message["reasoning_content"] = "".join(parts["reasoning"])
            self.send_json(200, {"id": f"chatcmpl-{secrets.token_hex(12)}", "object": "chat.completion",
                                 "created": int(time.time()), "model": app.settings.model_name,
                                 "choices": [{"index": 0, "message": message,
                                              "finish_reason": "stop" if finish == "cancelled" else finish}],
                                 "usage": usage, "timings": timings})

    return Handler


# ---------------------------------------------------------------- the serve command
def write_state(settings: Settings, logging_to_file: bool) -> None:
    path = state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"pid": os.getpid(), "url": settings.url, "started": time.time(),
            "settings": settings.__dict__, "log": str(log_file()) if logging_to_file else None}
    path.write_text(json.dumps(data, indent=2) + "\n")


def clear_state() -> None:
    path = state_file()
    try:
        if json.loads(path.read_text()).get("pid") == os.getpid():
            path.unlink()
    except (OSError, ValueError):
        pass


def serve(settings: Settings, key: str | None, logging_to_file: bool = False) -> int:
    """Run the server in the foreground until SIGINT/SIGTERM. Returns the exit code."""
    worker = Worker(settings)
    app = App(settings, key, worker)
    try:
        httpd = ThreadingHTTPServer((settings.host, settings.port), make_handler(app))
    except OSError as e:
        log(f"[inkference] cannot listen on {settings.host}:{settings.port}: {e.strerror or e}")
        return 1
    httpd.daemon_threads = True
    write_state(settings, logging_to_file)
    log("[inkference] starting\n" + describe(settings))
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    threading.Thread(target=httpd.serve_forever, name="inkference-http", daemon=True).start()
    worker.start()
    code = 0
    try:
        while not stop.wait(0.25):
            if worker.failed.is_set():
                code = 1
                break
    finally:
        log("[inkference] stopping ...")
        worker.stop()
        httpd.shutdown()
        worker.join(timeout=30)
        httpd.server_close()
        clear_state()
        log("[inkference] stopped")
    return code
