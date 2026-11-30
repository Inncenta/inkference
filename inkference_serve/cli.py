"""The `inkference` command: serve Inkling 2 Mini with the fast engine behind an OpenAI-compatible API, managed like
Strata (`strata launch` / `serve` / `status` / `logs`)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .settings import (Settings, add_serving_flags, api_key, config_dir, describe, list_presets, load_preset, log_file,
                       preset_path, resolve, save_preset, state_file)

VERSION = "0.5.0"
EXAMPLES = """examples:
  inkference launch                                   start with the defaults (32k context, drafting on, port 8080)
  inkference launch --context 64k --save-preset long  set choices, save them as a preset, start
  inkference launch --preset long                     start a saved preset
  inkference launch --access lan --api-key-env INKFERENCE_KEY
                                                   serve your network, with the key from $INKFERENCE_KEY
  inkference launch --status | --stop | --list-presets | --delete-preset NAME
  inkference status                                   what is running, memory, the last request's speeds
  inkference logs -f                                  follow the server's log
  inkference stop

clients: base URL http://127.0.0.1:8080/v1, model inkling-2-mini (any name works), OpenAI chat completions with
streaming; requests may set temperature, top_p, top_k, min_p, seed, stop, max_tokens and reasoning_effort."""


def say(line: str = "") -> None:
    print(line, flush=True)


def fail(message: str, code: int = 1) -> int:
    print(f"inkference: {message}", file=sys.stderr, flush=True)
    return code


# ---------------------------------------------------------------- the running server
def _alive(pid: int) -> bool:
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:      # our own child that exited (a zombie until reaped)
            return False
    except ChildProcessError:
        pass                                           # not our child: launchd reaps it
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _is_ours(pid: int) -> bool:
    """The PID belongs to an inkference server (not a recycled PID of some other program)."""
    out = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout
    return "inkference_serve" in out or re.search(r"\binkference\b.*\bserve\b", out) is not None


def running() -> dict | None:
    """The state file of a live server, or None (a stale file is removed)."""
    path = state_file()
    try:
        data = json.loads(path.read_text())
        pid = int(data["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if _alive(pid) and _is_ours(pid):
        return data
    try:
        path.unlink()
    except OSError:
        pass
    return None


def fetch_health(url: str, timeout: float = 2.0) -> dict | None:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=timeout) as r:
            return json.loads(r.read())
    except (urllib.error.URLError, OSError, ValueError):
        return None


def stop_server(current: dict, wait: float = 60.0) -> bool:
    pid = int(current["pid"])
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    deadline = time.time() + wait
    while time.time() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.2)
    say(f"the server (pid {pid}) did not stop within {wait:.0f} s; ending it at once")
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    time.sleep(0.5)
    return not _alive(pid)


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def _model_is_free(settings: Settings) -> str | None:
    """Two ~21 GB copies of the model do not fit in memory: refuse while Ollama or Strata holds it."""
    if settings.engine == "mock":
        return None
    from inkference_ref.store import assert_ollama_unloaded
    try:
        assert_ollama_unloaded()
    except RuntimeError as e:
        return str(e)
    return None


def _sharing_check(args, settings: Settings, key: str | None) -> str | None:
    if (settings.access == "lan" or settings.listen) and not key and not settings.no_api_key:
        return ("sharing beyond this computer needs an API key: --api-key KEY, --api-key-env NAME, or --no-api-key "
                "to share without one")
    return None


def _ready_line(settings: Settings) -> str:
    return (f"ready: {settings.url}/v1  (OpenAI: /v1/chat/completions, context {settings.context} tokens, "
            f"drafting {'on' if settings.drafting else 'off'})")


# ---------------------------------------------------------------- commands
def cmd_launch(args) -> int:
    if args.list_presets:
        return cmd_presets(argparse.Namespace(action="list", name=None))
    if args.delete_preset:
        return cmd_presets(argparse.Namespace(action="delete", name=args.delete_preset))
    if args.status:
        return cmd_status(argparse.Namespace(json=False))
    if args.stop:
        return cmd_stop(argparse.Namespace(wait=60.0))
    settings = resolve(args)
    key = api_key(args, settings) or os.environ.get("INKFERENCE_API_KEY")
    problem = _sharing_check(args, settings, key)
    if problem:
        return fail(problem)
    if args.save_preset:
        path = save_preset(args.save_preset, settings)
        say(f"saved preset {args.save_preset!r} ({path})" + ("; the API key itself is not saved, use --api-key-env"
                                                             if args.api_key else ""))
    if args.plan:
        say(describe(settings))
        return 0
    current = running()
    if current:
        same = current.get("settings") == dataclasses.asdict(settings)
        if same and not args.restart:
            say(f"already serving: {current['url']}/v1 (pid {current['pid']}); inkference status for details")
            return 0
        if not args.restart:
            return fail(f"a server is already running with other choices (pid {current['pid']}, {current['url']}); "
                        f"add --restart to replace it, or stop it with: inkference stop")
        say(f"stopping the running server (pid {current['pid']}) ...")
        if not stop_server(current):
            return fail("could not stop the running server")
    problem = _model_is_free(settings)
    if problem:
        return fail(problem)
    if not _port_free(settings.host, settings.port):
        return fail(f"port {settings.port} on {settings.host} is in use (Strata uses 8080 too); choose --port N")
    log_path = log_file()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if key:
        env["INKFERENCE_API_KEY"] = key                   # not on the command line, where ps would show it
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [sys.executable, "-m", "inkference_serve.cli", "serve", *settings.to_args(), "--log-to-file"]
    with open(log_path, "a") as logf:
        logf.write(f"\n==== inkference launch {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        logf.flush()
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=env)
    say(f"starting the server (pid {proc.pid}); loading the model takes about half a minute ...")
    deadline = time.time() + args.wait
    while time.time() < deadline:
        code = proc.poll()
        if code is not None:
            say(f"the server exited during start (code {code}); the end of its log:")
            _print_tail(log_path, 25)
            return 1
        health = fetch_health(settings.url, timeout=1.0)
        if health and health.get("status") in ("ready", "unloaded"):
            say(_ready_line(settings))
            say(f"  model id {settings.model_name}; {health['memory_gb']['active']:.1f} GB in use; "
                f"log: inkference logs -f; stop: inkference stop")
            return 0
        time.sleep(0.5)
    return fail(f"the server did not become ready within {args.wait:.0f} s (it keeps starting; see inkference logs)")


def cmd_serve(args) -> int:
    settings = resolve(args)
    key = api_key(args, settings) or os.environ.get("INKFERENCE_API_KEY")
    problem = _sharing_check(args, settings, key)
    if problem:
        return fail(problem)
    if args.save_preset:
        say(f"saved preset {args.save_preset!r} ({save_preset(args.save_preset, settings)})")
    if args.plan:
        say(describe(settings))
        return 0
    current = running()
    if current:
        return fail(f"a server is already running (pid {current['pid']}, {current['url']}); stop it first: "
                    f"inkference stop")
    problem = _model_is_free(settings)
    if problem:
        return fail(problem)
    from .server import serve
    return serve(settings, key, logging_to_file=args.log_to_file)


def _ago(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 5400:
        return f"{seconds // 60} min"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min"


def cmd_status(args) -> int:
    current = running()
    if not current:
        if args.json:
            say(json.dumps({"status": "stopped"}))
        else:
            say("no inkference server is running (start one with: inkference launch)")
        return 1
    health = fetch_health(current["url"])
    if args.json:
        say(json.dumps({"pid": current["pid"], "started": current["started"], "log": current.get("log"),
                        **(health or {"status": "not answering"})}, indent=2))
        return 0
    up = _ago(time.time() - current["started"])
    if health is None:
        say(f"inkference server: not answering (pid {current['pid']}, up {up}); see inkference logs")
        return 1
    s = Settings(**{k: v for k, v in current["settings"].items() if k in Settings.__dataclass_fields__})
    status = health["status"] + (f" ({health['phase']})" if health.get("phase") else "")
    if health.get("busy"):
        status += ", answering a request"
    say(f"inkference server: {status} (pid {current['pid']}, up {up})")
    say(f"  address   {s.url}/v1   (OpenAI: /v1/chat/completions)")
    say(f"  model     {s.model_name}   context {s.context:,} tokens   drafting {'on' if s.drafting else 'off'}   "
        f"thinking {s.effort}")
    say(f"  sampling  {s.sampling_text()} (requests can set their own)")
    mem = health.get("memory_gb", {})
    say(f"  memory    {mem.get('active', 0):.1f} GB in use (peak {mem.get('peak', 0):.1f} GB)")
    say(f"  requests  {health.get('requests', 0)} answered, {health.get('queued', 0)} waiting; conversation cache "
        f"{health.get('cached_tokens', 0):,} tokens")
    last = health.get("last")
    if last:
        prompt = f"prompt {last['prompt_tokens']:,} tokens"
        if last.get("reused"):
            prompt += f" ({last['reused']:,} reused)"
        if last.get("prompt_per_second"):
            prompt += f" at {last['prompt_per_second']:.0f} tok/s"
        answer = f"{last['tokens']} tokens"
        if last.get("decode_per_second"):
            answer += f" at {last['decode_per_second']:.1f} tok/s"
        drafts = f"; drafts {last['accepted'] / last['drafted']:.0%} accepted" if last.get("drafted") else ""
        say(f"  last      {prompt}; {answer}{drafts} ({last['finish']}, {_ago(time.time() - last['at'])} ago)")
    if health.get("error"):
        say(f"  error     {health['error']}")
    if current.get("log"):
        say(f"  log       {current['log']}")
    return 0


def cmd_stop(args) -> int:
    current = running()
    if not current:
        say("no inkference server is running")
        return 0
    if stop_server(current, args.wait):
        say(f"stopped the server (pid {current['pid']})")
        return 0
    return fail(f"could not stop pid {current['pid']}")


def _print_tail(path: Path, lines: int) -> None:
    try:
        text = path.read_text(errors="replace").splitlines()
    except OSError:
        return
    for line in text[-lines:]:
        say(line)


def cmd_logs(args) -> int:
    path = log_file()
    if not path.exists():
        return fail(f"no log yet ({path}); a server started with inkference launch writes one")
    _print_tail(path, args.lines)
    if not args.follow:
        return 0
    try:
        with open(path, errors="replace") as f:
            f.seek(0, os.SEEK_END)
            while True:
                line = f.readline()
                if line:
                    print(line, end="", flush=True)
                else:
                    time.sleep(0.3)
    except KeyboardInterrupt:
        return 0


def cmd_presets(args) -> int:
    if args.action == "list":
        names = list_presets()
        if not names:
            say(f"no presets saved yet (save one with: inkference launch ... --save-preset NAME); folder "
                f"{config_dir() / 'presets'}")
            return 0
        for name in names:
            s = Settings(**load_preset(name))
            say(f"{name:20} context {s.context // 1024}k, drafting {'on' if s.drafting else 'off'}, "
                f"{s.sampling_text()}, thinking {s.effort}, port {s.port}, {s.access}")
        return 0
    if not args.name:
        return fail(f"presets {args.action} needs a preset name")
    path = preset_path(args.name)
    if not path.exists():
        return fail(f"no preset named {args.name!r}")
    if args.action == "show":
        say(describe(Settings(**load_preset(args.name))))
        return 0
    path.unlink()
    say(f"deleted preset {args.name!r}")
    return 0


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inkference", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="Serve Inkling 2 Mini with the fast engine: an OpenAI-compatible API "
                                            "(like Strata's), for apps on this computer or your network.",
                                epilog=EXAMPLES)
    p.add_argument("--version", action="version", version=f"inkference {VERSION}")
    sub = p.add_subparsers(dest="command", metavar="COMMAND")

    launch = sub.add_parser("launch", help="start the server in the background, wait until it is ready, print the "
                                           "address", formatter_class=argparse.RawDescriptionHelpFormatter,
                            description="Start the server in the background (it keeps running after this terminal "
                                        "closes) and print its address once the model is loaded.", epilog=EXAMPLES)
    add_serving_flags(launch)
    m = launch.add_argument_group("manage")
    m.add_argument("--restart", action="store_true", help="replace a server that runs with other choices")
    m.add_argument("--plan", action="store_true", help="show what would run and exit; nothing is changed")
    m.add_argument("--wait", type=float, default=600.0, metavar="S", help="seconds to wait for ready (default 600)")
    m.add_argument("--status", action="store_true", help="the same as inkference status")
    m.add_argument("--stop", action="store_true", help="the same as inkference stop")
    m.add_argument("--list-presets", action="store_true", help="list saved presets")
    m.add_argument("--delete-preset", metavar="NAME", help="delete a saved preset")
    launch.set_defaults(func=cmd_launch)

    serve = sub.add_parser("serve", help="run the server in the foreground (Ctrl+C stops it)",
                           description="Run the server in this terminal; Ctrl+C stops it.")
    add_serving_flags(serve)
    serve.add_argument("--plan", action="store_true", help="show what would run and exit")
    serve.add_argument("--log-to-file", action="store_true", help=argparse.SUPPRESS)
    serve.set_defaults(func=cmd_serve)

    status = sub.add_parser("status", help="state, address, memory and the last request's speeds")
    status.add_argument("--json", action="store_true", help="machine-readable output")
    status.set_defaults(func=cmd_status)

    stop = sub.add_parser("stop", help="stop the background server")
    stop.add_argument("--wait", type=float, default=60.0, metavar="S", help="seconds to wait before ending it at once")
    stop.set_defaults(func=cmd_stop)

    logs = sub.add_parser("logs", help="the server's log")
    logs.add_argument("-f", "--follow", action="store_true", help="keep printing new lines until Ctrl+C")
    logs.add_argument("-n", "--lines", type=int, default=40, metavar="N", help="lines to show (default 40)")
    logs.set_defaults(func=cmd_logs)

    presets = sub.add_parser("presets", help="list, show or delete saved presets")
    presets.add_argument("action", choices=("list", "show", "delete"))
    presets.add_argument("name", nargs="?")
    presets.set_defaults(func=cmd_presets)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    try:
        return args.func(args) or 0
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
