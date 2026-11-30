"""Serving settings shared by the CLI and the server: flags, presets and state paths (no MLX import here, so
`inkference status`, `stop` and `logs` start instantly)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

CONTEXT_DEFAULT = 32768
CONTEXT_MAX = 131072
CONTEXT_TESTED = 32768
EFFORT_NAMES = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass
class Settings:
    context: int = CONTEXT_DEFAULT
    drafting: bool = True
    port: int = 8080
    access: str = "local"                 # local | lan
    listen: str | None = None             # one address of this computer, overrides access
    api_key_env: str | None = None        # the key is read from this environment variable
    no_api_key: bool = False              # lan without a key, on purpose
    temperature: float = 0.0              # server defaults for requests that leave them out (0 = greedy)
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    max_tokens: int | None = None         # cap per request (None: the rest of the context)
    effort: str = "none"
    model_name: str = "inkling-2-mini"
    idle_unload: float = 0.0              # minutes; 0 = never
    engine: str = "fast"                  # fast | mock

    @property
    def host(self) -> str:
        if self.listen:
            return self.listen
        return "0.0.0.0" if self.access == "lan" else "127.0.0.1"

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::") else self.host
        return f"http://{host}:{self.port}"

    def sampling_text(self) -> str:
        if self.temperature <= 0:
            return "greedy"
        parts = [f"temperature {self.temperature:g}"]
        if self.top_p < 1:
            parts.append(f"top-p {self.top_p:g}")
        if self.top_k > 0:
            parts.append(f"top-k {self.top_k}")
        if self.min_p > 0:
            parts.append(f"min-p {self.min_p:g}")
        return ", ".join(parts)

    def to_args(self) -> list[str]:
        """The `inkference serve` flags that reproduce these settings (the API key travels in the environment)."""
        args = ["--context", str(self.context), "--drafting", "on" if self.drafting else "off",
                "--port", str(self.port), "--access", self.access, "--temperature", repr(self.temperature),
                "--top-p", repr(self.top_p), "--top-k", str(self.top_k), "--min-p", repr(self.min_p),
                "--effort", self.effort, "--model-name", self.model_name, "--idle-unload", repr(self.idle_unload),
                "--engine", self.engine]
        if self.listen:
            args += ["--listen", self.listen]
        if self.api_key_env:
            args += ["--api-key-env", self.api_key_env]
        if self.no_api_key:
            args.append("--no-api-key")
        if self.max_tokens:
            args += ["--max-tokens", str(self.max_tokens)]
        return args


FIELDS = {f.name for f in dataclasses.fields(Settings)}


def parse_context(text: str) -> int:
    match = re.fullmatch(r"\s*(\d+)\s*([kK]?)\s*", str(text))
    if not match:
        raise argparse.ArgumentTypeError(f"context must be a token count or like 32k, got {text!r}")
    value = int(match.group(1)) * (1024 if match.group(2) else 1)
    if not 2048 <= value <= CONTEXT_MAX:
        raise argparse.ArgumentTypeError(f"context must be between 2k and {CONTEXT_MAX // 1024}k tokens")
    return value


def parse_onoff(text: str) -> bool:
    value = str(text).lower()
    if value in ("on", "auto", "dspark", "true", "yes", "1"):
        return True
    if value in ("off", "false", "no", "0"):
        return False
    raise argparse.ArgumentTypeError("use on or off")


def add_serving_flags(p: argparse.ArgumentParser) -> None:
    """Strata's flag names where Strata has one. Defaults are None here so a preset can fill what is not given."""
    g = p.add_argument_group("what to run")
    g.add_argument("--context", type=parse_context, metavar="SIZE",
                   help="how much text it remembers at once: 8k, 16k, 32k (default), 64k, 128k or a number of tokens; "
                        "the memory for it is reserved at start")
    g.add_argument("--drafting", type=parse_onoff, metavar="on|off",
                   help="the built-in drafter guesses tokens ahead to make answers faster (default: on)")
    g.add_argument("--effort", choices=EFFORT_NAMES, metavar="LEVEL",
                   help="thinking effort when a request does not say: none (default, as Strata), minimal, low, "
                        "medium, high, xhigh, max; reasoning streams as reasoning_content")
    g.add_argument("--model-name", metavar="NAME", help="the model id the server reports (default inkling-2-mini); "
                                                       "requests may use any model name")
    g.add_argument("--engine", choices=("fast", "mock"), help=argparse.SUPPRESS)
    s = p.add_argument_group("sampling defaults (requests can set their own)")
    s.add_argument("--temperature", type=float, metavar="T", help="0 = greedy (default, as Strata for Inkling)")
    s.add_argument("--top-p", type=float, metavar="P", help="nucleus sampling (default 1 = off)")
    s.add_argument("--top-k", type=int, metavar="K", help="keep the K most likely tokens (default 0 = off)")
    s.add_argument("--min-p", type=float, metavar="P", help="drop tokens below P x the top probability (default 0)")
    s.add_argument("--max-tokens", type=int, metavar="N", help="cap on answer length (default: the rest of the "
                                                              "context)")
    a = p.add_argument_group("who can use it")
    a.add_argument("--access", choices=("local", "lan"), help="local: this computer only (default); lan: your network")
    a.add_argument("--listen", metavar="ADDRESS", help="serve on this one address of this computer instead")
    a.add_argument("--port", type=int, metavar="N", help="port (default 8080, as Strata)")
    a.add_argument("--api-key", metavar="KEY", help="the key clients must send (not saved in presets)")
    a.add_argument("--api-key-env", metavar="NAME", help="read the key from this environment variable")
    a.add_argument("--no-api-key", action="store_true", default=None,
                   help="share beyond this computer without an API key")
    r = p.add_argument_group("running")
    r.add_argument("--idle-unload", type=float, metavar="MIN",
                   help="free the model's memory after MIN idle minutes; it reloads on the next request (default off)")
    r.add_argument("--preset", metavar="NAME", help="start from a saved preset (other flags change it for this start)")
    r.add_argument("--save-preset", metavar="NAME", help="save these choices under this name")


FLAG_FIELDS = {"context": "context", "drafting": "drafting", "effort": "effort", "model_name": "model_name",
               "engine": "engine", "temperature": "temperature", "top_p": "top_p", "top_k": "top_k",
               "min_p": "min_p", "max_tokens": "max_tokens", "access": "access", "listen": "listen", "port": "port",
               "api_key_env": "api_key_env", "no_api_key": "no_api_key", "idle_unload": "idle_unload"}


def resolve(args: argparse.Namespace) -> Settings:
    """Defaults <- preset <- flags given on the command line."""
    values = {}
    if getattr(args, "preset", None):
        values.update(load_preset(args.preset))
    for flag, name in FLAG_FIELDS.items():
        value = getattr(args, flag, None)
        if value is not None:
            values[name] = value
    settings = Settings(**{k: v for k, v in values.items() if k in FIELDS})
    check(settings)
    return settings


def check(s: Settings) -> None:
    if not 0 < s.port < 65536:
        raise SystemExit(f"inkference: port {s.port} is not a valid port")
    if s.temperature < 0 or not 0 < s.top_p <= 1 or s.top_k < 0 or not 0 <= s.min_p <= 1:
        raise SystemExit("inkference: sampling defaults out of range (temperature >= 0, 0 < top-p <= 1, top-k >= 0, "
                         "0 <= min-p <= 1)")
    if s.max_tokens is not None and s.max_tokens <= 0:
        raise SystemExit("inkference: --max-tokens must be positive")


def api_key(args: argparse.Namespace, settings: Settings) -> str | None:
    """The key from --api-key, or from the environment variable named by --api-key-env."""
    if getattr(args, "api_key", None):
        return args.api_key
    if settings.api_key_env:
        key = os.environ.get(settings.api_key_env)
        if not key:
            raise SystemExit(f"inkference: environment variable {settings.api_key_env} is not set")
        return key
    return None


# ---------------------------------------------------------------- files
def state_dir() -> Path:
    root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    return root / "inkference"


def config_dir() -> Path:
    root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return root / "inkference"


def state_file() -> Path:
    return state_dir() / "server.json"


def log_file() -> Path:
    return state_dir() / "server.log"


def preset_path(name: str) -> Path:
    if not re.fullmatch(r"[\w .+-]{1,64}", name) or name.strip(". ") != name.strip():
        raise SystemExit(f"inkference: {name!r} is not a usable preset name (letters, digits, space, . _ + -)")
    return config_dir() / "presets" / f"{name}.json"


def load_preset(name: str) -> dict:
    path = preset_path(name)
    if not path.exists():
        names = ", ".join(list_presets()) or "none saved yet"
        raise SystemExit(f"inkference: no preset named {name!r} (presets: {names})")
    data = json.loads(path.read_text())
    return {k: v for k, v in data.get("settings", {}).items() if k in FIELDS}


def save_preset(name: str, settings: Settings) -> Path:
    path = preset_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"name": name, "settings": dataclasses.asdict(settings)}, indent=2) + "\n")
    return path


def list_presets() -> list[str]:
    folder = config_dir() / "presets"
    return sorted(p.stem for p in folder.glob("*.json")) if folder.exists() else []


def describe(s: Settings) -> str:
    """One line per choice, for --plan, presets and status."""
    sharing = f"{s.access}" + (f" on {s.listen}" if s.listen else "")
    key = f"key from ${s.api_key_env}" if s.api_key_env else ("no key" if s.access == "lan" or s.listen else "")
    lines = [f"model     {s.model_name} ({'mock engine' if s.engine == 'mock' else 'fast engine'})",
             f"context   {s.context:,} tokens" + ("  (above 32k is untested)" if s.context > CONTEXT_TESTED else ""),
             f"drafting  {'on' if s.drafting else 'off'}",
             f"thinking  {s.effort}",
             f"sampling  {s.sampling_text()}" + (f", at most {s.max_tokens} tokens" if s.max_tokens else ""),
             f"address   {s.url}/v1  ({sharing}{', ' + key if key else ''})"]
    if s.idle_unload:
        lines.append(f"idle      unload after {s.idle_unload:g} min")
    return "\n".join(lines)
