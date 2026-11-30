"""The `inkference` CLI (inkference_serve/cli.py, settings.py): flags, presets, --plan, guards, and a real background
launch / status / logs / stop cycle on the mock engine (no model is loaded)."""
import argparse
import json
import socket
import time

import pytest

from inkference_serve import cli
from inkference_serve.settings import Settings, parse_context, state_file


@pytest.fixture(autouse=True)
def private_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("INKFERENCE_API_KEY", raising=False)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_parse_context():
    assert parse_context("32k") == 32768 and parse_context("8000") == 8000 and parse_context("128K") == 131072
    for bad in ("1k", "200k", "lots"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_context(bad)


def test_plan_and_preset_precedence(capsys):
    assert cli.main(["launch", "--context", "64k", "--temperature", "0.7", "--top-p", "0.9", "--save-preset", "work",
                     "--plan"]) == 0
    out = capsys.readouterr().out
    assert "saved preset 'work'" in out and "65,536 tokens" in out and "temperature 0.7, top-p 0.9" in out
    assert cli.main(["launch", "--preset", "work", "--drafting", "off", "--plan"]) == 0
    out = capsys.readouterr().out
    assert "65,536 tokens" in out and "drafting  off" in out and "temperature 0.7" in out
    assert cli.main(["presets", "list"]) == 0
    assert "work" in capsys.readouterr().out
    assert cli.main(["launch", "--delete-preset", "work"]) == 0
    assert cli.main(["presets", "list"]) == 0
    assert "no presets saved yet" in capsys.readouterr().out


def test_sharing_needs_a_key(capsys):
    assert cli.main(["launch", "--access", "lan", "--plan"]) == 1
    assert "API key" in capsys.readouterr().err
    assert cli.main(["launch", "--access", "lan", "--no-api-key", "--plan"]) == 0
    assert cli.main(["launch", "--access", "lan", "--api-key", "k", "--plan"]) == 0


def test_status_and_stop_without_a_server(capsys):
    assert cli.main(["status"]) == 1
    assert "no inkference server is running" in capsys.readouterr().out
    assert cli.main(["stop"]) == 0
    assert cli.main(["status", "--json"]) == 1
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == {"status": "stopped"}


def test_settings_round_trip_through_serve_flags():
    s = Settings(context=65536, drafting=False, port=9000, access="lan", api_key_env="K", temperature=0.6, top_p=0.9,
                 top_k=40, min_p=0.05, max_tokens=500, effort="high", model_name="ink", idle_unload=15.0)
    parser = cli.build_parser()
    args = parser.parse_args(["serve", *s.to_args()])
    from inkference_serve.settings import resolve
    assert resolve(args) == s


def test_launch_status_logs_stop_cycle(capsys):
    port = str(free_port())
    assert cli.main(["launch", "--engine", "mock", "--port", port, "--wait", "120"]) == 0, capsys.readouterr()
    out = capsys.readouterr().out
    assert f"ready: http://127.0.0.1:{port}/v1" in out
    data = json.loads(state_file().read_text())
    assert cli.main(["status"]) == 0
    assert "inkference server: ready" in capsys.readouterr().out
    assert cli.main(["logs", "-n", "5"]) == 0
    assert "ready:" in capsys.readouterr().out
    assert cli.main(["launch", "--engine", "mock", "--port", port]) == 0          # same choices: just the address
    assert "already serving" in capsys.readouterr().out
    assert cli.main(["launch", "--engine", "mock", "--port", port, "--context", "8k"]) == 1
    assert "--restart" in capsys.readouterr().err
    assert cli.main(["launch", "--engine", "mock", "--port", port, "--context", "8k", "--restart"]) == 0
    assert json.loads(state_file().read_text())["pid"] != data["pid"]
    assert cli.main(["stop"]) == 0
    assert "stopped the server" in capsys.readouterr().out
    deadline = time.time() + 5
    while state_file().exists() and time.time() < deadline:
        time.sleep(0.1)
    assert not state_file().exists()
    assert cli.main(["status"]) == 1
