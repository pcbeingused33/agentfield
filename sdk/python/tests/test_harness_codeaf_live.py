"""Watched CodeAF runs (harness/providers/_codeaf_live.py), using fake CLIs.

Mirrors sdk/go/harness/codeaf_live_test.go and codeaf_probe_test.go: a
watched run is a `chat --once` session tailed from --events and steered
through --steer; an older codeaf runs unwatched with `exec`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import AsyncMock

import pytest

from agentfield.agent import Agent
from agentfield.execution_context import (
    ExecutionContext,
    reset_execution_context,
    set_execution_context,
)
from agentfield.harness.providers import _codeaf_live as live_mod
from agentfield.harness.providers import codeaf
from agentfield.harness.providers.codeaf import CodeafProvider

LIVE_HELP = """Usage: codeaf chat [--session path] [flags]
  --once string
  --json
  --events string
  --steer string
  --session string
"""
OLD_HELP = """Usage: codeaf chat [--session path] [flags]
  --once string
  --json
"""
ENVELOPE = {"ok": True, "stop": "done", "answer": "done"}


@pytest.fixture(autouse=True)
def isolated_codeaf(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(codeaf.logger, "handlers", [caplog.handler])
    monkeypatch.setattr(codeaf.logger, "propagate", False)
    caplog.set_level(logging.INFO, logger="agentfield.harness.codeaf")
    for key in (
        "CODEAF_BIN",
        "AFORGE_BIN",
        "AGENTFIELD_CODEAF_COMMAND",
        "AGENTFIELD_HARNESS_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AGENTFIELD_HOME", str(tmp_path / "af-home"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-codeaf-key")
    monkeypatch.setenv("AGENTFIELD_SKIP_CODEAF", "1")
    monkeypatch.setattr(CodeafProvider, "_concurrency_sem", None)
    live_mod.reset_live_probes()
    yield
    live_mod.reset_live_probes()


class FakeLive:
    """The agent's LiveRun, as the provider sees it."""

    def __init__(self) -> None:
        self.notes: asyncio.Queue = asyncio.Queue()
        self.calls: List[Any] = []
        self.lines: List[Any] = []
        self.begun = asyncio.Event()

    def begin(self, harness: str = "custom", steerable: bool = False) -> None:
        self.calls.append(("begin", harness, steerable))
        self.begun.set()

    def emit(self, line: Any) -> int:
        self.lines.append(json.loads(line))
        return len(self.lines)

    async def end(self, flush: bool = True) -> None:
        self.calls.append(("end", flush))


def fake_codeaf(tmp_path: Path, *, help_text: str = LIVE_HELP, chat: str = "") -> str:
    """A codeaf whose `chat --help` prints ``help_text`` and whose watched run
    executes ``chat`` (Python, with ``args`` parsed); `exec` prints an envelope."""
    script = tmp_path / "fake-codeaf"
    record = tmp_path / "argv.jsonl"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys, time\n"
        f"open({str(record)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "argv = sys.argv[1:]\n"
        "if argv[:2] == ['chat', '--help']:\n"
        f"    sys.stdout.write({help_text!r}); sys.exit(0)\n"
        "if argv[0] == 'chat':\n"
        "    args = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith('--')}\n"
        + "".join(f"    {line}\n" for line in (chat or "pass").splitlines())
        + f"    print(json.dumps({ENVELOPE!r})); sys.exit(0)\n"
        "sys.stdin.read()\n"
        f"print(json.dumps({ENVELOPE!r}))\n"
    )
    script.chmod(0o755)
    return str(script)


def argv_log(tmp_path: Path) -> List[List[str]]:
    path = tmp_path / "argv.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


async def test_a_watched_run_streams_events_and_takes_notes(tmp_path):
    chat = """
assert not os.path.exists(args['--session']), 'the session starts fresh'
assert os.stat(args['--events']).st_mode & 0o777 == 0o600
ev = open(args['--events'], 'a')
ev.write(json.dumps({'type': 'text', 'text': 'planning'}) + '\\n'); ev.flush()
ev.write('not json\\n'); ev.flush()
deadline = time.time() + 5
note = None
while time.time() < deadline and not note:
    lines = open(args['--steer']).read().splitlines()
    note = json.loads(lines[0])['text'] if lines else None
    time.sleep(0.02)
ev.write(json.dumps({'type': 'steer', 'text': note})); ev.flush()
"""
    binary = fake_codeaf(tmp_path, chat=chat)
    live = FakeLive()

    async def steer_when_started() -> None:
        await live.begun.wait()
        await live.notes.put("  also add a doc comment ")

    steering = asyncio.create_task(steer_when_started())
    raw = await CodeafProvider(binary).execute(
        "write it",
        {"live": live, "project_dir": str(tmp_path), "system_prompt": "be brief"},
    )
    await steering

    assert raw.is_error is False and raw.result == "done"
    assert live.calls == [("begin", "codeaf", True), ("end", False)]
    # The last line, written without its newline, is read at the end too.
    assert live.lines == [
        {"type": "text", "text": "planning"},
        {"type": "steer", "text": "also add a doc comment"},
    ]
    probe, run = argv_log(tmp_path)
    assert probe == ["chat", "--help"]
    assert run[:4] == ["chat", "--once", "be brief\n\nwrite it", "--json"]
    assert run[4:7] == ["--yolo", "--no-host", "--model"]
    flags = run[run.index("--events") :]
    assert [flags[0], flags[2], flags[4]] == ["--events", "--steer", "--session"]
    assert Path(flags[1]).name == "events.ndjson"
    assert not Path(flags[1]).parent.exists(), "the run's files go with it"


async def test_an_older_codeaf_runs_unwatched_with_exec(tmp_path, caplog):
    binary = fake_codeaf(tmp_path, help_text=OLD_HELP)
    live = FakeLive()
    provider = CodeafProvider(binary)
    for _ in range(2):
        raw = await provider.execute("write it", {"live": live})
        assert raw.is_error is False
    assert live.calls == [], "nothing is relayed for an unwatched run"
    runs = argv_log(tmp_path)
    assert [r[:2] for r in runs] == [
        ["chat", "--help"],
        ["exec", "--json"],
        ["exec", "--json"],
    ]
    assert "does not list --events, --steer, --session" in caplog.text
    assert caplog.text.count("older than this SDK expects") == 1, (
        "probed once per binary"
    )


async def test_a_codeaf_that_refuses_the_flags_is_run_again_unwatched(tmp_path, caplog):
    chat = "sys.stderr.write('flag provided but not defined: -events\\n'); sys.exit(2)"
    binary = fake_codeaf(tmp_path, chat=chat)
    live = FakeLive()
    raw = await CodeafProvider(binary).execute("write it", {"live": live})
    assert raw.is_error is False and raw.result == "done"
    assert [r[0] for r in argv_log(tmp_path)] == ["chat", "chat", "exec"]
    assert live.calls == [("begin", "codeaf", True), ("end", False)]
    assert "refused the watched-run flags" in caplog.text


async def test_do_runs_and_unwatched_runs_are_never_live(tmp_path, monkeypatch):
    binary = fake_codeaf(tmp_path)
    await CodeafProvider(binary).execute("write it", {})
    monkeypatch.setenv("AGENTFIELD_CODEAF_COMMAND", "do")
    live = FakeLive()
    await CodeafProvider(binary).execute("write it", {"live": live})
    assert [r[0] for r in argv_log(tmp_path)] == ["exec", "do"]
    assert live.calls == []


@pytest.mark.parametrize(
    "help_text,listed",
    [
        (LIVE_HELP, True),
        (OLD_HELP, False),
        ("  -json\n  -events string\n  -steer string\n  -session string\n", True),
        ("Usage: chat [--json] [--events f] [--steer f] [--session f]\n", False),
    ],
)
def test_flags_count_only_on_a_line_of_their_own(help_text, listed):
    assert (live_mod.missing_live_flags(help_text) == []) is listed


@pytest.mark.parametrize(
    "stdout,stderr,code,rejected",
    [
        ("", "codeaf chat has no --json flag", 2, True),
        ("", "flag provided but not defined: -steer", 2, True),
        ("", "flag provided but not defined: --once", 2, True),
        ("", "-events: not defined", 2, True),
        ("", "some other failure", 1, False),
        (json.dumps({"ok": False, "stop": "error"}), "has no --json flag", 1, False),
        ("", "has no --json flag", 0, False),
    ],
)
def test_what_counts_as_refusing_the_flags(stdout, stderr, code, rejected):
    assert live_mod.rejected_live_flags(stdout, stderr, code) is rejected


async def test_a_probe_that_fails_runs_unwatched(monkeypatch, caplog):
    monkeypatch.setattr(
        live_mod, "run_cli", AsyncMock(side_effect=TimeoutError("timed out"))
    )
    assert await live_mod.supports_live_chat("/nonexistent/codeaf", {}) is False
    assert "could not be probed" in caplog.text


def test_chat_command_budget_and_prompt():
    cmd = live_mod.chat_command(
        "codeaf", "m", "task", "  ", time.monotonic() + 1800, ["--events", "e"]
    )
    assert cmd[:4] == ["codeaf", "chat", "--once", "task"]
    assert cmd[cmd.index("--max-hours") + 1] == "0.500"
    assert cmd[-2:] == ["--events", "e"]
    short = live_mod.chat_command("codeaf", "m", "t", None, time.monotonic(), [])
    assert short[short.index("--max-hours") + 1] == "0.020"


async def test_harness_passes_the_live_channel_only_when_watched():
    agent = Agent(
        node_id="live-node",
        agentfield_server="http://control",
        auto_register=False,
        enable_did=False,
    )
    seen: List[Optional[Any]] = []

    async def run(prompt: str, **kwargs: Any) -> SimpleNamespace:
        seen.append(kwargs.get("live"))
        return SimpleNamespace(provider="codeaf")

    agent.harness_runner.run = run  # type: ignore[method-assign]
    await agent.harness("x")
    ctx = ExecutionContext(
        run_id="r",
        execution_id="exec-1",
        agent_instance=agent,
        reasoner_name="r",
        run_watched=True,
    )
    token = set_execution_context(ctx)
    try:
        await agent.harness("x")
    finally:
        reset_execution_context(token)
    assert seen[0] is None
    assert seen[1] is not None and seen[1].execution_id == "exec-1"
