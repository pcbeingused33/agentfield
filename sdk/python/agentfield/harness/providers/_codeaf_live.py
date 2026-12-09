"""Watched CodeAF runs: stream a session live and steer it mid-run.

A watched run uses ``codeaf chat --once``, a full session whose record codeaf
appends line by line to ``--events`` and which reads notes appended to
``--steer``. The node tails the events file into the execution's relay and
writes a person's steer notes to the steer file. Ported from
``sdk/go/harness/codeaf_live.go`` and ``codeaf_probe.go``.

A codeaf too old for those flags runs the old way, unwatched: watching a run
is a convenience and must never cost the run itself. The binary is asked first
(``chat --help``); the check after a run is the net for a build that lists the
flags and still refuses them.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import time
from typing import Any, Dict, List, Optional, Protocol, Tuple

from agentfield.harness._cli import run_cli

logger = logging.getLogger("agentfield.harness.codeaf")

# How often the events file is read: visibly live without spinning.
LIVE_POLL_SECONDS = 0.25
# `chat --help` only prints its flag list; a binary that cannot do that
# quickly is not worth waiting for.
PROBE_TIMEOUT_SECONDS = 10.0
# The flags a watched run passes. A build that does not list every one of
# them refuses the command line at once (v0.8.3: "codeaf chat has no --json
# flag").
LIVE_FLAGS = ("json", "events", "steer", "session")

# The stderr of a build that refused the command line before any work started.
_LIVE_FLAG_REJECTION = re.compile(
    r"has no --(json|events|steer|session) flag"
    r"|flag provided but not defined: -{1,2}(json|events|steer|session|once)\b"
)


class LiveChannel(Protocol):
    """What a watched run needs from the agent (``agentfield.live.LiveRun``)."""

    notes: "asyncio.Queue[str]"

    def begin(self, harness: str = ..., steerable: bool = ...) -> None: ...

    def emit(self, line: Any) -> int: ...

    async def end(self, flush: bool = ...) -> None: ...


def live_flag_listed(help_text: str, name: str) -> bool:
    """Whether ``chat --help`` lists the flag on a line of its own.

    A usage line such as ``[--session path]`` mentions a flag without listing
    it and does not count.
    """
    return (
        re.search(rf"(?m)^[ \t]+--?{re.escape(name)}([ \t]|$)", help_text) is not None
    )


def missing_live_flags(help_text: str) -> List[str]:
    return [f"--{name}" for name in LIVE_FLAGS if not live_flag_listed(help_text, name)]


def rejected_live_flags(stdout: str, stderr: str, returncode: int) -> bool:
    """Whether a watched run died up front on a flag this codeaf does not know.

    It exited non-zero and printed no envelope. The older spelling,
    ``-events ... not defined``, still counts.
    """
    from agentfield.harness.providers.codeaf import _parse_envelope

    if returncode == 0 or _parse_envelope(stdout) is not None:
        return False
    return _LIVE_FLAG_REJECTION.search(stderr) is not None or (
        "-events" in stderr and "not defined" in stderr
    )


# What each binary answered, for the life of the process. A binary replaced
# in place (an upgrade) changes its size or mtime and is probed again.
_probe_cache: Dict[Tuple[str, int, int], bool] = {}
_probe_lock: Optional[asyncio.Lock] = None


def reset_live_probes() -> None:
    global _probe_lock
    _probe_cache.clear()
    _probe_lock = None


def _probe_key(binary: str) -> Optional[Tuple[str, int, int]]:
    try:
        st = os.stat(binary)
    except OSError:
        return None
    return (binary, st.st_mtime_ns, st.st_size)


async def supports_live_chat(binary: str, env: Dict[str, str]) -> bool:
    """Ask the binary once whether ``chat`` takes every live flag."""
    global _probe_lock
    if _probe_lock is None:
        _probe_lock = asyncio.Lock()
    key = _probe_key(binary)
    # Held across the probe on purpose: runs that start together share one
    # `chat --help`.
    async with _probe_lock:
        if key is not None and key in _probe_cache:
            return _probe_cache[key]
        try:
            stdout, stderr, returncode = await run_cli(
                [binary, "chat", "--help"],
                env=env,
                timeout=PROBE_TIMEOUT_SECONDS,
                idle_seconds=0,
            )
        except Exception as exc:  # timeout, missing binary, anything
            logger.warning(
                "CodeAF at %s could not be probed for watched-run support "
                "(`chat --help` %s); running unwatched with `exec`",
                binary,
                exc,
            )
            return False
        # Both streams: this build prints the flag list on stdout, a stock
        # flag package on stderr.
        help_text = f"{stdout}\n{stderr}"
        if returncode < 0 or (returncode != 0 and not help_text.strip()):
            logger.warning(
                "CodeAF at %s could not be probed for watched-run support "
                "(`chat --help` did not finish); running unwatched with `exec`",
                binary,
            )
            return False
        missing = missing_live_flags(help_text)
        supported = not missing
        if key is not None:
            _probe_cache[key] = supported
        if not supported:
            logger.warning(
                "CodeAF at %s is older than this SDK expects: `chat --help` does not "
                "list %s, so a watched run would be refused at once. Running "
                "unwatched with `exec`; upgrade CodeAF to watch runs live",
                binary,
                ", ".join(missing),
            )
        return supported


def chat_command(
    binary: str,
    model: str,
    prompt: str,
    system_prompt: Any,
    deadline: float,
    live_flags: List[str],
) -> List[str]:
    """The watched run's command line: one headless session turn with nobody
    to ask (``--yolo``), on this process's own engine (``--no-host``),
    printing the machine envelope (``--json``)."""
    text = prompt
    if isinstance(system_prompt, str) and system_prompt.strip():
        text = f"{system_prompt.strip()}\n\n{prompt}"
    hours = max(0.02, (deadline - time.monotonic()) / 3600)
    return [
        binary,
        "chat",
        "--once",
        text,
        "--json",
        "--yolo",
        "--no-host",
        "--model",
        model,
        "--max-hours",
        f"{hours:.3f}",
        *live_flags,
    ]


class CodeafLiveRun:
    """One armed run: its files and the tasks that serve them."""

    def __init__(self, live: LiveChannel) -> None:
        self._live = live
        self.dir = tempfile.mkdtemp(prefix="codeaf-live-")
        self.events_path = os.path.join(self.dir, "events.ndjson")
        self.steer_path = os.path.join(self.dir, "steer.ndjson")
        # The run's own conversation, never created beforehand so codeaf
        # starts it fresh.
        self.session_path = os.path.join(self.dir, "transcript.jsonl")
        self._offset = 0
        self._partial = b""
        self._stop = asyncio.Event()
        self._tasks: List["asyncio.Task[None]"] = []

    @classmethod
    def start(cls, live: LiveChannel) -> Tuple["CodeafLiveRun", List[str]]:
        """Make the run's files, begin the live run and start tailing and
        steering. Returns the flags to pass to codeaf."""
        run = cls(live)
        try:
            # Both files exist before codeaf starts, so neither side races a
            # create.
            for path in (run.events_path, run.steer_path):
                os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
        except OSError:
            shutil.rmtree(run.dir, ignore_errors=True)
            raise
        live.begin(harness="codeaf", steerable=True)
        run._tasks = [
            asyncio.create_task(run._tail()),
            asyncio.create_task(run._steer()),
        ]
        # EVERY WATCHED RUN IS ITS OWN CONVERSATION. A `chat --once` that
        # names no session resumes the newest one in its directory, and a
        # node reuses its clone of a repository from run to run.
        return run, [
            "--events",
            run.events_path,
            "--steer",
            run.steer_path,
            "--session",
            run.session_path,
        ]

    async def _tail(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), LIVE_POLL_SECONDS)
            except asyncio.TimeoutError:
                pass
            self._drain(final=self._stop.is_set())

    def _drain(self, final: bool) -> None:
        """Hand over every complete line appended since the last read; at the
        end also a last line codeaf wrote without its newline."""
        try:
            with open(self.events_path, "rb") as f:
                f.seek(self._offset)
                raw = f.read()
        except OSError:
            return
        self._offset += len(raw)
        buf = self._partial + raw
        *lines, self._partial = buf.split(b"\n")
        for line in lines:
            self._emit(line)
        if final and self._partial.strip():
            self._emit(self._partial)
            self._partial = b""

    def _emit(self, line: bytes) -> None:
        text = line.strip()
        if not text:
            return
        try:
            json.loads(text)
            self._live.emit(text)
        except ValueError:  # not JSON, or not UTF-8: not a transcript line
            return

    async def _steer(self) -> None:
        while True:
            note = (await self._live.notes.get()).strip()
            if not note:
                continue
            self._append_note(note)

    def _append_note(self, note: str) -> None:
        # One short local append: codeaf reads each line as a note.
        try:
            with open(self.steer_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"text": note}) + "\n")
        except OSError:
            pass

    async def finish(self) -> None:
        """Stop tailing after one last read, end the live run and remove the
        files. The relay is flushed once, when the whole harness call returns."""
        self._stop.set()
        tail, steer = self._tasks
        steer.cancel()
        await asyncio.gather(tail, steer, return_exceptions=True)
        await self._live.end(flush=False)
        shutil.rmtree(self.dir, ignore_errors=True)
