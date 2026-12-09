"""Live runs: watch a reasoner's progress and steer it while it works.

When a run has an owner, the control plane marks each execution delivery with
``X-AgentField-Run-Watched: 1`` (``docs/app-link-contract.md``, "Watch an
execution"). A watched reasoner relays its progress through ``app.live_run()``
and, if it takes notes, opens a mailbox a person's steer notes arrive in.
This is the Python side of ``sdk/go/agent/harness_live.go``.

Notes arrive at ``POST /_internal/executions/{execution_id}/steer``
``{"message": "..."}``. The node answers 200 when the execution took the note
and 409 with the reason when it did not: no open mailbox, or a full one.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Dict, List, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from ._relay import (
    RELAY_ENDED,
    RELAY_FLUSH_TIMEOUT,
    RELAY_LINE,
    RELAY_PERSON,
    RELAY_STARTED,
    ExecutionRelay,
)
from .exceptions import AgentFieldError

if TYPE_CHECKING:
    from .agent import Agent

# Unread notes a mailbox holds before a new one is refused as busy (Go: 16).
STEER_MAILBOX_SIZE = 16
# The most body a steer request may carry (Go: 64 KiB).
STEER_MAX_BODY = 64 << 10


class NotSteerableError(AgentFieldError):
    """The execution has no open mailbox for notes right now."""

    def __init__(self, message: Optional[str] = None) -> None:
        super().__init__(
            message
            or "this execution is not running anything that takes notes right now, "
            "so it cannot be steered"
        )


class SteerBusyError(AgentFieldError):
    """The execution has unread notes filling its mailbox."""

    def __init__(self) -> None:
        super().__init__(
            "the run has notes it has not read yet; send this again in a moment"
        )


class SteerBoxes:
    """The agent's open mailboxes, one per steerable execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._boxes: Dict[str, "asyncio.Queue[str]"] = {}

    def open(self, execution_id: str, box: "asyncio.Queue[str]") -> None:
        with self._lock:
            self._boxes[execution_id] = box

    def close(
        self, execution_id: str, box: "Optional[asyncio.Queue[str]]" = None
    ) -> None:
        """Close the mailbox; with ``box``, only if it is still that one."""
        with self._lock:
            if box is None or self._boxes.get(execution_id) is box:
                self._boxes.pop(execution_id, None)

    def get(self, execution_id: str) -> "Optional[asyncio.Queue[str]]":
        with self._lock:
            return self._boxes.get(execution_id)

    def queue(
        self,
        execution_id: str,
        text: str,
        receipt: Optional[Callable[[str], ExecutionRelay]],
    ) -> None:
        """Hand a note to an open mailbox without ever waiting for room.

        With ``receipt`` (execution id → its relay), the ``person`` entry is
        relayed while the mailbox is still held open, so it lands in the
        transcript before ``ended``. A refused note touches no relay.
        """
        execution_id, text = execution_id.strip(), text.strip()
        if not text:
            raise ValueError("a steer note has words")
        with self._lock:
            box = self._boxes.get(execution_id)
            if box is None:
                raise NotSteerableError()
            try:
                box.put_nowait(text)
            except asyncio.QueueFull:
                raise SteerBusyError() from None
            if receipt is not None:
                receipt(execution_id).send(RELAY_PERSON, {"text": text})


class LiveRun:
    """The live watch and steer channel of a watched execution.

    Get one from ``app.live_run()`` inside a reasoner. ``begin()`` announces
    the run, ``emit()`` relays one JSON line, ``notes`` receives steer notes
    while a steerable run is active, and ``end()`` closes the mailbox, relays
    the end of the run and flushes. ``open_steer()`` does begin and end
    around a block.
    """

    def __init__(
        self, agent: "Agent", execution_id: str, relay: ExecutionRelay
    ) -> None:
        self._agent = agent
        self.execution_id = execution_id
        self._relay = relay
        self.notes: "asyncio.Queue[str]" = asyncio.Queue(maxsize=STEER_MAILBOX_SIZE)

    def begin(self, harness: str = "custom", steerable: bool = False) -> None:
        """Announce the run (``started``) and open its mailbox if it takes notes."""
        if steerable:
            self._agent._steer.open(self.execution_id, self.notes)
        self._relay.send(RELAY_STARTED, {"harness": harness, "steerable": steerable})

    def emit(self, line: Any) -> int:
        """Relay one transcript line: JSON text as is, or a JSON-serialisable value."""
        return self._relay.send(RELAY_LINE, line)

    def take_notes(self) -> List[str]:
        """Every note received so far that has not been read, without waiting."""
        out: List[str] = []
        while True:
            try:
                out.append(self.notes.get_nowait())
            except asyncio.QueueEmpty:
                return out

    async def end(self, flush: bool = True) -> None:
        """Stop taking notes, relay ``ended`` and wait (up to 30s) for the relay."""
        self._agent._steer.close(self.execution_id, self.notes)
        self._relay.send(RELAY_ENDED, {})
        if flush:
            await self._relay.flush(RELAY_FLUSH_TIMEOUT)

    async def flush(self, timeout: float = RELAY_FLUSH_TIMEOUT) -> bool:
        """Wait (bounded) until everything relayed so far is delivered."""
        return await self._relay.flush(timeout)

    @asynccontextmanager
    async def open_steer(self, harness: str = "custom") -> AsyncIterator["LiveRun"]:
        """Run a block as a steerable live run: ``begin`` on entry, ``end`` on exit."""
        self.begin(harness=harness, steerable=True)
        try:
            yield self
        finally:
            await self.end()


def install_steer_route(agent: "Agent") -> None:
    """Register ``POST /_internal/executions/{execution_id}/steer`` on the agent.

    Like the cancel route, a control plane → worker notification under the
    ``/_internal`` prefix.
    """

    @agent.post("/_internal/executions/{execution_id}/steer")
    async def _steer_execution(execution_id: str, request: Request):
        execution_id = execution_id.strip()
        if not execution_id or "/" in execution_id:
            raise HTTPException(status_code=404, detail="invalid execution_id")
        raw = await request.body()
        message = ""
        if len(raw) <= STEER_MAX_BODY:
            try:
                body = json.loads(raw or b"{}")
                if isinstance(body, dict) and isinstance(body.get("message"), str):
                    message = body["message"]
            except ValueError:
                pass
        try:
            agent._steer_from_control_plane(execution_id, message)
        except (AgentFieldError, ValueError) as err:
            return JSONResponse(
                status_code=409,
                content={"error": str(err), "execution_id": execution_id},
            )
        return JSONResponse(
            status_code=200, content={"ok": True, "execution_id": execution_id}
        )
