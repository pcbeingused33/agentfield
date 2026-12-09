"""Live runs and the steer mailbox (agentfield/live.py).

Mirrors sdk/go/agent/harness_live_test.go: a watched reasoner relays its
run and takes notes; a note without an open mailbox is refused with 409; a
full mailbox is busy; the ``person`` receipt lands before ``ended``.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import List, Optional

import httpx
import pytest

from agentfield.agent import Agent
from agentfield.client import AgentFieldClient
from agentfield.execution_context import ExecutionContext
from agentfield.live import (
    STEER_MAILBOX_SIZE,
    NotSteerableError,
    SteerBoxes,
    SteerBusyError,
)
from agentfield._relay import RelayEntry


class Recorder:
    def __init__(self) -> None:
        self.entries: List[RelayEntry] = []

    async def deliver(self, execution_id: str, entries: List[RelayEntry]) -> int:
        self.entries.extend(entries)
        return entries[-1].seq

    def kinds(self) -> List[str]:
        return [e.kind for e in self.entries]


@pytest.fixture
def live_agent(monkeypatch):
    agent = Agent(
        node_id="live-node",
        agentfield_server="http://control",
        auto_register=False,
        enable_did=False,
    )
    recorder = Recorder()
    monkeypatch.setattr(agent.client, "post_execution_relay", recorder.deliver)

    async def record_request(self, method, url, **kwargs):
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(AgentFieldClient, "_async_request", record_request)
    return agent, recorder


def asgi(agent: Agent) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent), base_url="http://agent"
    )


async def start(
    client: httpx.AsyncClient, reasoner: str, execution_id: str, watched: bool = True
):
    headers = {"X-Execution-ID": execution_id, "X-Run-ID": "run-1"}
    if watched:
        headers["X-AgentField-Run-Watched"] = "1"
    response = await client.post(f"/reasoners/{reasoner}", json={}, headers=headers)
    assert response.status_code == 202


async def wait_for_mailbox(agent: Agent, execution_id: str) -> None:
    for _ in range(200):
        if agent._steer.get(execution_id) is not None:
            return
        await asyncio.sleep(0.005)
    raise AssertionError("the mailbox never opened")


async def finish(agent: Agent) -> None:
    await asyncio.gather(*list(agent._background_tasks), return_exceptions=True)


def test_run_watched_comes_from_the_header():
    def request(headers):
        return SimpleNamespace(headers=headers)

    assert ExecutionContext.from_request(
        request({"X-AgentField-Run-Watched": "1"}), "n"
    ).run_watched
    assert not ExecutionContext.from_request(request({}), "n").run_watched
    assert not ExecutionContext.from_request(
        request({"X-AgentField-Run-Watched": "0"}), "n"
    ).run_watched


async def test_a_steer_reaches_a_watched_loop_and_its_receipt_is_relayed(live_agent):
    agent, recorder = live_agent
    received: List[str] = []

    @agent.reasoner()
    async def loop() -> dict:
        live = agent.live_run()
        assert live is not None
        async with live.open_steer(harness="my-loop"):
            live.emit({"type": "text", "text": "planning"})
            received.append(await asyncio.wait_for(live.notes.get(), 2))
            live.emit({"type": "text", "text": "done"})
        return {"ok": True}

    async with asgi(agent) as client:
        await start(client, "loop", "exec-1")
        await wait_for_mailbox(agent, "exec-1")
        response = await client.post(
            "/_internal/executions/exec-1/steer",
            json={"message": "  also add a doc comment  "},
        )
    assert response.status_code == 200
    assert response.json() == {"ok": True, "execution_id": "exec-1"}
    await finish(agent)

    assert received == ["also add a doc comment"]
    assert recorder.kinds() == ["started", "line", "person", "line", "ended"]
    assert [e.seq for e in recorder.entries] == [1, 2, 3, 4, 5]
    assert json.loads(recorder.entries[0].data) == {
        "harness": "my-loop",
        "steerable": True,
    }
    assert json.loads(recorder.entries[2].data) == {"text": "also add a doc comment"}
    assert agent._steer.get("exec-1") is None


async def test_live_run_is_none_outside_a_watched_execution(live_agent):
    agent, recorder = live_agent
    seen: List[Optional[object]] = []

    @agent.reasoner()
    async def plain() -> dict:
        seen.append(agent.live_run())
        return {}

    async with asgi(agent) as client:
        await start(client, "plain", "exec-plain", watched=False)
    await finish(agent)
    assert seen == [None]
    assert agent.live_run() is None, "no execution at all"
    assert recorder.entries == []


async def test_a_steer_without_a_mailbox_is_refused_and_touches_no_relay(live_agent):
    agent, recorder = live_agent
    async with asgi(agent) as client:
        response = await client.post(
            "/_internal/executions/exec-x/steer", json={"message": "hi"}
        )
    assert response.status_code == 409
    assert "not running anything that takes notes right now" in response.json()["error"]
    assert response.json()["execution_id"] == "exec-x"
    assert agent._relays.get("exec-x") is None


@pytest.mark.parametrize(
    "body",
    [b'{"message": "   "}', b"{}", b"not json", b'{"message": 3}'],
)
async def test_a_steer_without_words_is_refused(live_agent, body):
    agent, _ = live_agent
    box: asyncio.Queue = asyncio.Queue()
    agent._steer.open("exec-1", box)
    async with asgi(agent) as client:
        response = await client.post(
            "/_internal/executions/exec-1/steer",
            content=body,
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 409
    assert box.empty()


async def test_an_oversized_steer_is_refused(live_agent):
    agent, _ = live_agent
    box: asyncio.Queue = asyncio.Queue()
    agent._steer.open("exec-1", box)
    async with asgi(agent) as client:
        response = await client.post(
            "/_internal/executions/exec-1/steer",
            json={"message": "x" * (70 << 10)},
        )
    assert response.status_code == 409
    assert box.empty()


def test_a_full_mailbox_is_busy_and_never_waits():
    boxes = SteerBoxes()
    box: asyncio.Queue = asyncio.Queue(maxsize=STEER_MAILBOX_SIZE)
    boxes.open("exec-1", box)
    for i in range(STEER_MAILBOX_SIZE):
        boxes.queue("exec-1", f"note {i}", receipt=None)
    with pytest.raises(SteerBusyError):
        boxes.queue("exec-1", "one more", receipt=None)
    assert box.qsize() == STEER_MAILBOX_SIZE


def test_closing_another_runs_mailbox_leaves_the_current_one():
    boxes = SteerBoxes()
    old: asyncio.Queue = asyncio.Queue()
    new: asyncio.Queue = asyncio.Queue()
    boxes.open("exec-1", old)
    boxes.open("exec-1", new)
    boxes.close("exec-1", old)
    assert boxes.get("exec-1") is new
    boxes.close("exec-1")
    assert boxes.get("exec-1") is None
    with pytest.raises(NotSteerableError):
        boxes.queue("exec-1", "hi", receipt=None)


async def test_the_person_receipt_lands_before_ended(live_agent):
    agent, recorder = live_agent
    ctx = ExecutionContext(
        run_id="run-1",
        execution_id="exec-1",
        agent_instance=agent,
        reasoner_name="r",
        run_watched=True,
    )
    from agentfield.execution_context import (
        reset_execution_context,
        set_execution_context,
    )

    token = set_execution_context(ctx)
    try:
        live = agent.live_run()
    finally:
        reset_execution_context(token)
    assert live is not None
    live.begin(harness="codeaf", steerable=True)
    agent._steer_from_control_plane("exec-1", "wrap it up")
    await live.end()
    assert recorder.kinds() == ["started", "person", "ended"]
    with pytest.raises(NotSteerableError):
        agent._steer_from_control_plane("exec-1", "too late")
    assert live.take_notes() == ["wrap it up"]


async def test_a_run_that_takes_no_notes_opens_no_mailbox(live_agent):
    agent, recorder = live_agent
    ctx = ExecutionContext(
        run_id="run-1",
        execution_id="exec-2",
        agent_instance=agent,
        reasoner_name="r",
        run_watched=True,
    )
    from agentfield.execution_context import (
        reset_execution_context,
        set_execution_context,
    )

    token = set_execution_context(ctx)
    try:
        live = agent.live_run()
    finally:
        reset_execution_context(token)
    assert live is not None
    live.begin(harness="opencode", steerable=False)
    with pytest.raises(NotSteerableError):
        agent.steer("exec-2", "hi")
    await live.end()
    assert json.loads(recorder.entries[0].data) == {
        "harness": "opencode",
        "steerable": False,
    }


async def test_agent_steer_queues_without_a_receipt(live_agent):
    agent, recorder = live_agent
    box: asyncio.Queue = asyncio.Queue()
    agent._steer.open("exec-1", box)
    agent.steer("exec-1", "local note")
    assert box.get_nowait() == "local note"
    assert agent._relays.get("exec-1") is None


async def test_a_reasoner_that_never_ends_its_run_stops_taking_notes(live_agent):
    agent, _ = live_agent

    @agent.reasoner()
    async def forgetful() -> dict:
        live = agent.live_run()
        assert live is not None
        live.begin(harness="custom", steerable=True)
        return {}

    async with asgi(agent) as client:
        await start(client, "forgetful", "exec-3")
    await finish(agent)
    assert agent._steer.get("exec-3") is None
    with pytest.raises(NotSteerableError):
        agent.steer("exec-3", "anyone?")


async def test_bad_steer_paths_are_not_found(live_agent):
    agent, _ = live_agent
    async with asgi(agent) as client:
        response = await client.post(
            "/_internal/executions/%20/steer", json={"message": "hi"}
        )
    assert response.status_code == 404
