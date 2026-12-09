"""The outbound node link (agentfield/node_link.py) against a fake control plane.

Mirrors sdk/go/agent/harness_live_test.go: deliveries over the link are
served once (a redelivery gets the same ack), steers carried as http or as
their own kind reach the mailbox, relay entries ride an `entries` frame and
fall back to HTTP without a link, and a link-only node has no inbound port.
"""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
import websockets

from agentfield._relay import RelayEntry, RelayRefused
from agentfield.agent import Agent
from agentfield.client import ApprovalResult
from agentfield.node_link import (
    NodeLink,
    is_link_url,
    link_enabled,
    link_only,
    link_url,
)


def make_agent(monkeypatch, **kwargs: Any) -> Agent:
    monkeypatch.setenv("AGENTFIELD_LOG_STDOUT", "off")
    return Agent(
        node_id="demo",
        agentfield_server=kwargs.pop("server", "http://127.0.0.1:1"),
        api_key="k",
        auto_register=False,
        enable_did=False,
        **kwargs,
    )


def request_headers(conn: Any) -> Any:
    request = getattr(conn, "request", None)
    return request.headers if request is not None else conn.request_headers


class FakeControlPlane:
    """A link endpoint that records frames and answers what it is told to."""

    def __init__(self) -> None:
        self.frames: List[Dict[str, Any]] = []
        self.hello = asyncio.get_running_loop().create_future()
        self.conn: Any = None
        self.headers: Any = None
        self.answer_entries = True

    async def handler(self, conn: Any) -> None:
        self.conn = conn
        self.headers = request_headers(conn)
        async for raw in conn:
            frame = json.loads(raw)
            self.frames.append(frame)
            if frame["t"] == "hello" and not self.hello.done():
                self.hello.set_result(frame)
            elif frame["t"] == "entries" and self.answer_entries:
                through = max(e["seq"] for e in frame["body"]["entries"])
                await conn.send(
                    json.dumps(
                        {
                            "v": 1,
                            "t": "ok",
                            "seq": frame["seq"],
                            "body": {"code": 200, "through": through},
                        }
                    )
                )

    async def deliver(
        self, delivery_id: str, exec_id: str, body: Dict[str, Any]
    ) -> None:
        await self.conn.send(
            json.dumps(
                {
                    "v": 1,
                    "t": "deliver",
                    "id": delivery_id,
                    "exec": exec_id,
                    "body": body,
                }
            )
        )

    async def next_ack(self) -> Dict[str, Any]:
        for _ in range(400):
            for i, frame in enumerate(self.frames):
                if frame["t"] == "ack":
                    return self.frames.pop(i)
            await asyncio.sleep(0.005)
        raise AssertionError("no ack")


@pytest.fixture
async def linked(monkeypatch):
    cp = FakeControlPlane()
    async with websockets.serve(cp.handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        agent = make_agent(monkeypatch, server=f"http://127.0.0.1:{port}")
        link: NodeLink = agent._link
        task = asyncio.create_task(
            link.run_once(f"ws://127.0.0.1:{port}/api/v1/nodes/demo/link")
        )
        await asyncio.wait_for(cp.hello, 3)
        for _ in range(400):
            if link.up:
                break
            await asyncio.sleep(0.005)
        yield agent, cp
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def carried_steer(exec_id: str, message: str) -> Dict[str, Any]:
    return {
        "kind": "http",
        "method": "POST",
        "path": f"/_internal/executions/{exec_id}/steer",
        "headers": {"Content-Type": "application/json", "X-Execution-ID": exec_id},
        "body": base64.b64encode(json.dumps({"message": message}).encode()).decode(),
    }


def test_link_address_and_switches(monkeypatch):
    assert (
        link_url("http://cp:8080", "my node")
        == "ws://cp:8080/api/v1/nodes/my%20node/link"
    )
    assert (
        link_url("https://cp.example/base/", "n")
        == "wss://cp.example/base/api/v1/nodes/n/link"
    )
    assert link_url("not a url", "n") is None
    monkeypatch.delenv("AGENTFIELD_NODE_LINK", raising=False)
    assert link_enabled()
    monkeypatch.setenv("AGENTFIELD_NODE_LINK", "off")
    assert not link_enabled()
    monkeypatch.setenv("AGENTFIELD_NODE_LINK_ONLY", "1")
    assert link_only()
    assert is_link_url("http://demo.nodelink") and not is_link_url(
        "http://localhost:8001"
    )


def test_a_link_only_node_registers_the_link_host(monkeypatch):
    monkeypatch.setenv("AGENTFIELD_NODE_LINK_ONLY", "1")
    agent = make_agent(monkeypatch)
    assert agent.base_url == "http://demo.nodelink"
    agent._apply_discovery_response({"resolved_base_url": "http://10.0.0.5:8001"})
    assert agent.base_url == "http://demo.nodelink"


async def test_hello_names_the_node_and_what_it_takes(linked):
    agent, cp = linked
    hello = cp.hello.result()
    assert hello["v"] == 1 and hello["seq"] == 1
    assert hello["body"]["accepts"] == ["http", "steer", "cancel"]
    assert hello["body"]["sdk"] == "python"
    assert cp.headers["X-API-Key"] == "k"


async def test_steers_over_the_link_and_a_redelivery_is_not_a_second_steer(linked):
    agent, cp = linked
    box: asyncio.Queue = asyncio.Queue(maxsize=16)
    agent._steer.open("exec-write", box)

    await cp.deliver(
        "dlv_1", "exec-plan", carried_steer("exec-plan", "also add a doc comment")
    )
    first = await cp.next_ack()
    await cp.deliver(
        "dlv_2", "exec-write", carried_steer("exec-write", "also add a doc comment")
    )
    second = await cp.next_ack()
    await cp.deliver(
        "dlv_2", "exec-write", carried_steer("exec-write", "also add a doc comment")
    )
    again = await cp.next_ack()

    assert first["id"] == "dlv_1"
    assert first["body"]["result"]["code"] == 409
    assert b"not running anything that takes notes right now" in base64.b64decode(
        first["body"]["result"]["body"]
    )
    assert second["body"]["outcome"] == "accepted"
    assert second["body"]["result"]["code"] == 200
    assert again["body"] == second["body"], "a redelivery is answered with the same ack"
    assert box.qsize() == 1
    assert box.get_nowait() == "also add a doc comment"


async def test_dedicated_steer_cancel_and_unknown_kinds(linked, monkeypatch):
    agent, cp = linked
    box: asyncio.Queue = asyncio.Queue(maxsize=16)
    agent._steer.open("exec-1", box)

    await cp.deliver("d1", "exec-1", {"kind": "steer", "message": "wrap it up"})
    assert (await cp.next_ack())["body"] == {"outcome": "accepted"}
    await cp.deliver("d2", "exec-9", {"kind": "steer", "message": "hi"})
    rejected = await cp.next_ack()
    assert rejected["body"]["outcome"] == "rejected"
    assert "cannot be steered" in rejected["body"]["error"]

    cancelled: List[str] = []

    async def fake_cancel(agent_: Any, exec_id: str) -> bool:
        cancelled.append(exec_id)
        return True

    monkeypatch.setattr("agentfield.cancel.cancel_execution", fake_cancel)
    await cp.deliver("d3", "exec-1", {"kind": "cancel"})
    assert (await cp.next_ack())["body"] == {"outcome": "accepted"}
    assert cancelled == ["exec-1"]

    await cp.deliver("d4", "exec-1", {"kind": "dispatch"})
    assert (await cp.next_ack())["body"]["outcome"] == "rejected"
    assert box.get_nowait() == "wrap it up"


async def test_a_carried_request_runs_on_the_agents_own_app(linked):
    agent, cp = linked

    @agent.reasoner()
    async def echo(text: str) -> dict:
        return {"echo": text}

    await cp.deliver(
        "d1",
        "",
        {
            "kind": "http",
            "method": "POST",
            "path": "/reasoners/echo",
            "headers": {"Content-Type": "application/json"},
            "body": base64.b64encode(b'{"text": "hi"}').decode(),
        },
    )
    ack = await cp.next_ack()
    result = ack["body"]["result"]
    assert result["code"] == 200
    assert result["headers"]["Content-Type"] == "application/json"
    assert json.loads(base64.b64decode(result["body"]))["echo"] == "hi"


async def test_relay_entries_ride_the_link_with_the_links_own_seq(linked, monkeypatch):
    agent, cp = linked
    over_http: List[List[int]] = []

    async def http_relay(execution_id: str, entries: List[RelayEntry]) -> int:
        over_http.append([e.seq for e in entries])
        return entries[-1].seq

    monkeypatch.setattr(agent.client, "post_execution_relay", http_relay)
    relay = agent._relays.relay_for("exec-1")
    relay.send("started", {"harness": "codeaf", "steerable": True})
    relay.send("line", '{"type":"text"}')
    assert await relay.flush(3)

    entries = [f for f in cp.frames if f["t"] == "entries"]
    assert entries and entries[0]["exec"] == "exec-1"
    assert entries[0]["seq"] >= 2, "the frame seq is the link's counter (hello is 1)"
    assert [e["seq"] for e in entries[0]["body"]["entries"]] == [1, 2]
    assert entries[0]["body"]["entries"][1]["data"] == {"type": "text"}
    assert over_http == []

    # No answer on the link: the same entries go by HTTP.
    cp.answer_entries = False
    monkeypatch.setattr("agentfield.node_link.LINK_ASK_TIMEOUT", 0.05)
    assert await agent._deliver_relay("exec-2", [RelayEntry(1, "ended", "{}")]) == 1
    assert over_http == [[1]]


async def test_a_400_on_the_link_lets_the_batch_go(linked):
    agent, cp = linked
    cp.answer_entries = False

    async def refuse() -> None:
        for _ in range(400):
            if any(f["t"] == "entries" for f in cp.frames):
                break
            await asyncio.sleep(0.005)
        frame = next(f for f in cp.frames if f["t"] == "entries")
        await cp.conn.send(
            json.dumps(
                {
                    "v": 1,
                    "t": "ok",
                    "seq": frame["seq"],
                    "body": {"code": 400, "error": "bad"},
                }
            )
        )

    answering = asyncio.create_task(refuse())
    with pytest.raises(RelayRefused):
        await agent._deliver_relay("exec-1", [RelayEntry(1, "line", "{}")])
    await answering


async def test_without_a_link_relay_goes_by_http(monkeypatch):
    agent = make_agent(monkeypatch)
    sent: List[str] = []

    async def http_relay(execution_id: str, entries: List[RelayEntry]) -> int:
        sent.append(execution_id)
        return 1

    monkeypatch.setattr(agent.client, "post_execution_relay", http_relay)
    assert await agent._deliver_relay("exec-1", [RelayEntry(1, "line", "{}")]) == 1
    assert sent == ["exec-1"]


async def test_a_refused_upgrade_reports_its_status(monkeypatch):
    async def refuse(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(refuse, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    agent = make_agent(monkeypatch)
    async with server:
        assert await agent._link.run_once(f"ws://127.0.0.1:{port}/x") == (False, 404)


async def test_pause_resumes_from_approval_status_without_the_callback(monkeypatch):
    agent = make_agent(monkeypatch)
    future = await agent._pause_manager.register("apr_1", "exec-1")
    answers = iter(["pending", "approved"])

    async def status(execution_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            status=next(answers),
            approval_request_id="apr_1",
            feedback="ok",
            response=None,
        )

    monkeypatch.setattr(agent.client, "get_approval_status", status)
    poller = asyncio.create_task(agent._poll_approval("exec-1", "apr_1", 0.01))
    result: ApprovalResult = await asyncio.wait_for(future, 2)
    await poller
    assert result.decision == "approved" and result.feedback == "ok"
