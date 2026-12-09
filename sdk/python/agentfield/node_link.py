"""The node link, from the SDK's side.

The control plane's node link (``control-plane/internal/nodelink``) is one
WebSocket a node opens and keeps open, so the control plane can reach a node
it cannot dial. The agent opens it after registering and serves:

- ``http``: one request the control plane would have dialed (a dispatch, a
  nested call, a cancel, a steer, an approval callback), run on this agent's
  own ASGI app, with the response as the ack. A node in link-only mode
  (``AGENTFIELD_NODE_LINK_ONLY=1``) registers ``base_url``
  ``http://<node_id>.nodelink`` and listens on loopback only, so it has no
  inbound port and every request reaches it this way;
- ``steer`` and ``cancel``, the two kinds that came before the http carrier.

A redelivery is never a second run. The control plane redelivers a delivery
until it is acked, on a timer and on every reconnect. A delivery id this node
is still serving is ignored; one it has served is answered with the ack it
gave, on whichever link is up when it is asked again.

It is on by default and costs nothing when the control plane has no link: a
control plane that refuses the upgrade is asked again only every few minutes.
``AGENTFIELD_NODE_LINK=off`` turns it off. Ported from ``sdk/go/agent/link.go``;
the frames are described in ``docs/app-link-contract.md``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import urllib.parse
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, MutableMapping, Optional, Tuple

from .logger import log_info, log_warn

if TYPE_CHECKING:
    from .agent import Agent

LINK_VERSION = 1
# How long a served delivery's ack is kept for a redelivery.
LINK_KEEP_SECONDS = 30 * 60
# How long an up-frame waits for its ok.
LINK_ASK_TIMEOUT = 10.0
# How often a control plane without a link (404/401/403) is asked again.
LINK_ABSENT_RETRY = 5 * 60.0
# The delivery kinds this node serves.
LINK_ACCEPTS = ["http", "steer", "cancel"]
LINK_HOST_SUFFIX = ".nodelink"


class NoLinkError(Exception):
    """No node link is up to carry a frame; the caller uses HTTP."""


def link_enabled() -> bool:
    value = os.environ.get("AGENTFIELD_NODE_LINK", "").strip().lower()
    return value not in {"0", "off", "false", "no"}


def link_only() -> bool:
    """This node has no inbound port and is reached only down its link."""
    value = os.environ.get("AGENTFIELD_NODE_LINK_ONLY", "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def link_only_url(node_id: str) -> str:
    """The base_url a link-only node registers."""
    return f"http://{node_id}{LINK_HOST_SUFFIX}"


def is_link_url(url: Optional[str]) -> bool:
    host = urllib.parse.urlparse(url or "").hostname or ""
    return host.endswith(LINK_HOST_SUFFIX)


def link_url(agentfield_server: str, node_id: str) -> Optional[str]:
    """The control plane's link address for this node."""
    base = urllib.parse.urlparse((agentfield_server or "").strip())
    if not base.netloc:
        return None
    scheme = "wss" if base.scheme == "https" else "ws"
    path = (
        base.path.rstrip("/")
        + "/api/v1/nodes/"
        + urllib.parse.quote(node_id, safe="")
        + "/link"
    )
    return urllib.parse.urlunparse((scheme, base.netloc, path, "", "", ""))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _b64decode(value: Any) -> bytes:
    """Go encodes a []byte as base64 in JSON."""
    if not value:
        return b""
    if isinstance(value, str):
        try:
            return base64.b64decode(value)
        except ValueError:
            return value.encode("utf-8")
    return b""


def _refused_status(exc: BaseException) -> Optional[int]:
    """The HTTP status of a refused upgrade, across websockets versions."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None) or getattr(exc, "status_code", None)
    return status if isinstance(status, int) else None


class NodeLink:
    """One agent's link: its connection, the deliveries it served and the
    up-frames still waiting for their ok."""

    def __init__(self, agent: "Agent") -> None:
        self._agent = agent
        self._conn: Any = None
        self._write_lock = asyncio.Lock()
        self._served: Dict[str, Tuple[Optional[str], float]] = {}
        self._seq = 1  # hello is 1
        self._waits: Dict[int, "asyncio.Future[Dict[str, Any]]"] = {}
        self._task: Optional["asyncio.Task[None]"] = None
        self._serving: set["asyncio.Task[None]"] = set()

    @property
    def up(self) -> bool:
        return self._conn is not None

    def start(self) -> None:
        """Open and keep the link, unless it is off or already running."""
        agent = self._agent
        if not link_enabled() or not agent.node_id:
            return
        if self._task is not None and not self._task.done():
            return
        target = link_url(agent.agentfield_server or "", agent.node_id)
        if target is None:
            return
        self._task = asyncio.get_running_loop().create_task(self._loop(target))

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        for serving in list(self._serving):
            serving.cancel()

    async def _loop(self, target: str) -> None:
        backoff = 1.0
        while True:
            came_up, status = await self.run_once(target)
            if came_up:
                backoff = 1.0
            wait = backoff
            if not link_only() and status in (401, 403, 404):
                # No link on this control plane (or not for us): ask again rarely.
                wait = LINK_ABSENT_RETRY
            await asyncio.sleep(wait)
            if backoff < 10:
                backoff *= 2

    def _headers(self) -> Dict[str, str]:
        agent = self._agent
        headers = {"X-Agent-Instance-ID": agent.node_id}
        api_key = getattr(agent, "api_key", None) or getattr(
            agent.client, "api_key", None
        )
        if api_key:
            headers["X-API-Key"] = api_key
        return headers

    async def run_once(self, target: str) -> Tuple[bool, Optional[int]]:
        """Hold one link until it drops. Says whether it came up, and the
        HTTP status a refused upgrade answered."""
        from .memory_events import _HEADERS_KWARG
        import websockets

        # The control plane pings; this node answers. It caps frames at 1 MiB.
        options: Dict[str, Any] = {
            "max_size": None,
            "ping_interval": None,
            _HEADERS_KWARG: self._headers(),
        }
        try:
            conn = await asyncio.wait_for(
                websockets.connect(target, **options), timeout=10
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return False, _refused_status(exc)
        try:
            # Publish the connection only after hello, so no up-frame goes
            # before the control plane has adopted the link.
            await conn.send(
                self._frame(
                    "hello",
                    seq=1,
                    body={
                        "instance_id": self._agent.node_id,
                        "sdk": "python",
                        "version": getattr(self._agent, "version", "") or "",
                        "accepts": LINK_ACCEPTS,
                    },
                )
            )
            self._conn = conn
            log_info(f"node link up ({target})")
            async for raw in conn:
                try:
                    frame = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(frame, dict):
                    continue
                if frame.get("t") == "deliver":
                    await self._serve(frame)
                elif frame.get("t") == "ok":
                    self._answered(frame)
            return True, None
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_warn(f"node link down: {exc}")
            return True, None
        finally:
            if self._conn is conn:
                self._conn = None
            for waiting in self._waits.values():
                if not waiting.done():
                    waiting.set_exception(NoLinkError("the node link dropped"))
            await conn.close()

    # ── up-frames ──────────────────────────────────────────────────────────

    @staticmethod
    def _frame(
        t: str,
        *,
        seq: Optional[int] = None,
        id: Optional[str] = None,
        exec: Optional[str] = None,
        body: Any = None,
        raw_body: Optional[str] = None,
    ) -> str:
        frame: Dict[str, Any] = {"v": LINK_VERSION, "t": t, "ts": _now()}
        if id:
            frame["id"] = id
        if exec:
            frame["exec"] = exec
        if seq:
            frame["seq"] = seq
        if raw_body is None and body is not None:
            raw_body = json.dumps(body, separators=(",", ":"))
        text = json.dumps(frame, separators=(",", ":"))
        if raw_body is not None:
            text = text[:-1] + ',"body":' + raw_body + "}"
        return text

    async def _write(self, text: str) -> bool:
        conn = self._conn
        if conn is None:
            return False
        async with self._write_lock:
            try:
                await asyncio.wait_for(conn.send(text), LINK_ASK_TIMEOUT)
                return True
            except asyncio.CancelledError:
                raise
            except Exception:
                return False

    async def ask(
        self,
        t: str,
        exec: str = "",
        *,
        body: Any = None,
        raw_body: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Send one up-frame and wait for its ok.

        The frame's seq is this node's own counter and nothing else: the
        control plane answers it by that number, so a data seq never goes
        there (it travels in the body). Raises ``NoLinkError`` with no link
        up or no answer on it.
        """
        if self._conn is None:
            raise NoLinkError("no node link is up")
        self._seq += 1
        seq = self._seq
        waiting: "asyncio.Future[Dict[str, Any]]" = (
            asyncio.get_running_loop().create_future()
        )
        self._waits[seq] = waiting
        try:
            if not await self._write(
                self._frame(t, seq=seq, exec=exec, body=body, raw_body=raw_body)
            ):
                raise NoLinkError("no node link is up")
            try:
                answer = await asyncio.wait_for(waiting, timeout or LINK_ASK_TIMEOUT)
            except asyncio.TimeoutError:
                raise NoLinkError(
                    f"the control plane did not answer {t} within {timeout or LINK_ASK_TIMEOUT:g}s"
                ) from None
        finally:
            self._waits.pop(seq, None)
        body_out = answer.get("body")
        if not isinstance(body_out, dict):
            raise NoLinkError(f"the control plane's answer to {t} is not an ok")
        return body_out

    def _answered(self, frame: Dict[str, Any]) -> None:
        waiting = self._waits.get(frame.get("seq") or 0)
        if waiting is not None and not waiting.done():
            waiting.set_result(frame)

    # ── deliveries ─────────────────────────────────────────────────────────

    async def _serve(self, frame: Dict[str, Any]) -> None:
        """Answer one delivery, once."""
        delivery_id = str(frame.get("id") or "")
        exec_id = str(frame.get("exec") or "")
        now = time.monotonic()
        for served_id, (cached, at) in list(self._served.items()):
            if cached is not None and now - at > LINK_KEEP_SECONDS:
                del self._served[served_id]
        seen = self._served.get(delivery_id)
        if seen is not None:
            if seen[0] is not None:
                await self._write(
                    self._frame("ack", id=delivery_id, exec=exec_id, raw_body=seen[0])
                )
            return
        self._served[delivery_id] = (None, now)
        body = frame.get("body")
        delivery: Dict[str, Any] = body if isinstance(body, dict) else {}
        kind = delivery.get("kind")
        if kind == "http":
            # A request can run for minutes (a synchronous reasoner): it is
            # served beside the read loop, never in it.
            task = asyncio.get_running_loop().create_task(
                self._serve_http(delivery_id, exec_id, delivery)
            )
            self._serving.add(task)
            task.add_done_callback(self._serving.discard)
            return
        ack: Dict[str, Any]
        if kind == "steer":
            try:
                self._agent._steer_from_control_plane(
                    exec_id, str(delivery.get("message") or "")
                )
            except Exception as exc:
                ack = {"outcome": "rejected", "error": str(exc)}
            else:
                log_info(f"steer for {exec_id} arrived over the link")
                ack = {"outcome": "accepted"}
        elif kind == "cancel":
            from .cancel import cancel_execution

            await cancel_execution(self._agent, exec_id)
            ack = {"outcome": "accepted"}
        else:
            ack = {
                "outcome": "rejected",
                "error": f"this node does not take {kind} over the link",
            }
        await self._answer(delivery_id, exec_id, ack)

    async def _answer(
        self, delivery_id: str, exec_id: str, ack: Dict[str, Any]
    ) -> None:
        raw = json.dumps(ack, separators=(",", ":"))
        if delivery_id in self._served:
            self._served[delivery_id] = (raw, time.monotonic())
        await self._write(
            self._frame("ack", id=delivery_id, exec=exec_id, raw_body=raw)
        )

    async def _serve_http(
        self, delivery_id: str, exec_id: str, delivery: Dict[str, Any]
    ) -> None:
        try:
            result = await self.serve_http(delivery)
        except Exception as exc:  # the app itself failed: a 500, like a server would
            result = {
                "code": 500,
                "headers": {},
                "body": base64.b64encode(str(exc).encode()).decode(),
            }
        await self._answer(
            delivery_id, exec_id, {"outcome": "accepted", "result": result}
        )

    async def serve_http(self, delivery: Dict[str, Any]) -> Dict[str, Any]:
        """Run one carried request on this agent's own ASGI app."""
        method = str(delivery.get("method") or "POST").upper()
        target = urllib.parse.urlsplit(str(delivery.get("path") or "/"))
        body = _b64decode(delivery.get("body"))
        raw_headers = delivery.get("headers")
        carried: Dict[str, Any] = raw_headers if isinstance(raw_headers, dict) else {}
        headers: List[Tuple[bytes, bytes]] = [
            (str(k).lower().encode("latin-1"), str(v).encode("latin-1"))
            for k, v in carried.items()
        ]
        if not any(k == b"content-length" for k, _ in headers):
            headers.append((b"content-length", str(len(body)).encode()))
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": urllib.parse.unquote(target.path or "/"),
            "raw_path": (target.path or "/").encode("latin-1"),
            "query_string": target.query.encode("latin-1"),
            "root_path": "",
            "headers": headers,
            "client": ("127.0.0.1", 0),
            "server": ("127.0.0.1", 0),
        }
        sent_body = False

        async def receive() -> MutableMapping[str, Any]:
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": body, "more_body": False}
            # Nothing more will come; wait like a connection that stays open.
            await asyncio.Event().wait()
            return {"type": "http.disconnect"}

        status = 500
        out_headers: Dict[str, str] = {}
        chunks: List[bytes] = []

        async def send(message: MutableMapping[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = int(message["status"])
                for k, v in message.get("headers", []):
                    name = k.decode("latin-1")
                    out_headers.setdefault(_canonical(name), v.decode("latin-1"))
            elif message["type"] == "http.response.body":
                chunks.append(message.get("body", b""))

        await self._agent(scope, receive, send)
        return {
            "code": status,
            "headers": out_headers,
            "body": base64.b64encode(b"".join(chunks)).decode("ascii"),
        }


def _canonical(name: str) -> str:
    """Content-Type, as Go's http.Header spells it."""
    return "-".join(part.capitalize() for part in name.split("-"))
