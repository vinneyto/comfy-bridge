import asyncio
import hmac
import time
from dataclasses import dataclass

from aiohttp import WSMsgType, web

from .capabilities import HEADER, SCHEMA
from .common import (
    DEPS_HEADER, DEPS_OPS, GEOMETRY_FORMATS, GEOMETRY_HEADER, RUNTIME_MODEL_HEADER, VIDEO_HEADER, WORKFLOW_HEADER,
    MAX_COMMAND, MAX_REPLY,
    TOKEN, BridgeError, bounded, command_json, object_json, wire,
)


@dataclass
class Peer:
    ws: web.WebSocketResponse
    expires: int | None = None
    ready: bool = False
    supports_capabilities: bool = False
    supports_dependencies: bool = False
    supports_video: bool = False
    supports_runtime_models: bool = False
    supports_workflow: bool = False
    supports_geometry: bool = False
    pending: asyncio.Future | None = None


class Relay:
    def __init__(self, operator_token, worker_token, *, timeout=29, worker_auth=None):
        legacy = worker_auth is None and isinstance(worker_token, str) and TOKEN.fullmatch(worker_token)
        oidc = worker_auth is not None and worker_token is None
        if not (TOKEN.fullmatch(operator_token) and (oidc or (legacy and not hmac.compare_digest(operator_token, worker_token)))):
            raise BridgeError("relay requires distinct worker and operator tokens")
        self.operator = "Bearer " + operator_token
        self.worker = "Bearer " + worker_token if legacy else None
        self.worker_auth = worker_auth
        self.peer = None
        self.timeout = timeout
        self.app = web.Application(client_max_size=MAX_COMMAND)
        self.app.router.add_post("/v1/commands", self.commands)
        self.app.router.add_get("/v1/worker", self.connect, allow_head=False)
        self.app.on_shutdown.append(self.shutdown)

    @staticmethod
    def credentials(request):
        if "Origin" in request.headers or "Sec-Fetch-Site" in request.headers:
            raise web.HTTPForbidden()
        values = request.headers.getall("Authorization", [])
        if len(values) != 1 or not values[0].startswith("Bearer "):
            raise web.HTTPUnauthorized()
        return values[0]

    @classmethod
    def authorize(cls, request, expected):
        if not hmac.compare_digest(cls.credentials(request).encode(), expected.encode()):
            raise web.HTTPUnauthorized()

    async def retire(self, peer):
        if self.peer is peer:
            self.peer = None  # Fence the exact peer before any further await.
        if peer.pending is not None and not peer.pending.done():
            peer.pending.set_result(None)
        await peer.ws.close()

    async def shutdown(self, _app):
        if self.peer is not None:
            await self.retire(self.peer)

    async def connect(self, request):
        expires = None
        if self.worker_auth is None:
            self.authorize(request, self.worker)
        else:
            token = self.credentials(request)[7:]
            expires = await self.worker_auth(token)
            if type(expires) is not int or expires <= time.time():
                raise web.HTTPUnauthorized()
        if self.peer is not None:
            raise web.HTTPConflict(text="a worker is already connected")
        ws = web.WebSocketResponse(max_msg_size=MAX_REPLY, heartbeat=10, timeout=1, compress=False)
        peer = Peer(ws, expires, supports_capabilities=request.headers.get(HEADER) == SCHEMA,
                    supports_dependencies=request.headers.get(DEPS_HEADER) == "1",
                    supports_video=request.headers.get(VIDEO_HEADER) == "1",
                    supports_runtime_models=request.headers.get(RUNTIME_MODEL_HEADER) == "1",
                    supports_workflow=request.headers.get(WORKFLOW_HEADER) == "1",
                    supports_geometry=request.headers.get(GEOMETRY_HEADER) == "1")
        self.peer = peer
        try:
            remaining = None if expires is None else max(0, expires - time.time())
            async with asyncio.timeout(remaining):
                await ws.prepare(request)
                peer.ready = True
                async for message in ws:
                    pending = peer.pending
                    if message.type != WSMsgType.TEXT or pending is None or pending.done():
                        break
                    try:
                        response = object_json(message.data)
                        if response.keys() - {"id", "state", "workflow", "progress", "assets", "cancel_requested",
                                              "error", "data", "format", "capabilities", "install_enabled", "packages", "package", "outcome"}:
                            break
                    except BridgeError:
                        break
                    pending.set_result(response)
        except TimeoutError:
            if not ws.prepared:
                raise web.HTTPUnauthorized() from None
        finally:
            await self.retire(peer)
        return ws

    async def commands(self, request):
        self.authorize(request, self.operator)
        if request.content_type != "application/json" or request.headers.get("Content-Encoding", "identity") != "identity":
            raise web.HTTPUnsupportedMediaType()
        try:
            async with asyncio.timeout(10):
                cmd = command_json(await bounded(request.content, MAX_COMMAND))
                raw_command = wire(cmd)
                if len(raw_command) > MAX_COMMAND:
                    raise BridgeError("command exceeds relay limit")
        except BridgeError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from None
        except TimeoutError:
            raise web.HTTPRequestTimeout() from None
        peer = self.peer
        if peer is None or not peer.ready or peer.ws.closed:
            raise web.HTTPServiceUnavailable(text="no worker connected")
        if peer.expires is not None and peer.expires <= time.time():
            raise web.HTTPServiceUnavailable(text="worker sign-in expired")
        if peer.pending is not None:
            raise web.HTTPConflict(text="worker is busy")
        if cmd["op"] == "capabilities" and not peer.supports_capabilities:
            return web.json_response({"error": "update the Comfy Bridge worker to query capabilities"})
        if cmd["op"] in DEPS_OPS and not peer.supports_dependencies:
            receipt = {"error": "update the Comfy Bridge worker to manage the local dependency catalog"}
            if "id" in cmd:
                receipt["id"] = cmd["id"]
            return web.json_response(receipt)
        if cmd["op"] == "vace-submit" and not peer.supports_video:
            return web.json_response({"id": cmd["id"], "error": "connect a worker with the Wan VACE profile enabled"})
        if cmd["op"] == "deps-install-model" and not peer.supports_runtime_models:
            return web.json_response({"id": cmd["id"], "error": "connect a worker with runtime model admission enabled"})
        if cmd["op"] == "workflow-submit" and not peer.supports_workflow:
            return web.json_response({"id": cmd["id"], "error": "connect a worker with declarative workflow submission enabled"})
        pending = peer.pending = asyncio.get_running_loop().create_future()
        try:
            async with asyncio.timeout(self.timeout):
                await peer.ws.send_str(raw_command.decode())
                response = await pending
                if response is None or response.get("id", "") != cmd.get("id", ""):
                    raise BridgeError("worker connection closed or invalid job receipt")
                if "data" in response and cmd["op"] != "asset":
                    raise BridgeError("unexpected asset response")
                if "format" in response:
                    fmt = response["format"]
                    approved = isinstance(fmt, str) and (
                        (fmt == "mp4" and (peer.supports_video or peer.supports_workflow))
                        or (fmt in GEOMETRY_FORMATS and peer.supports_workflow and peer.supports_geometry)
                    )
                    if cmd["op"] != "asset" or not approved or not isinstance(response.get("data"), str):
                        raise BridgeError("unexpected typed asset format")
                if cmd["op"] == "capabilities":
                    if set(response) not in ({"capabilities"}, {"error"}) or (
                        "capabilities" in response and not isinstance(response["capabilities"], dict)
                    ):
                        raise BridgeError("invalid capabilities response")
                elif "capabilities" in response:
                    raise BridgeError("unexpected capabilities response")
                if cmd["op"] not in DEPS_OPS and response.keys() & {"install_enabled", "packages", "package", "outcome"}:
                    raise BridgeError("unexpected dependency response")
                raw = wire(response)
                if len(raw) > MAX_REPLY:
                    raise BridgeError("response exceeds limit")
                return web.Response(body=raw, content_type="application/json")
        except TimeoutError:
            await self.retire(peer)
            raise web.HTTPGatewayTimeout(text="worker outcome unconfirmed; query job ID, do not replay") from None
        except (BridgeError, ConnectionError, RuntimeError, ValueError):
            await self.retire(peer)
            raise web.HTTPBadGateway(text="worker outcome unconfirmed; query job ID, do not replay") from None
        except asyncio.CancelledError:
            await self.retire(peer)
            raise
        finally:
            peer.pending = None
