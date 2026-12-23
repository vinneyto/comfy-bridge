import asyncio
import base64
import hmac
import logging
import time
from contextlib import suppress
from dataclasses import dataclass
from urllib.parse import quote, urlencode
from uuid import uuid4

import aiohttp
from yarl import URL

from .common import (
    ASSET, MAX_ASSET, MAX_COMMAND, MAX_REPLY, TOKEN, BridgeError, bounded,
    clean_png, command_json, graph_for_job, object_json, origin, validate_editor, wire, workflow_path,
)
from .oidc import RELAY, TOKEN_SHAPE

LOG = logging.getLogger(__name__)
STATES = {"pending", "in_progress", "completed", "failed", "cancelled"}
RECONNECT = 2


@dataclass
class Job:
    workflow: str
    output_node: str
    prefix: str
    submitted: bool = False
    cancelled: bool = False
    progress: dict | None = None


class Worker:
    def __init__(self, base, http):
        self.base = origin(base, local_only=True)
        self.http = http
        self.client_id = str(uuid4())
        self.jobs = {}

    async def request(self, method, path, *, data=None, limit=MAX_REPLY):
        headers = {"Content-Type": "application/json"} if data is not None else None
        try:
            async with self.http.request(
                method, URL(self.base + path, encoded=True), data=data,
                headers=headers, allow_redirects=False,
            ) as response:
                return response.status, await bounded(response.content, limit)
        except (aiohttp.ClientError, TimeoutError) as exc:
            raise BridgeError("local ComfyUI request failed") from exc

    async def probe(self):
        code, raw = await self.request("GET", "/system_stats", limit=1 << 20)
        if code != 200:
            raise BridgeError("start local ComfyUI first; /system_stats was not reachable")
        object_json(raw)

    async def submit(self, cmd, result):
        ident = cmd["id"]
        if ident in self.jobs:
            raise BridgeError("job ID already used; check status rather than resubmitting")
        if len(self.jobs) >= 256:
            raise BridgeError("worker job limit reached; restart after active jobs finish")
        graph, output = await asyncio.to_thread(graph_for_job, cmd["graph"], ident)
        validate_editor(cmd["editor"])
        payload = wire({"prompt": graph, "client_id": self.client_id, "prompt_id": ident})
        editor = wire(cmd["editor"])
        if len(editor) > MAX_COMMAND or len(payload) > MAX_COMMAND:
            raise BridgeError("graph exceeds worker limit")
        job = Job(workflow_path(cmd["editor"], ident), output, f"image_{output.replace(':', '0')}_")
        self.jobs[ident] = job
        result["workflow"] = job.workflow
        path = "/userdata/" + quote(job.workflow, safe="")
        try:
            code, _ = await self.request("POST", path + "?overwrite=false", data=editor, limit=4096)
            if code != 200:
                raise BridgeError("could not save editor graph; no inference submitted")
            code, saved = await self.request("GET", path, limit=MAX_COMMAND)
            if code != 200 or not hmac.compare_digest(saved, editor):
                raise BridgeError("editor graph readback failed; no inference submitted")
        except BridgeError as exc:
            raise BridgeError(f"editor save/readback failed; no inference submitted ({exc})") from None
        job.submitted = True  # Retain this ID even if the request outcome becomes ambiguous.
        try:
            code, body = await self.request("POST", "/prompt", data=payload, limit=2 << 20)
            if code == 400:
                job.submitted = False
                raise BridgeError("local ComfyUI rejected this graph; check its node/model validation")
            if code != 200 or object_json(body).get("prompt_id") != ident:
                raise BridgeError("invalid prompt receipt")
        except BridgeError:
            if not job.submitted:
                raise
            raise BridgeError("submit outcome unconfirmed; query this job ID, do not resubmit") from None
        result["state"] = "pending"

    async def outputs(self, ident, job):
        code, raw = await self.request("GET", "/history/" + ident)
        history = object_json(raw).get(ident) if code == 200 else None
        outputs = history.get("outputs") if isinstance(history, dict) else None
        node = outputs.get(job.output_node) if isinstance(outputs, dict) else None
        images = node.get("images") if isinstance(node, dict) else None
        if not isinstance(images, list):
            raise BridgeError("could not verify output history")
        assets = []
        for item in images:
            if not isinstance(item, dict):
                continue
            name = item.get("filename")
            if (item.get("type") == "output" and item.get("subfolder") == "remote/" + ident
                    and isinstance(name, str) and name.startswith(job.prefix) and ASSET.fullmatch(name)):
                assets.append(name)
        return assets[:256]

    async def handle(self, cmd):
        op = cmd["op"]
        if op == "ping":
            return {"state": "online"}
        ident = cmd["id"]
        result = {"id": ident}
        try:
            if op == "submit":
                await self.submit(cmd, result)
                return result
            job = self.jobs.get(ident)
            if not job or not job.submitted:
                raise BridgeError("unknown or unsubmitted job on this worker")
            result["workflow"] = job.workflow
            path = "/api/jobs/" + ident
            if op == "cancel":
                try:
                    code, response = await self.request("POST", path + "/cancel", limit=4096)
                    cancelled = object_json(response).get("cancelled") if code == 200 else None
                    if type(cancelled) is not bool:
                        raise BridgeError("invalid cancel receipt")
                except BridgeError:
                    raise BridgeError("job-scoped cancel unconfirmed; no global interrupt used") from None
                result["cancel_requested"] = cancelled
                job.cancelled |= cancelled
            code, raw = await self.request("GET", path)
            if code == 404 and op != "asset":
                result["state"] = "cancelled" if job.cancelled else "unknown"
                return result
            status = object_json(raw) if code == 200 else {}
            state = status.get("status")
            if status.get("id") != ident or not isinstance(state, str) or state not in STATES:
                raise BridgeError("invalid local job state")
            result["state"] = state
            if state == "in_progress" and job.progress is not None:
                result["progress"] = job.progress
            if state != "completed":
                if op == "asset":
                    raise BridgeError("job has not successfully completed")
                return result
            assets = result["assets"] = await self.outputs(ident, job)
            if op == "asset":
                index = cmd.get("asset", 0)
                if index >= len(assets):
                    raise BridgeError("asset index is out of range")
                query = urlencode({"filename": assets[index], "subfolder": "remote/" + ident, "type": "output"})
                code, raw = await self.request("GET", "/view?" + query, limit=MAX_ASSET)
                if code != 200:
                    raise BridgeError("could not download bounded PNG output")
                png = await asyncio.to_thread(clean_png, raw)
                result["data"] = base64.b64encode(png).decode("ascii")
        except BridgeError as exc:
            result["error"] = str(exc)
        return result

    async def monitor(self):
        while True:
            try:
                async with self.http.ws_connect(
                    self.base + "/ws?clientId=" + self.client_id,
                    max_msg_size=8 << 20, heartbeat=10, compress=0,
                ) as ws:
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            event = object_json(msg.data)
                        except BridgeError:
                            continue
                        p = event.get("data")
                        if event.get("type") != "progress" or not isinstance(p, dict):
                            continue
                        ident = p.get("prompt_id")
                        if not isinstance(ident, str) or ident not in self.jobs:
                            continue
                        val, top, node = p.get("value"), p.get("max"), p.get("node")
                        if type(val) is int and type(top) is int and 0 <= val <= top and top > 0:
                            self.jobs[ident].progress = {
                                "node": str(node)[:128] if type(node) in {str, int} else "",
                                "value": val, "max": top,
                            }
            except (aiohttp.ClientError, TimeoutError, BridgeError):
                pass
            await asyncio.sleep(RECONNECT)

    async def exchange(self, ws, renew_at=None):
        while renew_at is None or time.time() < renew_at:
            try:
                # Only wait for a new command until renewal. Once received, finish
                # the command and send its receipt before closing this socket.
                remaining = None if renew_at is None else max(0, renew_at - time.time())
                async with asyncio.timeout(remaining):
                    message = await ws.receive()
            except TimeoutError:
                return
            if message.type != aiohttp.WSMsgType.TEXT:
                return
            cmd = command_json(message.data)
            try:
                async with asyncio.timeout(23):
                    response = await self.handle(cmd)
            except TimeoutError:
                response = {"error": "worker outcome unconfirmed; query job ID, do not replay"}
                if "id" in cmd:
                    response["id"] = cmd["id"]
            async with asyncio.timeout(5):
                await ws.send_str(wire(response).decode())

    async def serve(self, relay_base, token, *, oidc=False, renew_at=None, monitor_progress=True):
        base = origin(relay_base)
        if not (base == RELAY and TOKEN_SHAPE.fullmatch(token) if oidc else TOKEN.fullmatch(token)):
            raise BridgeError("invalid worker token")
        monitor = asyncio.create_task(self.monitor()) if monitor_progress else None
        try:
            while renew_at is None or time.time() < renew_at:
                try:
                    async with self.http.ws_connect(
                        base + "/v1/worker", headers={"Authorization": "Bearer " + token},
                        max_msg_size=MAX_COMMAND, heartbeat=10, compress=0,
                        timeout=aiohttp.ClientWSTimeout(ws_close=1),
                    ) as ws:
                        LOG.info("Connected to relay; Ctrl-C disconnects the worker")
                        await self.exchange(ws, renew_at)
                except aiohttp.WSServerHandshakeError as exc:
                    if exc.status in {401, 403}:
                        raise BridgeError("worker token was rejected") from None
                except (aiohttp.ClientError, ConnectionError, TimeoutError):
                    pass
                if renew_at is not None and time.time() >= renew_at:
                    return
                LOG.info("Relay unavailable; retry in %d seconds", RECONNECT)
                await asyncio.sleep(RECONNECT if renew_at is None else max(0, min(RECONNECT, renew_at - time.time())))
        finally:
            if monitor is not None:
                monitor.cancel()
                with suppress(asyncio.CancelledError):
                    await monitor
