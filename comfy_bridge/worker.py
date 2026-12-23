import asyncio
import base64
import hmac
import logging
import re
import time
from contextlib import suppress
from dataclasses import dataclass
from urllib.parse import quote, urlencode
from uuid import uuid4

import aiohttp
from yarl import URL

from .capabilities import HEADER, SCHEMA, inventory
from .common import (
    ASSET, DEPS_HEADER, DEPS_OPS, MAX_ASSET, MAX_COMMAND, MAX_REPLY, MAX_VIDEO_INPUT, MAX_VIDEO_REFERENCE,
    RUNTIME_MODEL_HEADER, TOKEN, VIDEO_HEADER, BridgeError, bounded,
    clean_png, command_json, graph_for_job, object_json, origin, validate_editor, wire, workflow_path,
)
from .oidc import RELAY, TOKEN_SHAPE
from .video import OUTPUT_NODE, checked_decode, graph_and_editor, names, prepare_media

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
    video: bool = False
    terminal_state: str | None = None


class Worker:
    def __init__(self, base, http, *, installer=None, video_enabled=False):
        self.base = origin(base, local_only=True)
        self.http = http
        self.client_id = str(uuid4())
        self.jobs = {}
        self.installer = installer
        self.dependency_jobs = {}
        self.dependency_requests = {}
        self.dependency_task = None
        self.video_enabled = video_enabled

    async def finish_dependencies(self):
        if self.dependency_task is not None:
            await self.dependency_task

    @property
    def runtime_models(self):
        return self.installer is not None and self.installer.allow_runtime_models

    async def install_dependency(self, receipt, item):
        total = item.size

        def progress(phase, value):
            receipt['progress'] = {'phase': phase, 'value': value, 'max': total}

        try:
            outcome = await self.installer.install_admitted(self.http, item, progress=progress)
        except BridgeError as exc:
            receipt.update(state="failed", error=str(exc))
        except (aiohttp.ClientError, OSError, TimeoutError, ValueError):
            receipt.update(state="failed", error="package transfer or local file operation failed")
        except asyncio.CancelledError:
            receipt.update(state="failed", error="worker stopped during package installation")
            raise
        except Exception as exc:
            LOG.error("Dependency install failed unexpectedly: %s", type(exc).__name__)
            receipt.update(state="failed", error="package could not be installed")
        else:
            progress('completed', total)
            receipt.update(state="completed", outcome=outcome)

    def dependency_command(self, cmd):
        op = cmd["op"]
        if op == "deps-list":
            try:
                return {"install_enabled": self.installer is not None,
                        "packages": self.installer.list() if self.installer else []}
            except BridgeError as exc:
                return {"error": str(exc)}
        ident = cmd["id"]
        receipt = {"id": ident}
        try:
            if self.installer is None:
                raise BridgeError("dependency install is disabled on this worker")
            previous = self.dependency_jobs.get(ident)
            request = (op, cmd.get("package") if op == "deps-install" else
                       wire(cmd["model"]) if op == "deps-install-model" else None)
            if previous is not None:
                if op != "deps-status" and request != self.dependency_requests[ident]:
                    raise BridgeError("install ID already belongs to a different package")
                return previous.copy()
            if op == "deps-status":
                raise BridgeError("unknown install ID on this worker")
            if self.dependency_task is not None and not self.dependency_task.done():
                raise BridgeError("a package install is already running")
            if len(self.dependency_jobs) >= 256:
                raise BridgeError("dependency job limit reached; restart worker after transfers finish")
            if op == "deps-install-model":
                item = self.installer.admit_model(cmd["model"])
                key = item.name
            else:
                key = cmd["package"]
                item = self.installer.admit(key)
            receipt.update(package=key, state="in_progress", progress={
                'phase': 'preparing', 'value': 0, 'max': item.size})
            self.dependency_jobs[ident] = receipt
            self.dependency_requests[ident] = request
            self.dependency_task = asyncio.create_task(self.install_dependency(receipt, item))
        except BridgeError as exc:
            receipt["error"] = str(exc)
        return receipt.copy()

    async def request(self, method, path, *, data=None, limit=MAX_REPLY):
        headers = {"Content-Type": "application/json"} if isinstance(data, bytes) else None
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
        video = cmd["op"] == "vace-submit"
        if video:
            if not self.video_enabled:
                raise BridgeError("Wan VACE profile is disabled on this worker")
            previous = next(((oid, j) for oid, j in reversed(self.jobs.items()) if j.video and j.submitted), None)
            if previous is not None and previous[1].terminal_state is None:
                oid, old = previous
                code, raw = await self.request("GET", "/api/jobs/" + oid, limit=2 << 20)
                state = object_json(raw) if code == 200 else {}
                if state.get("id") == oid and state.get("status") in ("completed", "cancelled", "failed"):
                    old.terminal_state = state["status"]
                elif code == 404 and old.cancelled:
                    old.terminal_state = "cancelled"
                else:
                    raise BridgeError("previous video job is still active or its state is unconfirmed")
            clip, reference = await asyncio.to_thread(prepare_media, cmd, MAX_VIDEO_INPUT, MAX_VIDEO_REFERENCE)
            graph, document = graph_and_editor(ident, cmd["prompt"])
            output = OUTPUT_NODE
        else:
            graph, output = await asyncio.to_thread(graph_for_job, cmd["graph"], ident)
            document = cmd["editor"]
        validate_editor(document)
        payload = wire({"prompt": graph, "client_id": self.client_id, "prompt_id": ident})
        editor = wire(document)
        if len(editor) > MAX_COMMAND or len(payload) > MAX_COMMAND:
            raise BridgeError("graph exceeds worker limit")
        kind = "video" if video else "image"
        job = Job(workflow_path(document, ident), output, f"{kind}_{output.replace(':', '0')}_", video=video)
        self.jobs[ident] = job
        result["workflow"] = job.workflow
        if video:
            source_name, reference_name = names(ident)
            await self.upload_input(source_name, clip, "video/mp4")
            await self.upload_input(reference_name, reference, "image/jpeg")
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

    async def upload_input(self, name, data, mime):
        form = aiohttp.FormData()
        form.add_field("type", "input")
        form.add_field("image", data, filename=name, content_type=mime)
        code, raw = await self.request("POST", "/upload/image", data=form, limit=32 << 10)
        response = object_json(raw) if code == 200 else {}
        if (response.get("name"), response.get("type"), response.get("subfolder")) != (name, "input", ""):
            raise BridgeError("ComfyUI did not accept the exact job input; no inference submitted")
        query = urlencode({"filename": name, "type": "input"})
        code, saved = await self.request("GET", "/view?" + query, limit=len(data))
        if code != 200 or not hmac.compare_digest(saved, data):
            raise BridgeError("video input readback did not match; no inference submitted")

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
                    and isinstance(name, str) and name.startswith(job.prefix)
                    and (re.fullmatch(re.escape(job.prefix) + r"[0-9]{5,8}_\.mp4", name, re.ASCII) if job.video
                         else ASSET.fullmatch(name))):
                assets.append(name)
        if job.video and len(assets) != 1:
            raise BridgeError("expected one matching MP4 in video job history")
        return assets[:256]

    async def handle(self, cmd):
        op = cmd["op"]
        if op == "ping":
            return {"state": "online"}
        if op == "capabilities":
            snap = await inventory(self.request)
            if self.installer and self.installer.reload_catalog:
                snap["bridge"]["dependency_catalog_reload"] = True
            if self.runtime_models:
                snap["bridge"]["runtime_model_install"] = True
            if self.video_enabled:
                snap["bridge"]["output_formats"].append("mp4")
                snap["bridge"]["video_profiles"] = ["wan-vace-1.3b-short"]
            return {"capabilities": snap}
        if op in DEPS_OPS:
            return self.dependency_command(cmd)
        ident = cmd["id"]
        result = {"id": ident}
        try:
            if op in ("submit", "vace-submit"):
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
                result["state"] = job.terminal_state or ("cancelled" if job.cancelled else "unknown")
                return result
            status = object_json(raw) if code == 200 else {}
            state = status.get("status")
            if status.get("id") != ident or not isinstance(state, str) or state not in STATES:
                raise BridgeError("invalid local job state")
            result["state"] = state
            if job.video and state in ("completed", "failed", "cancelled"):
                job.terminal_state = state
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
                    raise BridgeError("could not download bounded job output")
                checked = await asyncio.to_thread(checked_decode if job.video else clean_png, raw)
                if job.video:
                    result["format"] = "mp4"
                result["data"] = base64.b64encode(checked).decode("ascii")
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
                        base + "/v1/worker", headers={"Authorization": "Bearer " + token, HEADER: SCHEMA, DEPS_HEADER: "1",
                                                       VIDEO_HEADER: "1" if self.video_enabled else "0",
                                                       RUNTIME_MODEL_HEADER: "1" if self.runtime_models else "0"},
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
