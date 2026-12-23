import asyncio
import base64
import io
import json
import unittest
from copy import deepcopy

from aiohttp import WSServerHandshakeError, web
from PIL import Image, PngImagePlugin

from comfy_bridge.__main__ import invoke, serve_app
from comfy_bridge.common import BridgeError, WORKFLOW_TITLE, graph_for_job, origin, session, workflow_path
from comfy_bridge.relay import Relay
from comfy_bridge.worker import Worker


# Synthetic credentials and IDs; all requests in this suite stay on loopback.
OPERATOR_TOKEN = "a" * 64
WORKER_TOKEN = "b" * 64
JOB = "11111111-1111-4111-8111-111111111111"
OTHER_JOB = "22222222-2222-4222-8222-222222222222"
EDITOR = {"nodes": [{"id": 1}], "links": []}
ASSET = "image_2_00001_.png"
IO_TIMEOUT = 3


def workflow(job):
    return f"workflows/Remote/{job}.json"


def graph():
    return {
        "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "original"}},
    }


def submit(job=JOB, **fields):
    return {"op": "submit", "id": job, "graph": graph(), "editor": EDITOR} | fields


class ProtocolTests(unittest.TestCase):
    def test_title_cannot_move_workflow_outside_remote_folder(self):
        info = {"extra": {WORKFLOW_TITLE: "../Каталог/%2f:👋"}}
        self.assertEqual(workflow_path(info, JOB), "workflows/Remote/Каталог 2f — 11111111.json")
        self.assertEqual(workflow_path({"extra": {WORKFLOW_TITLE: "../"}}, JOB), workflow(JOB))
        long_title = workflow_path({"extra": {WORKFLOW_TITLE: "Я" * 256}}, JOB)
        self.assertLessEqual(len(long_title.rsplit("/", 1)[-1].encode()), 140)

    def test_graph_rewrites_only_save_prefix_without_mutating_input(self):
        source = graph()
        original = deepcopy(source)
        expected = deepcopy(source)
        expected["2"]["inputs"]["filename_prefix"] = f"remote/{JOB}/image_2"
        rewritten, save_id = graph_for_job(source, JOB)
        self.assertEqual(save_id, "2")
        self.assertEqual(rewritten, expected)
        self.assertEqual(source, original)

    def test_invalid_graphs(self):
        outside_allowlist = graph()
        outside_allowlist["1"]["class_type"] = "UnreviewedNode"
        out_of_bounds = graph()
        out_of_bounds["1"]["inputs"]["width"] = 2049
        bool_dimension = graph()
        bool_dimension["1"]["inputs"]["width"] = True
        two_outputs = graph()
        two_outputs["3"] = deepcopy(two_outputs["2"])
        for bad in ({}, EDITOR, outside_allowlist, out_of_bounds, bool_dimension, two_outputs):
            with self.subTest(graph=bad), self.assertRaises(BridgeError):
                graph_for_job(bad, JOB)
        with self.assertRaises(BridgeError):
            graph_for_job(graph(), "not-a-uuid")

    def test_origin_requires_loopback_for_local_comfy(self):
        self.assertEqual(origin("http://127.0.0.1:8188", local_only=True), "http://127.0.0.1:8188")
        self.assertEqual(origin("https://example.invalid"), "https://example.invalid")
        with self.assertRaises(BridgeError):
            origin("https://example.invalid", local_only=True)
        for url in ("http://example.invalid", "http://localhost:8188", "http://127.0.0.1:8188/suffix"):
            with self.subTest(url=url), self.assertRaises(BridgeError):
                origin(url)


class ComfyFixture:
    def __init__(self):
        self.app = web.Application()
        self.app.add_routes([
            web.post("/userdata/{file}", self.save_editor),
            web.get("/userdata/{file}", self.read_editor),
            web.post("/prompt", self.prompt),
            web.get("/api/jobs/{id}", self.job_state),
            web.post("/api/jobs/{id}/cancel", self.cancel),
            web.get("/history/{id}", self.history),
            web.get("/view", self.view),
            web.get("/ws", self.websocket),
            web.route("*", "/{path:.*}", self.unexpected),
        ])
        self.editors = {}
        self.states = {}
        self.calls = []
        self.unexpected_routes = []
        self.prompts = []
        self.downloads = []
        self.bad_readback = False
        self.cancel_available = True
        self.prompt_committed = asyncio.Event()
        self.release_receipt = asyncio.Event()
        self.release_receipt.set()
        self.progress_ready = asyncio.Event()
        self.progress_ws = None
        self.progress_client_id = None
        png = io.BytesIO()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("workflow", "fixture metadata must not leave the worker")
        Image.new("RGB", (2, 2), (255, 0, 0)).save(png, "PNG", pnginfo=metadata)
        self.png = png.getvalue()

    async def save_editor(self, request):
        name = request.match_info["file"]
        self.calls.append(("save", name))
        if request.query.get("overwrite") != "false":
            return web.Response(status=400)
        if name in self.editors:
            return web.Response(status=409)
        self.editors[name] = await request.read()
        return web.json_response(name)

    async def read_editor(self, request):
        name = request.match_info["file"]
        self.calls.append(("read", name))
        if name not in self.editors:
            return web.Response(status=404)
        # Valid editor JSON, but not a byte-for-byte match for the upload.
        body = b" " + self.editors[name] if self.bad_readback else self.editors[name]
        return web.Response(body=body, content_type="application/json")

    async def prompt(self, request):
        payload = await request.json()
        job = payload["prompt_id"]
        self.calls.append(("prompt", job))
        self.prompts.append(payload)
        self.states[job] = "in_progress"
        self.prompt_committed.set()
        await self.release_receipt.wait()
        return web.json_response({"prompt_id": job})

    async def job_state(self, request):
        job = request.match_info["id"]
        self.calls.append(("status", job))
        if job not in self.states:
            return web.Response(status=404)
        return web.json_response({"id": job, "status": self.states[job]})

    async def cancel(self, request):
        job = request.match_info["id"]
        self.calls.append(("cancel", job))
        if not self.cancel_available or job not in self.states:
            return web.Response(status=404)
        self.states[job] = "cancelled"
        return web.json_response({"cancelled": True})

    async def history(self, request):
        job = request.match_info["id"]
        folder = f"remote/{job}"
        self.calls.append(("history", job))
        return web.json_response({job: {"outputs": {
            "2": {"images": [
                {"filename": ASSET, "subfolder": folder, "type": "output"},
                {"filename": "image_2_00002_.png", "subfolder": "other-folder", "type": "output"},
                {"filename": "image_2_00003_.png", "subfolder": folder, "type": "temp"},
                {"filename": "image_3_00004_.png", "subfolder": folder, "type": "output"},
            ]},
            "3": {"images": [
                {"filename": "image_2_00005_.png", "subfolder": folder, "type": "output"},
            ]},
        }}})

    async def view(self, request):
        query = dict(request.query)
        self.downloads.append(query)
        return web.Response(body=self.png, content_type="image/png")

    async def websocket(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.progress_ws = ws
        self.progress_client_id = request.query.get("clientId")
        self.progress_ready.set()
        async for _ in ws:
            pass
        return ws

    async def unexpected(self, request):
        self.unexpected_routes.append((request.method, request.path))
        return web.Response(status=404)


class BridgeIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.comfy = ComfyFixture()
        self.worker_transports = []
        self.relay = Relay(OPERATOR_TOKEN, WORKER_TOKEN, timeout=2)

        @web.middleware
        async def watch_worker_transport(request, handler):
            if request.path == "/v1/worker" and request.headers.get("Authorization") == f"Bearer {WORKER_TOKEN}":
                self.worker_transports.append(request.transport)
            return await handler(request)

        self.relay.app.middlewares.append(watch_worker_transport)
        self.comfy_base = await self.enterAsyncContext(serve_app(self.comfy.app))
        self.relay_base = await self.enterAsyncContext(serve_app(self.relay.app))
        self.http = await self.enterAsyncContext(session())
        self.addCleanup(self.check_upstream_routes)

    def check_upstream_routes(self):
        self.assertEqual(self.comfy.unexpected_routes, [])

    async def cmd(self, op, **fields):
        async with asyncio.timeout(IO_TIMEOUT):
            return await invoke(self.http, self.relay_base, OPERATOR_TOKEN, {"op": op} | fields)

    async def until_peer(self, excluding=None):
        async with asyncio.timeout(5):
            while True:
                self.assertFalse(self.worker_task.done(), "worker exited before the relay handshake")
                peer = self.relay.peer
                if peer is not None and peer is not excluding and not peer.ws.closed:
                    return peer
                await asyncio.sleep(0.01)

    async def start_worker(self):
        self.worker = Worker(self.comfy_base, self.http)
        self.worker_task = asyncio.create_task(self.worker.serve(self.relay_base, WORKER_TOKEN))
        self.addAsyncCleanup(self.stop_worker)
        await self.until_peer()
        self.assertEqual(await self.cmd("ping"), {"state": "online"})

    async def stop_worker(self):
        self.comfy.release_receipt.set()
        self.worker_task.cancel()
        async with asyncio.timeout(IO_TIMEOUT):
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass

    async def test_token_roles(self):
        async with asyncio.timeout(IO_TIMEOUT):
            async with self.http.post(
                self.relay_base + "/v1/commands",
                headers={"Authorization": f"Bearer {WORKER_TOKEN}"},
                json={"op": "ping"},
            ) as response:
                self.assertEqual(response.status, 401)
            with self.assertRaises(BridgeError):
                await invoke(self.http, self.relay_base, WORKER_TOKEN, {"op": "ping"})
            with self.assertRaises(WSServerHandshakeError) as rejected:
                async with self.http.ws_connect(
                    self.relay_base + "/v1/worker",
                    headers={"Authorization": f"Bearer {OPERATOR_TOKEN}"},
                ):
                    self.fail("operator token accepted as a worker")
            self.assertEqual(rejected.exception.status, 401)
        self.assertIsNone(self.relay.peer)
        await self.start_worker()

    async def test_invalid_graph_never_touches_comfy_job_routes(self):
        await self.start_worker()
        bad = graph()
        bad["1"]["inputs"]["batch_size"] = 2
        result = await self.cmd(**submit(graph=bad))
        self.assertEqual(result.get("id"), JOB)
        self.assertTrue(result.get("error"), result)
        self.assertEqual(self.comfy.calls, [])
        self.assertNotIn(JOB, self.worker.jobs)

    async def test_byte_mismatched_editor_readback_prevents_submit(self):
        await self.start_worker()
        self.comfy.bad_readback = True
        result = await self.cmd(**submit())
        self.assertTrue(result.get("error"), result)
        self.assertEqual(self.comfy.calls, [("save", workflow(JOB)), ("read", workflow(JOB))])
        self.assertEqual(self.comfy.prompts, [])
        self.assertEqual(self.comfy.states, {})
        self.assertTrue((await self.cmd(**submit())).get("error"))
        self.assertEqual(len(self.comfy.calls), 2)

    async def test_named_editor_readback_stays_separate_from_job_output(self):
        await self.start_worker()
        document = EDITOR | {"extra": {WORKFLOW_TITLE: "FLUX 3 — Гидрокостюм — Взгляд в камеру"}}
        expected = "workflows/Remote/FLUX 3 — Гидрокостюм — Взгляд в камеру — 11111111.json"
        self.assertEqual(await self.cmd(**submit(editor=document)), {
            "id": JOB, "state": "pending", "workflow": expected,
        })
        self.assertEqual(self.comfy.calls[:3], [("save", expected), ("read", expected), ("prompt", JOB)])
        self.assertEqual(json.loads(self.comfy.editors[expected]), document)
        self.assertEqual(self.comfy.prompts[0]["prompt"]["2"]["inputs"]["filename_prefix"], f"remote/{JOB}/image_2")

    async def test_submit_progress_duplicate_and_confined_png(self):
        await self.start_worker()
        await asyncio.wait_for(self.comfy.progress_ready.wait(), IO_TIMEOUT)
        self.assertEqual(self.comfy.progress_client_id, self.worker.client_id)
        self.assertEqual(await self.cmd(**submit()), {
            "id": JOB, "state": "pending", "workflow": workflow(JOB),
        })
        self.assertEqual(self.comfy.calls, [("save", workflow(JOB)), ("read", workflow(JOB)), ("prompt", JOB)])
        self.assertEqual(json.loads(self.comfy.editors[workflow(JOB)]), EDITOR)
        prompt = self.comfy.prompts[0]
        self.assertEqual(prompt["client_id"], self.worker.client_id)
        self.assertEqual(prompt["prompt"]["2"]["inputs"]["filename_prefix"], f"remote/{JOB}/image_2")

        progress = {"node": "1", "value": 3, "max": 16}
        async with asyncio.timeout(IO_TIMEOUT):
            await self.comfy.progress_ws.send_json({"type": "progress", "data": {"prompt_id": JOB} | progress})
            while True:
                result = await self.cmd("status", id=JOB)
                self.assertEqual(result.get("state"), "in_progress", result)
                if "progress" in result:
                    self.assertEqual(result["progress"], progress)
                    break
                await asyncio.sleep(0.01)

        self.assertTrue((await self.cmd(**submit())).get("error"))
        self.assertTrue((await self.cmd("asset", id=JOB)).get("error"))
        self.assertEqual(self.comfy.downloads, [])
        self.comfy.states[JOB] = "completed"
        self.assertEqual(await self.cmd("status", id=JOB), {
            "id": JOB, "state": "completed", "workflow": workflow(JOB), "assets": [ASSET],
        })
        self.assertTrue((await self.cmd("asset", id=JOB, asset=1)).get("error"))
        self.assertEqual(self.comfy.downloads, [])
        result = await self.cmd("asset", id=JOB)
        self.assertFalse(result.get("error"), result)
        with Image.open(io.BytesIO(base64.b64decode(result["data"], validate=True))) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.size, (2, 2))
            self.assertEqual(image.convert("RGB").getpixel((0, 0)), (255, 0, 0))
            self.assertNotIn("workflow", image.info)
        self.assertEqual(self.comfy.downloads, [{"filename": ASSET, "subfolder": f"remote/{JOB}", "type": "output"}])
        self.assertEqual(len(self.comfy.prompts), 1)

    async def test_cancel_only_owned_job_and_no_global_fallback(self):
        await self.start_worker()
        self.comfy.states[OTHER_JOB] = "in_progress"  # Local, not submitted through the bridge.
        self.assertEqual((await self.cmd(**submit())).get("state"), "pending")
        self.assertTrue((await self.cmd("cancel", id=OTHER_JOB)).get("error"))
        self.assertNotIn(("cancel", OTHER_JOB), self.comfy.calls)
        self.comfy.cancel_available = False
        self.assertTrue((await self.cmd("cancel", id=JOB)).get("error"))
        self.assertEqual(self.comfy.states[JOB], "in_progress")
        self.comfy.cancel_available = True
        self.assertEqual(await self.cmd("cancel", id=JOB), {
            "id": JOB, "state": "cancelled", "workflow": workflow(JOB), "cancel_requested": True,
        })
        self.assertEqual(self.comfy.states[OTHER_JOB], "in_progress")
        self.assertEqual([call for call in self.comfy.calls if call[0] == "cancel"], [("cancel", JOB)] * 2)

    async def test_disconnect_after_prompt_commit_reconnects_without_replay(self):
        await self.start_worker()
        old_peer = self.relay.peer
        self.assertEqual(len(self.worker_transports), 1)
        self.comfy.release_receipt.clear()
        pending = asyncio.create_task(self.cmd(**submit()))
        try:
            await asyncio.wait_for(self.comfy.prompt_committed.wait(), IO_TIMEOUT)
            # Drop the relay link only after Comfy has accepted the job, while
            # withholding its receipt so the operator cannot see success.
            self.worker_transports[0].abort()
            with self.assertRaises(BridgeError):
                await pending
        finally:
            self.comfy.release_receipt.set()
            if not pending.done():
                pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)

        await self.until_peer(excluding=old_peer)
        self.assertEqual((await self.cmd("status", id=JOB)).get("state"), "in_progress")
        self.assertTrue((await self.cmd(**submit())).get("error"))
        self.assertEqual([payload["prompt_id"] for payload in self.comfy.prompts], [JOB])
        self.assertEqual([call for call in self.comfy.calls if call[0] == "save"], [("save", workflow(JOB))])


if __name__ == "__main__":
    unittest.main()
