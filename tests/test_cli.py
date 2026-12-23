import asyncio
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import suppress
from pathlib import Path

from aiohttp import web
from PIL import Image

from comfy_bridge.__main__ import invoke, serve_app
from comfy_bridge.common import BridgeError, session
from comfy_bridge.relay import Relay
from test_bridge import ComfyFixture, OPERATOR_TOKEN, WORKER_TOKEN

ROOT = Path(__file__).resolve().parent.parent


class CliTests(unittest.IsolatedAsyncioTestCase):
    async def test_smoke_entrypoint(self):
        class SmokeFixture(ComfyFixture):
            async def unexpected(self, request):
                if request.method == "GET" and request.path == "/system_stats":
                    return web.json_response({"system": {}})
                return await super().unexpected(request)

        fixture = SmokeFixture()
        with tempfile.TemporaryDirectory() as workdir:
            out = Path(workdir) / "result.png"
            async with serve_app(fixture.app) as base:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "comfy_bridge", "smoke", "--comfy", base,
                    "--out", str(out), "--wait", "6", cwd=ROOT,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                try:
                    await asyncio.wait_for(fixture.prompt_committed.wait(), 4)
                    ident = fixture.prompts[0]["prompt_id"]
                    fixture.states[ident] = "completed"
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), 5)
                    self.assertEqual(proc.returncode, 0, (stdout, stderr))
                finally:
                    if proc.returncode is None:
                        proc.kill()
                        await proc.communicate()
                events = [json.loads(line) for line in stdout.splitlines()]
                self.assertEqual([e["state"] for e in events], ["pending", "completed"])
                self.assertEqual(events[-1]["saved_to"], str(out))
                self.assertIn(f"workflows/Remote/Проверка Comfy Bridge — {ident[:8]}.json", fixture.editors)
                self.assertEqual(len(fixture.prompts), 1)
                self.assertEqual(len(fixture.downloads), 1)
                with Image.open(out) as image:
                    self.assertEqual(image.size, (2, 2))  # Fixture pixels, not a real ComfyUI rendering.
                    self.assertEqual(image.format, "PNG")
                    self.assertNotIn("workflow", image.info)

    def test_init_creates_private_distinct_tokens(self):
        with tempfile.TemporaryDirectory() as workdir:
            location = Path(workdir) / "tokens"
            args = [sys.executable, "-m", "comfy_bridge", "init", "--dir", str(location)]
            subprocess.run(args, cwd=ROOT, timeout=5, capture_output=True, check=True)
            self.assertEqual(stat.S_IMODE(location.stat().st_mode), 0o700)
            operator, worker = location / "operator.token", location / "worker.token"
            for token in (operator, worker):
                self.assertEqual(stat.S_IMODE(token.stat().st_mode), 0o600)
                self.assertRegex(token.read_text(), r"^[0-9a-f]{64}\n$")
            saved = operator.read_bytes()
            self.assertNotEqual(saved, worker.read_bytes())
            second = subprocess.run(args, cwd=ROOT, timeout=5, capture_output=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(operator.read_bytes(), saved)

    async def test_timeout_fences_peer_before_next_command(self):
        relay = Relay(OPERATOR_TOKEN, WORKER_TOKEN, timeout=.2)
        async with session() as http, serve_app(relay.app) as base:
            headers = {"Authorization": "Bearer " + WORKER_TOKEN}
            async with http.ws_connect(base + "/v1/worker", headers=headers) as old:
                call = asyncio.create_task(invoke(http, base, OPERATOR_TOKEN, {"op": "ping"}))
                msg = await old.receive_json(timeout=2)
                self.assertEqual(msg, {"op": "ping"})
                # Let the old peer's close handshake finish, not its command.
                await old.receive(timeout=2)
                with self.assertRaisesRegex(BridgeError, "HTTP 504"):
                    await asyncio.wait_for(call, 2)
            async with http.ws_connect(base + "/v1/worker", headers=headers) as new:
                call = asyncio.create_task(invoke(http, base, OPERATOR_TOKEN, {"op": "ping"}))
                try:
                    self.assertEqual(await new.receive_json(timeout=2), {"op": "ping"})
                    await new.send_json({"state": "online"})
                    self.assertEqual(await asyncio.wait_for(call, 2), {"state": "online"})
                finally:
                    if not call.done():
                        call.cancel()
                        with suppress(asyncio.CancelledError):
                            await call
