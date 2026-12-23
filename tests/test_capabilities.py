import asyncio
import json
import sys
import tempfile
import unittest
from contextlib import suppress
from pathlib import Path

from aiohttp import web

from comfy_bridge.__main__ import invoke, serve_app
from comfy_bridge.common import BridgeError, command_json, session
from comfy_bridge.relay import Relay
from comfy_bridge.worker import Worker
from test_bridge import OPERATOR_TOKEN, WORKER_TOKEN

ROOT = Path(__file__).resolve().parent.parent


class CapabilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_cli_relay_and_worker_read_only(self):
        calls = []
        values = {
            '/system_stats': {'system': {'os': 'darwin', 'comfyui_version': '0.48.0', 'ram_total': 51539607552,
                                         'argv': ['/private/secret'], 'hostname': 'private-host'},
                              'devices': [{'type': 'mps', 'name': '/private/machine', 'vram_total': 41231686041}]},
            '/object_info': {'LTXVImgToVideo': {'category': 'conditioning/video_models', 'output': ['LATENT'],
                                              'input': {'secret': 'private-node-config'}},
                             'SaveVideo': {'category': 'video', 'output_node': True},
                             'PartnerVideo': {'category': 'api node/video', 'api_node': True},
                             'KSampler': {'category': 'sampling'}, '/private/not-a-node': {}},
            '/models': ['diffusion_models', 'text_encoders', 'vae', 'not_a_known_category'],
            '/models/diffusion_models': ['LTX 2.5.safetensors', 'subdir/flux.safetensors',
                                         '/private/config.json', 'https://other.invalid/private.safetensors'],
            '/models/text_encoders': [],
        }

        async def route(req):
            calls.append((req.method, req.path_qs))
            if req.method != 'GET' or req.path_qs not in values:
                raise web.HTTPNotFound(text='private error')
            return web.json_response(values[req.path_qs])

        app = web.Application()
        app.router.add_route('*', '/{tail:.*}', route)
        relay = Relay(OPERATOR_TOKEN, WORKER_TOKEN)
        async with session() as http, serve_app(app) as local, serve_app(relay.app) as base:
            worker = Worker(local, http)
            run = asyncio.create_task(worker.serve(base, WORKER_TOKEN, monitor_progress=False))
            try:
                async with asyncio.timeout(2):
                    while not (relay.peer and relay.peer.ready):
                        await asyncio.sleep(.01)
                with tempfile.TemporaryDirectory() as tmp:
                    token = Path(tmp) / 'operator.token'
                    token.write_text(OPERATOR_TOKEN)
                    proc = await asyncio.create_subprocess_exec(
                        sys.executable, '-m', 'comfy_bridge', 'ctl', '--relay', base,
                        '--token-file', str(token), '--op', 'capabilities', cwd=ROOT,
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    )
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), 8)
                    self.assertEqual(proc.returncode, 0, stderr)
                cap = json.loads(stdout)['capabilities']
                self.assertEqual(cap['system']['os'], 'darwin')
                self.assertEqual(cap['devices'][0]['type'], 'mps')
                self.assertEqual(cap['models']['diffusion_models'], ['flux.safetensors', 'LTX 2.5.safetensors'])
                self.assertEqual(cap['models']['text_encoders'], [])
                self.assertNotIn('vae', cap['models'])
                self.assertEqual(cap['unavailable'], ['/models/vae'])
                self.assertEqual(cap['nodes']['video_candidates'], ['LTXVImgToVideo', 'SaveVideo'])
                self.assertEqual(cap['nodes']['external_api'], ['PartnerVideo'])
                self.assertIn('KSampler', cap['nodes']['registered'])
                self.assertNotIn('SaveVideo', cap['bridge']['allowed_nodes'])
                self.assertEqual(cap['bridge']['output_formats'], ['png'])
                for secret in (b'/private/', b'private-host', b'private-node-config', b'subdir/', b'other.invalid'):
                    self.assertNotIn(secret, stdout)
                self.assertEqual(sorted(calls), sorted(('GET', p) for p in [
                    '/system_stats', '/object_info', '/models', '/models/vae', '/models/diffusion_models', '/models/text_encoders']))
                self.assertEqual(worker.jobs, {})
                calls.clear()
                inspect = await asyncio.create_subprocess_exec(
                    sys.executable, '-m', 'comfy_bridge', 'inspect', '--comfy', local, cwd=ROOT,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(inspect.communicate(), 8)
                self.assertEqual(inspect.returncode, 0, stderr)
                self.assertEqual(json.loads(stdout)['capabilities'], cap)
                self.assertTrue(all(method == 'GET' for method, _ in calls))
            finally:
                run.cancel()
                with suppress(asyncio.CancelledError):
                    await run

    async def test_legacy_worker_is_not_sent_new_command(self):
        relay = Relay(OPERATOR_TOKEN, WORKER_TOKEN)
        async with session() as http, serve_app(relay.app) as base:
            headers = {'Authorization': 'Bearer ' + WORKER_TOKEN}
            async with http.ws_connect(base + '/v1/worker', headers=headers) as ws:
                with self.assertRaisesRegex(BridgeError, 'HTTP 401'):
                    await invoke(http, base, WORKER_TOKEN, {'op': 'capabilities'})
                r = await invoke(http, base, OPERATOR_TOKEN, {'op': 'capabilities'})
                self.assertIn('update', r['error'])
                check = asyncio.create_task(invoke(http, base, OPERATOR_TOKEN, {'op': 'ping'}))
                self.assertEqual(await ws.receive_json(timeout=2), {'op': 'ping'})
                await ws.send_json({'state': 'online'})
                self.assertEqual(await check, {'state': 'online'})

    def test_inventory_accepts_no_arbitrary_arguments(self):
        self.assertEqual(command_json('{"op":"capabilities"}'), {'op': 'capabilities'})
        for extra in ('"url":"http://other"', '"path":"/userdata/"', '"method":"POST"', '"id":"anything"'):
            with self.assertRaisesRegex(BridgeError, 'unexpected command field'):
                command_json('{"op":"capabilities",' + extra + '}')
