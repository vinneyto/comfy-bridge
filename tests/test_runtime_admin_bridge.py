import asyncio
import contextlib
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from comfy_bridge.__main__ import invoke, parser, run, serve_app
from comfy_bridge.common import session
from comfy_bridge.dependencies import Installer
from comfy_bridge.relay import Relay
from comfy_bridge.worker import Worker
from test_dependencies import archive, catalog_entry
from test_runtime_dependencies import safetensors


@contextlib.asynccontextmanager
async def connected(http, worker):
    relay = Relay('a' * 64, 'b' * 64)
    async with serve_app(relay.app) as base:
        task = asyncio.create_task(worker.serve(base, 'b' * 64, monitor_progress=False))
        try:
            async with asyncio.timeout(3):
                while relay.peer is None or not relay.peer.ready:
                    if task.done():
                        task.result()
                    await asyncio.sleep(.01)
            yield base
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


class RuntimeDependenciesBridge(unittest.IsolatedAsyncioTestCase):
    async def test_hot_snapshot_is_pinned_before_task_and_models_use_exact_receipt(self):
        with TemporaryDirectory() as work, contextlib.redirect_stdout(StringIO()) as stdout:
            root = Path(work)
            catalog, models, nodes = (root / part for part in ('catalog.json', 'models', 'nodes'))
            models.mkdir()
            nodes.mkdir()
            token = root / 'token'
            token.write_text('a' * 64)
            blob = archive([('release/__init__.py', b'raise RuntimeError("never executed")')])
            catalog.write_text(json.dumps({'owner-zip': catalog_entry('node', blob)}))
            installer = Installer(catalog, models, nodes, reload_catalog=True, allow_runtime_models=True)
            release = asyncio.Event()
            model = safetensors()

            async def download(_http, item, stream, progress):
                await release.wait()
                data = blob if item.kind == 'node' else model
                stream.write(data)
                progress('downloading', len(data))

            installer.download = download
            async with session() as http:
                worker = Worker('http://127.0.0.1:8188', http, installer=installer)
                async with connected(http, worker) as base:
                    async def call(op, **fields):
                        return await invoke(http, base, 'a' * 64, dict(op=op, **fields))

                    ident = str(uuid4())
                    result = await call('deps-install', id=ident, package='owner-zip')
                    self.assertEqual((result['id'], result['progress']['max']), (ident, len(blob)))
                    replacement = root / 'next.json'
                    replacement.write_text('{}')
                    replacement.replace(catalog)
                    self.assertEqual((await call('deps-list'))['packages'], [])
                    release.set()
                    await worker.finish_dependencies()
                    result = await call('deps-status', id=ident)
                    self.assertEqual((result['id'], result['outcome'], result['progress']['max']),
                                     (ident, 'restart_required', len(blob)))
                    self.assertIn(b'never executed', (nodes / 'test-nodes/__init__.py').read_bytes())

                    spec = catalog_entry('model', model)
                    descriptor = root / 'model.json'
                    descriptor.write_text(json.dumps(spec))
                    ident = str(uuid4())
                    args = parser().parse_args(['ctl', '--relay', base, '--token-file', str(token),
                            '--op', 'deps-install-model', '--id', ident, '--model-descriptor', str(descriptor)])
                    await run(args)
                    self.assertEqual(json.loads(stdout.getvalue())['id'], ident)
                    await worker.finish_dependencies()
                    result = await call('deps-status', id=ident)
                    self.assertEqual((result['id'], result['package'], result['outcome']),
                                     (ident, 'weights.safetensors', 'installed'))
                    self.assertEqual(result['progress']['max'], len(model))
                    self.assertEqual((models / 'loras/weights.safetensors').read_bytes(), model)
                    self.assertIn('different', (await call('deps-install-model', id=ident,
                                  model=spec | {'size': len(model) + 1}))['error'])
                    for bad in (catalog_entry('node', blob), spec | {'root': str(root)}):
                        receipt = await call('deps-install-model', id=str(uuid4()), model=bad)
                        self.assertIn('error', receipt)
                    self.assertEqual(len(worker.dependency_jobs), 2)

    async def test_optional_commands_are_not_delivered_to_older_workers(self):
        relay = Relay('a' * 64, 'b' * 64)
        async with session() as http, serve_app(relay.app) as base:
            async with http.ws_connect(base + '/v1/worker', headers={
                'Authorization': 'Bearer ' + 'b' * 64, 'X-Comfy-Bridge-Dependencies': '1',
            }) as ws:
                command = dict(op='deps-install-model', id=str(uuid4()), model=catalog_entry('model', b'a'))
                receipt = await invoke(http, base, 'a' * 64, command)
                self.assertEqual(receipt['id'], command['id'])
                self.assertIn('error', receipt)
                # The next frame is ping, never one of the unsupported commands.
                task = asyncio.create_task(invoke(http, base, 'a' * 64, {'op': 'ping'}))
                self.assertEqual(await ws.receive_json(timeout=1), {'op': 'ping'})
                await ws.send_json({'state': 'online'})
                self.assertEqual(await task, {'state': 'online'})
