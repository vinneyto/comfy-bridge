import asyncio
import hashlib
import io
import json
import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import aiohttp
from aiohttp import web
from yarl import URL

from comfy_bridge.__main__ import invoke, serve_app
from comfy_bridge.common import BridgeError, command_json, session, wire
from comfy_bridge.relay import Relay
from comfy_bridge.worker import Worker

MODEL_URL = 'https://huggingface.co/example/models/resolve/' + 'a' * 40 + '/weights.safetensors'
NODE_URL = 'https://codeload.github.com/example/nodes/zip/' + 'b' * 40


def catalog_entry(kind, data, **changes):
    fields = dict(kind=kind, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    if kind == 'model':
        fields.update(url=MODEL_URL, folder='loras', name='weights.safetensors')
    else:
        fields.update(url=NODE_URL, name='test-nodes')
    return fields | changes


def archive(entries):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name, value in entries:
            z.writestr(name, value)
    return buf.getvalue()


class DependencyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models = self.root / 'models'
        self.nodes = self.root / 'custom_nodes'
        self.models.mkdir()
        self.nodes.mkdir()

    def installer(self, items):
        from comfy_bridge.dependencies import Installer
        path = self.root / 'catalog.json'
        path.write_text(json.dumps(items))
        return Installer(path, self.models, self.nodes)

    def test_pinned_vace_14b_catalog_fits_model_limit(self):
        from comfy_bridge.dependencies import MAX_MODEL, entry

        catalog = Path(__file__).resolve().parents[1] / 'examples/wan-vace-14b-dependencies.json'
        items = json.loads(catalog.read_text())
        self.assertEqual(list(items), ['wan-vace-14b'])
        spec = items['wan-vace-14b']
        self.assertEqual(entry(spec).size, 34_675_323_640)
        self.assertEqual(entry(spec).folder, 'diffusion_models')
        with self.assertRaisesRegex(BridgeError, 'size'):
            entry(spec | {'size': MAX_MODEL + 1})
        with self.assertRaisesRegex(BridgeError, 'size'):
            entry(catalog_entry('node', b'', size=spec['size']))

    async def perform(self, installer, package, data):
        # Exercise the real staging/validation/publish code, substituting only the source
        # transport. Production URL/redirect policy has separate tests.
        async def content(_http, item, stream, _progress):
            stream.write(data)
        installer.download = content
        return await installer.install(None, package)

    async def test_result_bytes_and_existing_file(self):
        blob = b'fixture weight bytes'
        installer = self.installer({'test': catalog_entry('model', blob)})
        self.assertEqual(await self.perform(installer, 'test', blob), 'installed')
        target = self.models / 'loras/weights.safetensors'
        self.assertEqual(target.read_bytes(), blob)
        self.assertEqual(await self.perform(installer, 'test', b'not consumed'), 'present')
        target.write_bytes(b'old local file')
        with self.assertRaisesRegex(BridgeError, 'existing'):
            await self.perform(installer, 'test', blob)
        self.assertEqual(target.read_bytes(), b'old local file')

    async def test_hash_failure_and_category_symlink_leave_no_output(self):
        installer = self.installer({'test': catalog_entry('model', b'a')})
        with self.assertRaisesRegex(BridgeError, 'checksum'):
            await self.perform(installer, 'test', b'b')
        self.assertEqual(list((self.models / 'loras').iterdir()), [])
        (self.models / 'loras').rmdir()
        (self.models / 'loras').symlink_to(self.nodes, target_is_directory=True)
        with self.assertRaises(BridgeError):
            await self.perform(installer, 'test', b'a')
        self.assertEqual(list(self.nodes.iterdir()), [])

    async def test_zip_installed_but_no_code_or_hooks_run(self):
        code = b'raise RuntimeError("import should not run during install")'
        blob = archive([('release/__init__.py', code), ('release/web/client.js', b'// plugin')])
        installer = self.installer({'test': catalog_entry('node', blob)})
        self.assertEqual(await self.perform(installer, 'test', blob), 'restart_required')
        self.assertEqual((self.nodes / 'test-nodes/__init__.py').read_bytes(), code)
        self.assertEqual((self.nodes / 'test-nodes/web/client.js').read_bytes(), b'// plugin')
        with self.assertRaisesRegex(BridgeError, 'existing'):
            await self.perform(installer, 'test', blob)

    async def test_bad_node_archives_leave_custom_nodes_untouched(self):
        sym = zipfile.ZipInfo('release/link')
        sym.create_system = 3
        sym.external_attr = (stat.S_IFLNK | 0o777) << 16
        for path in ('release/../outside.py', '/etc/test.py', 'release/a\\b.py', 'release/.git/config',
                     'release/requirements.txt', sym, 'other/file.py', 'release/A.py'):
            with self.subTest(path=path):
                blob = archive([('release/__init__.py', b''), ('release/a.py', b''), (path, b'test')])
                installer = self.installer({'test': catalog_entry('node', blob)})
                with self.assertRaises(BridgeError):
                    await self.perform(installer, 'test', blob)
                self.assertEqual(list(self.nodes.iterdir()), [])

    def test_bad_catalog_and_redirect_are_denied(self):
        from comfy_bridge.dependencies import safe_url
        for changes in ({'url': MODEL_URL.replace('a'*40, 'main')}, {'url': 'https://evil.example/x'},
                        {'folder': '../x'}, {'name': '../../x.safetensors'}, {'sha256': 'x'},
                        {'name': 'nested/x.safetensors'}, {'size': True}):
            with self.subTest(changes=changes), self.assertRaises(BridgeError):
                self.installer({'test': catalog_entry('model', b'a', **changes)})
        for url in ('http://huggingface.co/test', 'https://127.0.0.1/x',
                    'https://huggingface.co@elsewhere.example/x', 'https://evil.hf.co/x',
                    'https://us.aws.cdn.hf.co.evil.example/x', 'https://codeload.github.com:444/x'):
            with self.subTest(url=url), self.assertRaises(BridgeError):
                safe_url(url, 'model')
        self.assertEqual(safe_url('https://us.aws.cdn.hf.co/large?sig=x', 'model').host, 'us.aws.cdn.hf.co')
        with self.assertRaises(BridgeError):
            safe_url('https://objects.githubusercontent.com/hi', 'model')

    def test_wire_carries_only_catalog_id(self):
        cmd = dict(op='deps-install', id=str(uuid4()), package='test')
        self.assertEqual(command_json(wire(cmd)), cmd)
        for extra in ({'url': MODEL_URL}, {'package': '../x'}, {'package': ['test']}, {'path': '/tmp'}):
            with self.assertRaises(BridgeError):
                command_json(wire(cmd | extra))

    async def test_real_transport_keeps_download_outside_round_trip(self):
        data = b'verified blob'
        installer = self.installer({'test': catalog_entry('model', data)})
        sent, middle, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        calls = []
        async def payload(request):
            calls.append(request.path)
            response = web.StreamResponse(headers={'Content-Length': str(len(data))})
            await response.prepare(request)
            await response.write(data[:4])
            sent.set()
            await middle.wait()
            await response.write(data[4:8])
            await release.wait()
            await response.write(data[8:])
            await response.write_eof()
            return response
        app = web.Application()
        app.router.add_get('/weights', payload)
        op, worker_token = '1'*64, '2'*64
        relay = Relay(op, worker_token)
        async with session() as http, serve_app(relay.app) as base, serve_app(app) as source:
            policy = patch('comfy_bridge.dependencies.safe_url', return_value=URL(source+'/weights'))
            policy.start()
            self.addCleanup(policy.stop)
            worker = Worker('http://127.0.0.1:8188', http, installer=installer)
            serve = asyncio.create_task(worker.serve(base, worker_token, monitor_progress=False))
            watch = None
            try:
                async with asyncio.timeout(3):
                    while not relay.peer or not relay.peer.ready:
                        await asyncio.sleep(.01)
                listing = await invoke(http, base, op, {'op': 'deps-list'})
                self.assertEqual(listing['packages'][0]['id'], 'test')
                self.assertNotIn('url', listing['packages'][0])
                ident = str(uuid4())
                cmd = dict(op='deps-install', id=ident, package='test')
                invalid = await invoke(http, base, op, cmd | {'package': 'unknown'})
                self.assertIn('catalog', invalid['error'])
                receipt = await invoke(http, base, op, cmd)
                self.assertEqual(receipt['state'], 'in_progress')
                await asyncio.wait_for(sent.wait(), 1)
                with self.assertRaises(BridgeError):
                    await invoke(http, base, worker_token, cmd)
                async with asyncio.timeout(2):
                    while True:
                        pending = await invoke(http, base, op, {'op':'deps-status','id':ident})
                        if pending.get('progress', {}).get('value') == 4 or 'progress' not in pending:
                            break
                        await asyncio.sleep(.01)
                self.assertEqual(pending['state'], 'in_progress')
                self.assertEqual(pending.get('progress'), {'value':4, 'max':len(data), 'phase':'downloading'})
                replay = await invoke(http, base, op, cmd)
                self.assertEqual(replay, pending)
                busy = await invoke(http, base, op, cmd | {'id':str(uuid4())})
                self.assertIn('already running', busy['error'])
                token_file = self.root/'operator.token'
                token_file.write_text(op)
                watch = await asyncio.create_subprocess_exec(
                    sys.executable, '-m', 'comfy_bridge', 'ctl', '--token-file', str(token_file),
                    '--relay', base, '--op', 'deps-watch', '--id', ident,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                row = await asyncio.wait_for(watch.stdout.readline(), 3)
                self.assertTrue(row, await watch.stderr.read() if not row else '')
                self.assertEqual(json.loads(row)['progress']['percent'], 30.8)
                middle.set()
                row = await asyncio.wait_for(watch.stdout.readline(), 8)
                intermediate = json.loads(row)['progress']
                self.assertEqual(intermediate['value'], 8)
                self.assertEqual(intermediate['percent'], 61.5)
                self.assertGreater(intermediate['eta_seconds'], 0)
                release.set()
                out, err = await asyncio.wait_for(watch.communicate(), 8)
                self.assertEqual(watch.returncode, 0, err)
                final = json.loads(out.splitlines()[-1])
                self.assertEqual(final['state'], 'completed')
                self.assertEqual(final['outcome'], 'installed')
                self.assertEqual(final['progress']['percent'], 100)
                self.assertEqual(len(calls), 1)
                self.assertEqual((self.models/'loras/weights.safetensors').read_bytes(), data)
            finally:
                middle.set()
                release.set()
                if watch is not None and watch.returncode is None:
                    watch.kill()
                    await watch.communicate()
                await worker.finish_dependencies()
                serve.cancel()
                await asyncio.gather(serve, return_exceptions=True)

    async def test_default_worker_has_no_permission(self):
        async with aiohttp.ClientSession() as http:
            worker = Worker('http://127.0.0.1:8188', http)
            listed = await worker.handle({'op':'deps-list'})
            self.assertFalse(listed['install_enabled'])
            denied = await worker.handle({'op':'deps-install','id':str(uuid4()),'package':'test'})
            self.assertIn('disabled', denied['error'])
            self.assertEqual(list(self.models.iterdir()), [])

    async def test_stream_download_bounds_size_and_follows_only_validated_redirect(self):
        data = b'abcd'
        installer = self.installer({'test': catalog_entry('model', data)})
        paths = []

        async def handler(request):
            paths.append(request.path)
            if request.path == '/start':
                raise web.HTTPFound(location=str(request.url.with_path('/data')))
            over = request.path == '/over'
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(data + (b'e' if over else b''))
            await response.write_eof()
            return response

        app = web.Application()
        app.router.add_get('/{path}', handler)
        async with session() as http, serve_app(app) as base:
            def policy(url, kind):
                self.assertEqual(kind, 'model')
                return URL(base + '/start' if url == MODEL_URL else url)

            with patch('comfy_bridge.dependencies.safe_url', side_effect=policy):
                self.assertEqual(await installer.install(http, 'test'), 'installed')
            self.assertEqual(paths, ['/start', '/data'])
            target = self.models / 'loras/weights.safetensors'
            self.assertEqual(target.read_bytes(), data)
            target.unlink()
            with patch('comfy_bridge.dependencies.safe_url', return_value=URL(base + '/over')):
                with self.assertRaisesRegex(BridgeError, 'pinned size'):
                    await installer.install(http, 'test')
            self.assertFalse(target.exists())
            self.assertEqual(list(target.parent.iterdir()), [])

    async def test_old_worker_stays_connected_and_does_not_receive_install(self):
        op, worker_token = '1'*64, '2'*64
        relay = Relay(op, worker_token)
        async with session() as http, serve_app(relay.app) as base:
            async with http.ws_connect(base+'/v1/worker', headers={'Authorization':'Bearer '+worker_token}) as ws:
                ident = str(uuid4())
                result = await invoke(http, base, op, {'op':'deps-install','id':ident,'package':'test'})
                self.assertEqual(result['id'], ident)
                self.assertIn('update', result['error'])
                pending = asyncio.create_task(invoke(http, base, op, {'op':'ping'}))
                self.assertEqual(await ws.receive_json(timeout=1), {'op':'ping'})
                await ws.send_json({'state':'online'})
                self.assertEqual(await pending, {'state':'online'})

    async def test_relocated_models_root_aborts_and_cleans_staging(self):
        blob = b'weight data'
        installer = self.installer({'test': catalog_entry('model', blob)})
        previous = self.root / 'old-models'

        async def download(_http, item, stream, _progress):
            self.models.rename(previous)
            (self.models / 'loras').mkdir(parents=True)
            stream.write(blob)

        installer.download = download
        with self.assertRaisesRegex(BridgeError, 'directory changed'):
            await installer.install(None, 'test')
        self.assertEqual(list((self.models / 'loras').iterdir()), [])
        self.assertEqual(list((previous / 'loras').iterdir()), [])

    async def test_cancel_during_zip_extraction_does_not_publish_or_leave_staging(self):
        import threading
        from comfy_bridge.dependencies import unpack

        blob = archive([('release/__init__.py', b'')])
        installer = self.installer({'test': catalog_entry('node', blob)})
        ready = asyncio.Event()
        release = threading.Event()
        loop = asyncio.get_running_loop()

        def delayed(*args):
            loop.call_soon_threadsafe(ready.set)
            if not release.wait(5):
                raise TimeoutError('test did not release extraction')
            return unpack(*args)

        with patch('comfy_bridge.dependencies.unpack', side_effect=delayed):
            task = asyncio.create_task(self.perform(installer, 'test', blob))
            try:
                await asyncio.wait_for(ready.wait(), 2)
                task.cancel()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
            finally:
                release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        self.assertEqual(list(self.nodes.iterdir()), [])

    async def test_existing_empty_node_directory_keeps_identity(self):
        blob = archive([('release/__init__.py', b'')])
        installer = self.installer({'test': catalog_entry('node', blob)})
        target = self.nodes / 'test-nodes'
        directory = []

        async def download(_http, item, stream, _progress):
            target.mkdir()
            directory.append(target.stat())
            stream.write(blob)

        installer.download = download
        with self.assertRaisesRegex(BridgeError, 'existing'):
            await installer.install(None, 'test')
        self.assertEqual(target.stat().st_ino, directory[0].st_ino)
        self.assertEqual(list(target.iterdir()), [])
