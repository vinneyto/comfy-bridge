import base64
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from aiohttp import web

from comfy_bridge.__main__ import invoke, parser, run, save_asset, serve_app
from comfy_bridge.common import BridgeError, session
from comfy_bridge.dependencies import entry
from comfy_bridge.geometry_workflows import GEOMETRY_MODULES
from comfy_bridge.worker import Worker
from comfy_bridge.workflow_media import CORE_MODULES
from test_geometry_assets import glb_fixture, spz_fixture
from test_runtime_admin_bridge import connected
from test_workflow_bridge import FakeComfy, png

ROOT = Path(__file__).resolve().parents[1]


class GeometryComfy(FakeComfy):
    def __init__(self, kinds, suffix):
        super().__init__(kinds)
        self.suffix = suffix
        for kind in kinds:
            self.nodes[kind]['python_module'] = GEOMETRY_MODULES.get(kind) or CORE_MODULES[kind]
        self.history_key = '3d'
        self.count = 1

    async def history(self, request):
        ident = request.match_info['id']
        graph = self.prompts[ident]['prompt']
        node_id, save = next((k, v) for k, v in graph.items() if v['class_type'] == 'SaveGLB')
        subfolder, prefix = save['inputs']['filename_prefix'].rsplit('/', 1)
        result = dict(filename=f'{prefix}_00001_.{self.suffix}', subfolder=subfolder, type='output')
        ui = {self.history_key: [result | (self.override or {})] * self.count,
              'camera_info': [None], 'model_3d_info': []}
        return web.json_response({ident: {'outputs': {node_id: ui}}})


class GeometryBridge(unittest.IsolatedAsyncioTestCase):
    async def test_real_cli_round_trip_for_hunyuan_glb(self):
        raw = glb_fixture()
        self.assertEqual(await self.smoke_geometry('hunyuan3d', 'glb', raw), raw)

    async def test_real_cli_round_trip_for_triposplat_spz(self):
        raw = spz_fixture()
        self.assertEqual(await self.smoke_geometry('triposplat', 'spz', raw), raw)

    def test_pinned_birefnet_descriptor(self):
        model = entry(json.loads((ROOT / 'examples/birefnet-model.json').read_bytes()))
        self.assertEqual((model.folder, model.name, model.size),
                         ('background_removal', 'birefnet.safetensors', 444473596))

    async def smoke_geometry(self, profile, suffix, raw):
        source = ROOT / f'examples/workflow-{profile}-api.json'
        graph = json.loads(source.read_bytes())
        fake = GeometryComfy({n['class_type'] for n in graph.values()}, suffix)
        fake.output = raw
        with TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()) as out:
            root = Path(work)
            token, photo, result = root/'token', root/'photo.png', root/f'result.{suffix}'
            token.write_text('a' * 64)
            photo.write_bytes(png((64, 32)))
            ident = str(uuid4())
            async with session() as http, serve_app(fake.app) as comfy:
                for enabled in (False, True):
                    worker = Worker(comfy, http, workflow_enabled=True, geometry_enabled=enabled)
                    async with connected(http, worker) as base:
                        async def cli(op, *args):
                            await run(parser().parse_args(['ctl', '--relay', base, '--token-file', str(token),
                                      '--op', op, '--id', ident, *args]))
                            return json.loads(out.getvalue().splitlines()[-1])

                        snap = await invoke(http, base, 'a' * 64, {'op': 'capabilities'})
                        self.assertEqual(suffix in snap['capabilities']['bridge']['output_formats'], enabled)
                        options = ('--graph', str(source), '--media', f'photo:png={photo}')
                        if not enabled:
                            with self.assertRaisesRegex(BridgeError, '3D workflows are disabled'):
                                await cli('workflow-submit', *options)
                            self.assertEqual(fake.writes, [])
                            continue
                        core = fake.nodes['SaveGLB']
                        fake.nodes['SaveGLB'] = core | {'python_module': 'custom_nodes.impostor'}
                        with self.assertRaisesRegex(BridgeError, 'reviewed core class SaveGLB'):
                            await cli('workflow-submit', *options)
                        self.assertEqual(fake.writes, [])
                        fake.nodes['SaveGLB'] = core
                        self.assertEqual(await cli('workflow-submit', *options), {'id': ident, 'state': 'pending'})
                        self.assertEqual(fake.writes, ['/upload/image', '/prompt'])
                        self.assertIn(f'bridge-{ident}-photo.png', fake.inputs)
                        fake.state = 'in_progress'
                        with self.assertRaisesRegex(BridgeError, 'not successfully completed'):
                            await cli('asset', '--out', str(result))
                        fake.state = 'completed'
                        for override in ({'subfolder': f'remote/{uuid4()}'}, {'filename': '../escape.glb'},
                                         {'type': 'temp'}):
                            fake.override = override
                            with self.assertRaisesRegex(BridgeError, 'exactly one matching'):
                                await cli('asset', '--out', str(result))
                        fake.override = None
                        fake.history_key = 'images'
                        with self.assertRaisesRegex(BridgeError, 'verify output history'):
                            await cli('asset', '--out', str(result))
                        fake.history_key = '3d'
                        fake.count = 2
                        with self.assertRaisesRegex(BridgeError, 'exactly one matching'):
                            await cli('asset', '--out', str(result))
                        fake.count = 1
                        self.assertFalse(any(q['type'] == 'output' for q in fake.reads))
                        fake.output = b'invalid ' + raw[:12]
                        with self.assertRaises(BridgeError):
                            await cli('asset', '--out', str(result))
                        self.assertFalse(result.exists())
                        fake.output = raw
                        [name] = (await cli('status'))['assets']
                        with self.assertRaisesRegex(BridgeError, f'3D output requires a .{suffix} filename'):
                            await cli('asset', '--out', str(root/'wrong.png'))
                        receipt = await cli('asset', '--out', str(result))
                        self.assertEqual((receipt['id'], receipt['format']), (ident, suffix))
                        self.assertEqual(fake.reads[-1], dict(filename=name, subfolder=f'remote/{ident}', type='output'))
                        with self.assertRaises(OSError):
                            save_asset({'format': suffix, 'data': base64.b64encode(raw).decode()}, result)
            return result.read_bytes()
