import asyncio
import base64
import contextlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from aiohttp import web
from PIL import Image, PngImagePlugin

from comfy_bridge.__main__ import invoke, parser, run, serve_app
from comfy_bridge.common import BridgeError, session
from comfy_bridge.relay import Relay
from comfy_bridge.video import bundled_ffmpeg, clip_info
from comfy_bridge.worker import Worker
from comfy_bridge.workflow_media import normalize_still, normalize_workflow_output, prepare_workflow
from test_runtime_admin_bridge import connected
from test_runtime_workflows import node

# Independent fixture from v0.48.0 /object_info (nodes.py and built-in extras).
EXTRAS = {
    'PrimitiveStringMultiline': 'nodes_primitive', 'EmptyFlux2LatentImage': 'nodes_flux',
    'ReferenceMultiLatent': 'nodes_edit_model', 'ModelSamplingSD3': 'nodes_model_advanced',
    'WanVaceToVideo': 'nodes_wan', 'TrimVideoLatent': 'nodes_wan', 'ImageCrop': 'nodes_images',
    'LoadVideo': 'nodes_video', 'GetVideoComponents': 'nodes_video', 'CreateVideo': 'nodes_video',
    'SaveVideo': 'nodes_video', 'ImageToMask': 'nodes_mask', 'FeatherMask': 'nodes_mask',
    'ImageCompositeMasked': 'nodes_mask', 'SolidMask': 'nodes_mask', 'Canny': 'nodes_canny',
}


def png(size):
    raw = io.BytesIO()
    tags = PngImagePlugin.PngInfo()
    tags.add_text('private', 'strip this tag')
    Image.new('RGBA', size, (2, 4, 6, 32)).save(raw, 'PNG', pnginfo=tags)
    return raw.getvalue()


def mp4(path, width=1280, height=720, frames=33, color='green'):
    subprocess.run([bundled_ffmpeg(), '-hide_banner', '-v', 'error', '-filter_threads', '1',
                    '-f', 'lavfi', '-i', f'color={color}:s={width}x{height}:r=16',
                    '-an', '-c:v', 'libx264', '-threads', '1', '-pix_fmt', 'yuv420p',
                    '-frames:v', str(frames), '-metadata', 'title=strip this tag', str(path)],
                   capture_output=True, check=True, timeout=15)
    return path.read_bytes()


class FakeComfy:
    def __init__(self, kinds):
        def module(kind):
            return f'comfy_extras.{EXTRAS[kind]}' if kind in EXTRAS else 'nodes'
        self.nodes = {kind: {'name': kind, 'python_module': module(kind)} for kind in kinds}
        self.inputs = {}
        self.writes = []
        self.reads = []
        self.prompts = {}
        self.output = b''
        self.override = None
        self.state = 'completed'
        self.version = '0.48.0'
        self.app = web.Application(client_max_size=12 << 20)
        self.app.router.add_get('/system_stats', self.stats)
        self.app.router.add_get('/object_info', self.info)
        self.app.router.add_get('/models', self.models)
        self.app.router.add_post('/upload/image', self.upload)
        self.app.router.add_post('/prompt', self.prompt)
        self.app.router.add_get('/api/jobs/{id}', self.status)
        self.app.router.add_get('/history/{id}', self.history)
        self.app.router.add_get('/view', self.view)

    async def stats(self, _request):
        return web.json_response({'system': {'comfyui_version': self.version}})

    async def info(self, _request):
        return web.json_response(self.nodes)

    async def models(self, _request):
        return web.json_response([])

    async def upload(self, request):
        form = await request.multipart()
        assert (await (await form.next()).text()) == 'input'
        part = await form.next()
        self.writes.append('/upload/image')
        self.inputs[part.filename] = bytes(await part.read())
        return web.json_response(dict(name=part.filename, type='input', subfolder=''))

    async def prompt(self, request):
        self.writes.append('/prompt')
        body = await request.json()
        self.prompts[body['prompt_id']] = body
        return web.json_response({'prompt_id': body['prompt_id']})

    async def status(self, request):
        ident = request.match_info['id']
        if ident not in self.prompts:
            raise web.HTTPNotFound()
        return web.json_response({'id': ident, 'status': self.state})

    async def history(self, request):
        ident = request.match_info['id']
        graph = self.prompts[ident]['prompt']
        node_id, save = next((k, v) for k, v in graph.items() if v['class_type'].startswith('Save'))
        subfolder, prefix = save['inputs']['filename_prefix'].rsplit('/', 1)
        suffix = 'mp4' if save['class_type'] == 'SaveVideo' else 'png'
        entry = dict(filename=f'{prefix}_00001_.{suffix}', subfolder=subfolder, type='output')
        return web.json_response({ident: {'outputs': {node_id: {'images': [entry | (self.override or {})]}}}})

    async def view(self, request):
        self.reads.append(dict(request.query))
        if request.query['type'] == 'input':
            return web.Response(body=self.inputs[request.query['filename']])
        return web.Response(body=self.output)


class WorkflowBridge(unittest.IsolatedAsyncioTestCase):
    def test_portrait_clip_round_trip_keeps_visible_shape(self):
        graph = {'100': node('LoadVideo', file='control'),
                 '101': node('SaveVideo', video=['100', 0])}
        with TemporaryDirectory() as work:
            clip = mp4(Path(work) / 'portrait.mp4', width=720, height=1280)
            plan = prepare_workflow({'id': str(uuid4()), 'graph': graph,
                                     'media': {'control': {'format': 'mp4',
                                                           'data': base64.b64encode(clip).decode()}}})
        self.assertEqual(plan.profile, (720, 1280, 33, 16))
        [(name, staged, mime)] = plan.uploads
        self.assertEqual(mime, 'video/mp4')
        self.assertEqual(clip_info(staged), plan.profile)
        self.assertEqual(clip_info(normalize_workflow_output(staged, plan.profile)), plan.profile)

    def test_jpeg_orientation_is_baked_before_metadata_removal(self):
        original = Image.new('RGB', (64, 32), 'red')
        original.paste('blue', (0, 0, 32, 32))
        metadata = original.getexif()
        metadata[274] = 6
        raw = io.BytesIO()
        original.save(raw, 'JPEG', exif=metadata)
        data, dimensions = normalize_still(raw.getvalue(), 'jpeg', 128 << 10)
        self.assertEqual((dimensions.width, dimensions.height), (32, 64))
        with Image.open(io.BytesIO(data)) as staged:
            self.assertEqual(staged.size, (32, 64))
            self.assertNotIn(274, staged.getexif())
            self.assertGreater(staged.getpixel((16, 8))[2], 200)
            self.assertGreater(staged.getpixel((16, 56))[0], 200)

    async def test_real_cli_round_trip_for_masked_720p(self):
        example = Path(__file__).resolve().parents[1] / 'examples/workflow-wan-vace-720p-api.json'
        graph = json.loads(example.read_bytes())
        graph['114']['inputs']['filename_prefix'] = '/discarded/unsafe'
        graph['6']['_meta'] = {'title': 'export label only'}
        fake = FakeComfy({item['class_type'] for item in graph.values()})
        with TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()) as out:
            root = Path(work)
            token, api, control, mask, reference, result = (root / f for f in (
                'token', 'api.json', 'control.mp4', 'mask.mp4', 'ref.png', 'result.mp4'))
            token.write_text('a' * 64)
            api.write_text(json.dumps(graph))
            await asyncio.to_thread(mp4, control)
            await asyncio.to_thread(mp4, mask, color='white')
            reference.write_bytes(png((1280, 720)))
            fake.output = control.read_bytes()
            async with session() as http, serve_app(fake.app) as comfy:
                worker = Worker(comfy, http, workflow_enabled=True)
                async with connected(http, worker) as base:
                    ident = str(uuid4())
                    async def cli(op, *args):
                        await run(parser().parse_args(['ctl', '--relay', base, '--token-file', str(token),
                            '--op', op, '--id', ident, *args]))
                        return json.loads(out.getvalue().splitlines()[-1])

                    capability = await invoke(http, base, 'a' * 64, {'op': 'capabilities'})
                    self.assertTrue(capability['capabilities']['bridge']['workflow_submit']['enabled'])
                    pending = await cli('workflow-submit', '--graph', str(api), '--media', f'control:mp4={control}',
                                        '--media', f'mask:mp4={mask}', '--media', f'reference:png={reference}')
                    self.assertEqual(pending, {'id': ident, 'state': 'pending'})
                    self.assertEqual(fake.writes, ['/upload/image'] * 3 + ['/prompt'])
                    prompt = fake.prompts[ident]
                    self.assertEqual(set(prompt), {'prompt', 'prompt_id', 'client_id'})
                    self.assertEqual(prompt['prompt']['49']['inputs']['control_masks'], ['602', 0])
                    self.assertNotIn('_meta', prompt['prompt']['6'])
                    self.assertEqual(prompt['prompt']['114']['inputs']['filename_prefix'], f'remote/{ident}/video_114')
                    for alias, ext in [('control', 'mp4'), ('mask', 'mp4'), ('reference', 'png')]:
                        self.assertIn(f'bridge-{ident}-{alias}.{ext}', fake.inputs)
                    still = fake.inputs[f'bridge-{ident}-reference.png']
                    self.assertNotIn(b'strip this tag', still)
                    with Image.open(io.BytesIO(still)) as im:
                        self.assertEqual(im.getpixel((0, 0)), (2, 4, 6, 32))
                    self.assertNotIn(b'strip this tag', fake.inputs[f'bridge-{ident}-control.mp4'])
                    name = 'video_114_00001_.mp4'
                    self.assertEqual((await cli('status'))['assets'], [name])
                    unknown = await invoke(http, base, 'a' * 64, dict(op='asset', id=str(uuid4())))
                    self.assertIn('unknown', unknown['error'])
                    fake.override = {'subfolder': f'remote/{uuid4()}'}
                    self.assertIn('error', await invoke(http, base, 'a' * 64, dict(op='asset', id=ident)))
                    self.assertFalse(any(q['type'] == 'output' for q in fake.reads))
                    fake.override = None
                    receipt = await cli('asset', '--out', str(result))
                    self.assertEqual((receipt['id'], receipt['format']), (ident, 'mp4'))
                    self.assertEqual(clip_info(result.read_bytes()), (1280, 720, 33, 16))
                    self.assertNotIn(b'strip this tag', result.read_bytes())
                    self.assertEqual(fake.reads[-1], dict(filename=name, subfolder=f'remote/{ident}', type='output'))
                    fake.output = await asyncio.to_thread(mp4, root / 'wrong.mp4', 640, 360)
                    self.assertIn('error', await invoke(http, base, 'a' * 64, dict(op='asset', id=ident)))

    async def test_plugin_impostors_invalid_assets_and_wrong_version_never_write(self):
        graph = {'1': node('LoadImage', image='still'), '2': node('SaveImage', images=['1', 0])}
        fake = FakeComfy({'LoadImage', 'SaveImage'})
        img = png((64, 32))
        wire_media = {'still': dict(format='png', data=base64.b64encode(img).decode())}
        async with session() as http, serve_app(fake.app) as comfy:
            worker = Worker(comfy, http, workflow_enabled=True)
            async with connected(http, worker) as base:
                async def submit(**kwargs):
                    cmd = dict(op='workflow-submit', id=str(uuid4()), graph=graph, media=wire_media) | kwargs
                    return await invoke(http, base, 'a' * 64, cmd)
                core = fake.nodes.pop('LoadImage')
                self.assertIn('core', (await submit())['error'])
                for patch in [{'python_module': 'custom_nodes.impostor'}, {'name': 'Alias'},
                              {'api_node': True}, {'python_module': 'nodes.suffix'}]:
                    fake.nodes['LoadImage'] = core | patch
                    self.assertIn('core', (await submit())['error'])
                fake.nodes['LoadImage'] = core
                fake.version = '0.48.1'
                self.assertIn('0.48.0', (await submit())['error'])
                fake.version = '0.48.0'
                for media in [wire_media | {'extra': dict(format='png', data='!!!!')},
                              wire_media | {'extra': dict(format='png', data='AAAA' * (800 << 10))},
                              {'still': dict(format='jpeg', data=wire_media['still']['data'])},
                              {}]:
                    self.assertIn('error', await submit(media=media))
                with self.assertRaises(BridgeError):
                    await submit(editor={'nodes': [], 'links': [], 'extra': {'arbitrary': 'metadata'}})
                self.assertEqual(fake.writes, [])
                pending = await submit()
                self.assertEqual(pending['state'], 'pending')
                fake.output = img
                result = await invoke(http, base, 'a' * 64, dict(op='asset', id=pending['id']))
                self.assertNotIn(b'strip this tag', base64.b64decode(result['data']))
                fake.output = png((32, 32))
                self.assertIn('error', await invoke(http, base, 'a' * 64, dict(op='asset', id=pending['id'])))

    async def test_exact_cropped_png_and_one_active_workflow(self):
        graph = {'1': node('EmptyImage', width=64, height=32, batch_size=1, color=0),
                 '2': node('ImageCrop', image=['1', 0], width=50, height=40, x=10, y=8),
                 '3': node('SaveImage', images=['2', 0])}
        fake = FakeComfy({'EmptyImage', 'ImageCrop', 'SaveImage'})
        fake.state = 'pending'
        async with session() as http, serve_app(fake.app) as comfy:
            async with connected(http, Worker(comfy, http, workflow_enabled=True)) as base:
                ident = str(uuid4())
                token = 'a' * 64
                cmd = dict(op='workflow-submit', id=ident, graph=graph)
                self.assertEqual((await invoke(http, base, token, cmd))['state'], 'pending')
                self.assertIn('already used', (await invoke(http, base, token, cmd))['error'])
                blocked = await invoke(http, base, token, cmd | {'id': str(uuid4())})
                self.assertIn('still active', blocked['error'])
                self.assertEqual(fake.writes, ['/prompt'])
                fake.state = 'completed'
                fake.output = png((50, 24))
                result = await invoke(http, base, token, dict(op='asset', id=ident))
                self.assertIn('data', result)
                with Image.open(io.BytesIO(base64.b64decode(result['data']))) as im:
                    self.assertEqual(im.size, (50, 24))

    async def test_job_id_in_local_comfy_cannot_be_reclaimed_after_restart(self):
        graph = {'1': node('EmptyImage', width=8, height=8, batch_size=1, color=0),
                 '2': node('SaveImage', images=['1', 0])}
        fake = FakeComfy({'EmptyImage', 'SaveImage'})
        ident = str(uuid4())
        fake.prompts[ident] = {'prompt': graph}
        async with session() as http, serve_app(fake.app) as comfy:
            async with connected(http, Worker(comfy, http, workflow_enabled=True)) as base:
                result = await invoke(http, base, 'a' * 64, dict(op='workflow-submit', id=ident, graph=graph))
                self.assertIn('already', result['error'])
                self.assertEqual(fake.writes, [])
                result = await invoke(http, base, 'a' * 64, dict(op='asset', id=ident))
                self.assertIn('unknown', result['error'])

    async def test_workflow_opt_in_and_old_peer_do_not_receive_command(self):
        command = dict(op='workflow-submit', id=str(uuid4()), graph={})
        async with session() as http:
            worker = Worker('http://127.0.0.1:8188', http)
            self.assertIn('disabled', (await worker.handle(command))['error'])
            relay = Relay('a' * 64, 'b' * 64)
            async with serve_app(relay.app) as base:
                async with http.ws_connect(base + '/v1/worker', headers={'Authorization': 'Bearer ' + 'b' * 64}) as ws:
                    receipt = await invoke(http, base, 'a' * 64, command)
                    self.assertEqual(receipt['id'], command['id'])
                    self.assertIn('enabled', receipt['error'])
                    task = asyncio.create_task(invoke(http, base, 'a' * 64, {'op': 'ping'}))
                    self.assertEqual(await ws.receive_json(timeout=1), {'op': 'ping'})
                    await ws.send_json({'state': 'online'})
                    self.assertEqual(await task, {'state': 'online'})
