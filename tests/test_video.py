import asyncio
import base64
import io
import os
import shutil
import subprocess
import sys
import unittest
from contextlib import suppress
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from aiohttp import web
from comfy_bridge.__main__ import invoke, save_asset, serve_app
from comfy_bridge.common import BridgeError, command_json, session, wire
from comfy_bridge.relay import Relay
from comfy_bridge.worker import Worker
from test_bridge import ComfyFixture, JOB, OTHER_JOB, OPERATOR_TOKEN, WORKER_TOKEN


@unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg needed to exercise real video bytes')
class VideoTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        # Fragmentation-free clip with the same profile the actual Mac will receive.
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            path = Path(d) / 'test.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-filter_threads', '1', '-f', 'lavfi', '-i', 'color=red:s=768x432:r=16',
                            '-frames:v', '33', '-an', '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart+use_metadata_tags', '-metadata', 'prompt=private fixture marker',
                            str(path)], check=True, timeout=15)
            cls.mp4 = path.read_bytes()
        jpg = io.BytesIO()
        Image.new('RGB', (768,432), (120,20,20)).save(jpg, format='JPEG')
        cls.jpg = jpg.getvalue()

    def command(self):
        return {'op': 'vace-submit', 'id': JOB, 'clip': base64.b64encode(self.mp4).decode(),
                'reference': base64.b64encode(self.jpg).decode(), 'prompt': 'Change wardrobe only.'}

    def test_protocol_is_one_fixed_profile(self):
        cmd = self.command()
        self.assertEqual(command_json(wire(cmd)), cmd)
        for extra in ({'url':'https://example.invalid/'}, {'path':'/tmp/foo'}, {'graph':{}}, {'prompt':'embedding:unsafe'}):
            with self.assertRaises(BridgeError):
                command_json(wire(cmd | extra))

    def test_real_mp4_bounds_and_metadata_are_preserved_or_removed_explicitly(self):
        from comfy_bridge.video import clip_info, clean_mp4
        self.assertEqual(clip_info(self.mp4), (768,432,33,16))
        result = clean_mp4(self.mp4)
        self.assertIn(b'private fixture marker', self.mp4)
        self.assertNotIn(b'private fixture marker', result)
        self.assertEqual(len(result), len(self.mp4))
        self.assertEqual(clip_info(result), (768,432,33,16))
        subprocess.run(['ffmpeg', '-xerror', '-v', 'error', '-threads', '2', '-i', 'pipe:0',
                        '-f', 'null', '-'], input=result, check=True, timeout=15)
        with self.assertRaises(BridgeError):
            clip_info(self.mp4[:-5])

    def test_bad_encoded_data_rejected_even_with_intact_container(self):
        from comfy_bridge.video import clip_info, prepare_media
        broken = bytearray(self.mp4)
        start = broken.index(b'mdat')
        size = int.from_bytes(broken[start-4:start], 'big')
        broken[start+4:start+size-4] = bytes(size - 8)
        self.assertEqual(clip_info(broken), (768,432,33,16))
        with self.assertRaisesRegex(BridgeError, 'decode'):
            prepare_media(self.command() | {'clip':base64.b64encode(broken).decode()}, 1 << 20, 1 << 20)

    def test_ffmpeg_environment_override_is_not_used(self):
        from comfy_bridge.video import checked_decode

        with patch.dict(os.environ, {'IMAGEIO_FFMPEG_EXE': '/not-an-approved-ffmpeg'}):
            self.assertTrue(checked_decode(self.mp4))

    async def test_real_relay_uploads_prepared_inputs_submits_and_returns_owned_mp4(self):
        case = self
        upload = self.uploader()
        names = ('video_114_00001_.mp4', 'video_114_00002_.mp4')

        class Fixture(ComfyFixture):
            async def view(self, request):
                query = dict(request.query)
                if query['type'] == 'input':
                    return web.Response(body=upload.received[query['filename']])
                self.downloads.append(query)
                return web.Response(body=case.mp4, content_type='video/mp4')

            async def history(self, request):
                key = request.match_info['id']
                return web.json_response({key:{'outputs':{
                    '114': {'images': [
                        {'filename': names[0], 'subfolder': f'remote/{key}', 'type': 'output'},
                        {'filename': names[1], 'subfolder': 'other-job', 'type': 'output'},
                        {'filename': names[1], 'subfolder': f'remote/{key}', 'type': 'temp'},
                    ], 'animated': [True]},
                    '146': {'images': [{'filename': names[1], 'subfolder': f'remote/{key}', 'type': 'output'}]},
                }}})

        fixture = Fixture()
        fixture.app.router.add_post('/upload/image', upload)
        relay = Relay(OPERATOR_TOKEN, WORKER_TOKEN)
        async with session() as http, serve_app(fixture.app) as comfy, serve_app(relay.app) as local:
            worker = Worker(comfy, http, video_enabled=True)
            run = asyncio.create_task(worker.serve(local, WORKER_TOKEN, monitor_progress=False))
            try:
                async with asyncio.timeout(4):
                    while relay.peer is None or not relay.peer.ready:
                        await asyncio.sleep(.01)
                wrong = self.command() | {'clip': base64.b64encode(b'not video').decode()}
                self.assertIn('error', await invoke(http, local, OPERATOR_TOKEN, wrong))
                self.assertEqual(upload.received, {})
                import json
                from tempfile import TemporaryDirectory
                with TemporaryDirectory() as d:
                    paths = [Path(d, f) for f in ('operator.token', 'clip.mp4', 'ref.jpg')]
                    for p, data in zip(paths, (OPERATOR_TOKEN.encode(), self.mp4, self.jpg)):
                        p.write_bytes(data)
                    cli = await asyncio.create_subprocess_exec(
                        sys.executable, '-m', 'comfy_bridge', 'ctl', '--relay', local,
                        '--token-file', str(paths[0]), '--op', 'vace-submit', '--id', JOB,
                        '--clip', str(paths[1]), '--reference', str(paths[2]), '--prompt', 'Change wardrobe only.',
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
                    stdout, stderr = await asyncio.wait_for(cli.communicate(), 10)
                    self.assertEqual(cli.returncode, 0, (stdout, stderr))
                    result = json.loads(stdout)
                self.assertEqual(result['state'], 'pending', result)
                self.assertEqual(len(fixture.prompts), 1)
                prompt = fixture.prompts[0]['prompt']
                self.assertEqual(prompt['114']['inputs']['filename_prefix'], f'remote/{JOB}/video_114')
                self.assertEqual(prompt['145']['inputs']['file'], f'bridge-{JOB}-control.mp4')
                self.assertEqual(prompt['134']['inputs']['image'], f'bridge-{JOB}-reference.jpg')
                self.assertEqual(prompt['6']['inputs']['text'], 'Change wardrobe only.')
                self.assertEqual(len(upload.received), 2)
                self.assertIn('already used', (await invoke(http, local, OPERATOR_TOKEN, self.command()))['error'])
                self.assertEqual(len(fixture.prompts), 1)
                premature = await invoke(http, local, OPERATOR_TOKEN, {'op':'asset','id':JOB})
                self.assertIn('error', premature)
                self.assertEqual(fixture.downloads, [])
                fixture.states[JOB] = 'completed'
                response = await invoke(http, local, OPERATOR_TOKEN, {'op':'asset','id':JOB})
                self.assertEqual(response['format'], 'mp4', response)
                self.assertEqual(response['assets'], [names[0]])
                self.assertEqual(fixture.downloads, [{'filename':names[0],'subfolder':f'remote/{JOB}','type':'output'}])
                with TemporaryDirectory() as d:
                    out = Path(d, 'test.mp4')
                    save_asset(response, out)
                    self.assertNotIn(b'private fixture marker', out.read_bytes())
                    with self.assertRaises(FileExistsError):
                        save_asset(response, out)
                # ComfyUI retention can clear a completed job, but it no longer blocks the profile.
                del fixture.states[JOB]
                second = await invoke(http, local, OPERATOR_TOKEN, self.command() | {'id':OTHER_JOB})
                self.assertEqual(second.get('state'), 'pending', second)
            finally:
                run.cancel()
                with suppress(asyncio.CancelledError):
                    await run

    async def test_video_opt_in_is_required(self):
        relay = Relay(OPERATOR_TOKEN, WORKER_TOKEN)
        async with session() as http, serve_app(relay.app) as local:
            worker = Worker('http://127.0.0.1:8188', http)
            run = asyncio.create_task(worker.serve(local, WORKER_TOKEN, monitor_progress=False))
            try:
                async with asyncio.timeout(4):
                    while relay.peer is None or not relay.peer.ready:
                        await asyncio.sleep(.01)
                result = await invoke(http, local, OPERATOR_TOKEN, self.command())
                self.assertIn('profile enabled', result['error'])
                self.assertEqual(worker.jobs, {})
                self.assertEqual(await invoke(http, local, OPERATOR_TOKEN, {'op':'ping'}), {'state':'online'})
            finally:
                run.cancel()
                with suppress(asyncio.CancelledError):
                    await run

    def uploader(self):
        async def handler(request):
            form = await request.post()
            part = form['image']
            self.assertEqual(form['type'], 'input')
            self.assertNotIn('overwrite', form)
            handler.received[part.filename] = part.file.read()
            return web.json_response({'name': part.filename, 'type': 'input', 'subfolder': ''})
        handler.received = {}
        return handler
