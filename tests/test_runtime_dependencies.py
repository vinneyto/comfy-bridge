import asyncio
import hashlib
import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from comfy_bridge.common import BridgeError
from comfy_bridge.dependencies import MAX_MODEL, Installer, entry


def model(data=b'weights', *, name='weights.safetensors', revision='a' * 40, **changes):
    url = f'https://huggingface.co/example/models/resolve/{revision}/{name}'
    return dict(kind='model', size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                url=url, folder='loras', name=name) | changes


def safetensors(header=b'{"weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', data=b'\0' * 4):
    header += b' ' * (-len(header) % 8)
    return len(header).to_bytes(8, 'little') + header + data


def node():
    return dict(kind='node', size=1, sha256='0' * 64, name='test-node',
                url='https://codeload.github.com/example/nodes/zip/' + 'b' * 40)


class RuntimeDependencyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.models = root / 'models'
        self.nodes = root / 'custom_nodes'
        self.models.mkdir()
        self.nodes.mkdir()
        self.catalog = root / 'catalog.json'
        self.publish({'first': model()})

    def publish(self, items):
        replacement = self.catalog.with_suffix('.next')
        replacement.write_text(json.dumps(items))
        replacement.replace(self.catalog)

    def test_hot_list_and_admission_read_each_snapshot(self):
        installer = Installer(self.catalog, self.models, self.nodes, reload_catalog=True)
        self.assertEqual(installer.list(), [dict(id='first', kind='model', name='weights.safetensors', size=7)])
        self.assertEqual(installer.admit('first'), entry(model()))

        self.publish({'second': node()})
        self.assertEqual(installer.list(), [dict(id='second', kind='node', name='test-node', size=1)])
        self.assertEqual(installer.admit('second'), entry(node()))
        with self.assertRaisesRegex(BridgeError, 'local catalog'):
            installer.admit('first')

        self.publish({})
        self.assertEqual(installer.list(), [])
        with self.assertRaisesRegex(BridgeError, 'local catalog'):
            installer.admit('second')

    def test_malformed_snapshot_fails_closed_and_can_recover(self):
        installer = Installer(self.catalog, self.models, None, reload_catalog=True, allow_runtime_models=True)
        for raw in ('{"first":', '{"duplicate": {}, "duplicate": {}}', '[]', ' ' * ((128 << 10) + 1),
                    json.dumps({'first': model(), 'collision': model()}),
                    json.dumps({'first': model(), 'no-root': node()})):
            with self.subTest(raw=raw[:80]):
                self.catalog.write_text(raw)
                for request in (installer.list, lambda: installer.admit('first'),
                                lambda: installer.admit_model(model())):
                    with self.assertRaises(BridgeError):
                        request()
        self.catalog.unlink()
        with self.assertRaises(BridgeError):
            installer.admit('first')
        with self.assertRaises(BridgeError):
            installer.list()
        with self.assertRaises(BridgeError):
            Installer(self.catalog, self.models, None, reload_catalog=True)
        self.publish({'restored': model()})
        self.assertEqual(installer.admit('restored'), entry(model()))

    def test_hot_catalog_rejects_nonregular_replacement(self):
        installer = Installer(self.catalog, self.models, self.nodes, reload_catalog=True)
        self.catalog.unlink()
        self.catalog.mkdir()
        with self.assertRaises(BridgeError):
            installer.list()
        self.catalog.rmdir()
        other = self.catalog.with_suffix('.other')
        other.write_text(json.dumps({'ungranted': node()}))
        self.catalog.symlink_to(other)
        with self.assertRaises(BridgeError):
            installer.admit('ungranted')

    async def test_admitted_package_survives_replacement_before_and_during_install(self):
        original = b'first version'
        replacement = b'second'
        self.publish({'first': model(original)})
        installer = Installer(self.catalog, self.models, None, reload_catalog=True)
        admitted = installer.admit('first')
        with self.assertRaises(FrozenInstanceError):
            admitted.size = len(replacement)
        self.assertFalse(hasattr(admitted, '__dict__'))
        self.publish({'first': model(replacement, revision='b' * 40)})
        self.assertNotEqual(installer.admit('first'), admitted)

        started, release = asyncio.Event(), asyncio.Event()
        progress = []

        async def download(_http, item, stream, report):
            self.assertIs(item, admitted)
            started.set()
            await release.wait()
            stream.write(original)
            report('downloading', len(original))

        installer.download = download
        task = asyncio.create_task(installer.install_admitted(None, admitted, progress=lambda *args: progress.append(args)))
        try:
            await asyncio.wait_for(started.wait(), 2)
            self.catalog.write_text('{')
            with self.assertRaises(BridgeError):
                installer.admit('first')
            with self.assertRaises(BridgeError):
                await installer.install(None, 'first')
        finally:
            release.set()
            outcome = await asyncio.wait_for(task, 2)
        self.assertEqual(outcome, 'installed')
        self.assertEqual((self.models / 'loras/weights.safetensors').read_bytes(), original)
        self.assertEqual(progress, [('downloading', 0), ('downloading', len(original)), ('verifying', len(original))])

    async def test_install_by_id_uses_opt_in_reload_but_default_is_static(self):
        static = Installer(self.catalog, self.models, self.nodes)
        hot = Installer(self.catalog, self.models, self.nodes, reload_catalog=True)
        new = b'new model'
        self.publish({'new': model(new, name='new.safetensors')})

        async def download(_http, item, stream, _report):
            self.assertEqual(item.name, 'new.safetensors')
            stream.write(new)

        hot.download = download
        self.assertEqual(static.list()[0]['id'], 'first')
        with self.assertRaisesRegex(BridgeError, 'local catalog'):
            await hot.install(None, 'first')
        self.assertEqual(await hot.install(None, 'new'), 'installed')
        self.assertEqual((self.models / 'loras/new.safetensors').read_bytes(), new)

    def test_runtime_models_require_local_opt_in_and_model_root(self):
        installer = Installer(self.catalog, self.models, self.nodes)
        with self.assertRaisesRegex(BridgeError, 'disabled'):
            installer.admit_model(model())
        self.publish({'node': node()})
        with self.assertRaisesRegex(BridgeError, 'model root'):
            Installer(self.catalog, None, self.nodes, allow_runtime_models=True)
        with self.assertRaises(BridgeError):
            Installer(None, self.models, None)

    def test_runtime_model_admission_reuses_strict_descriptor_policy(self):
        installer = Installer(None, self.models, self.nodes, allow_runtime_models=True)
        for spec in (None, model(kind='node'), node(), model(root=str(self.nodes)), model(path=str(self.nodes)),
                     model(folder='custom_nodes'), model(folder='../custom_nodes'),
                     model(name='../x.safetensors'), model(name='nested/x.safetensors'), model(name='.hidden.safetensors'),
                     model(name='model.pt'), model(revision='main'), model(revision='a' * 39),
                     model(url=model()['url'] + '?download=1'), model(url=model()['url'].replace('https:', 'http:')),
                     model(url=model()['url'].replace('huggingface.co', 'cdn-lfs.huggingface.co')),
                     model(url=node()['url']), model(size=True), model(size=0), model(size=MAX_MODEL + 1),
                     model(sha256='a' * 63), model(sha256='A' * 64)):
            with self.subTest(spec=spec), self.assertRaises(BridgeError):
                installer.admit_model(spec)
        descriptor = model()
        admitted = installer.admit_model(descriptor)
        descriptor['folder'] = 'custom_nodes'
        self.assertEqual(admitted, entry(model()))
        self.assertEqual(installer.list(), [])
        self.assertEqual(list(self.nodes.iterdir()), [])

    async def test_install_admitted_rejects_raw_modified_or_foreign_packages(self):
        installer = Installer(self.catalog, self.models, self.nodes, allow_runtime_models=True)
        other = Installer(self.catalog, self.models, self.nodes, allow_runtime_models=True)
        admitted = installer.admit('first')
        for item in (entry(node()), entry(model()), replace(admitted), other.admit_model(model())):
            with self.subTest(item=item), self.assertRaisesRegex(BridgeError, 'not admitted'):
                await installer.install_admitted(None, item)
        self.assertEqual(list(self.models.iterdir()), [])
        self.assertEqual(list(self.nodes.iterdir()), [])

    async def test_runtime_model_install_checks_bytes_and_never_overwrites(self):
        installer = Installer(None, self.models, self.nodes, allow_runtime_models=True)
        data = safetensors()
        admitted = installer.admit_model(model(data))
        target = self.models / 'loras/weights.safetensors'
        received = b'X' * len(data)

        async def download(_http, item, stream, _report):
            self.assertIs(item, admitted)
            stream.write(received)

        installer.download = download
        with self.assertRaisesRegex(BridgeError, 'checksum'):
            await installer.install_admitted(None, admitted)
        self.assertEqual(list(target.parent.iterdir()), [])
        received = data
        self.assertEqual(await installer.install_admitted(None, admitted), 'installed')
        self.assertEqual(target.read_bytes(), data)
        self.assertEqual(await installer.install_admitted(None, admitted), 'present')
        target.write_bytes(b'owner file')
        with self.assertRaisesRegex(BridgeError, 'not be overwritten'):
            await installer.install_admitted(None, admitted)
        self.assertEqual(target.read_bytes(), b'owner file')
        self.assertEqual(list(target.parent.iterdir()), [target])
        self.assertEqual(list(self.nodes.iterdir()), [])

    async def test_runtime_rejects_hash_matching_invalid_safetensors_without_publication(self):
        installer = Installer(None, self.models, self.nodes, allow_runtime_models=True)
        target = self.models / 'loras/weights.safetensors'
        record = b'{"dtype":"F32","shape":[1],"data_offsets":[0,4]}'
        cases = {
            'not safetensors': b'version https://git-lfs.github.com/spec/v1\n',
            'short length': b'\x08\x00',
            'oversized header': safetensors(b'{}' + b' ' * (8 << 20), b''),
            'truncated header': (16).to_bytes(8, 'little') + b'{"t":',
            'truncated data': safetensors()[:-1],
            'trailing data': safetensors() + b'\0',
            'malformed JSON': safetensors(b'{"weight":'),
            'not an object': safetensors(b'[]', b''),
            'invalid UTF-8': safetensors(b'{"\xff":' + record + b'}'),
            'unpaired surrogate': safetensors(br'{"\ud800":' + record + b'}'),
            'duplicate tensor': safetensors(b'{"t":' + record + b',"t":' + record + b'}'),
            'duplicate tensor field': safetensors(b'{"t":{"dtype":"I8",' + record[1:] + b'}'),
            'duplicate metadata': safetensors(b'{"__metadata__":{"x":"1","x":"2"}}', b''),
            'nonstring metadata': safetensors(b'{"__metadata__":{"x":1}}', b''),
            'leading whitespace': safetensors(b' {"t":' + record + b'}'),
            'nonspace padding': safetensors(b'{"t":' + record + b'}\n'),
            'unknown dtype': safetensors(b'{"t":' + record.replace(b'F32', b'FP32') + b'}'),
            'boolean shape': safetensors(b'{"t":' + record.replace(b'[1]', b'[true]') + b'}'),
            'negative shape': safetensors(b'{"t":' + record.replace(b'[1]', b'[-1]') + b'}'),
            'fractional shape': safetensors(b'{"t":' + record.replace(b'[1]', b'[1.0]') + b'}'),
            'huge shape': safetensors(b'{"t":' + record.replace(b'[1]', b'[9223372036854775808,2]') + b'}'),
            'overflowing empty shape': safetensors(b'{"t":{"dtype":"F32","shape":[0,4294967296,4294967296],'
                                                   b'"data_offsets":[0,0]}}', b''),
            'shape size mismatch': safetensors(b'{"t":' + record.replace(b'[1]', b'[2]') + b'}'),
            'boolean offset': safetensors(b'{"t":' + record.replace(b'[0,4]', b'[false,4]') + b'}'),
            'negative zero offset': safetensors(b'{"t":' + record.replace(b'[0,4]', b'[-0,4]') + b'}'),
            'reversed offsets': safetensors(b'{"t":' + record.replace(b'[0,4]', b'[4,0]') + b'}'),
            'offset gap': safetensors(b'{"t":' + record.replace(b'[0,4]', b'[1,5]') + b'}', b'\0' * 5),
            'overlapping offsets': safetensors(b'{"a":' + record + b',"b":'
                                             + record.replace(b'[0,4]', b'[2,6]') + b'}', b'\0' * 6),
        }
        for label, blob in cases.items():
            with self.subTest(case=label):
                async def download(_http, _item, stream, _progress):
                    stream.write(blob)

                installer.download = download
                try:
                    with self.assertRaisesRegex(BridgeError, 'invalid Safetensors'):
                        await installer.install_admitted(None, installer.admit_model(model(blob)))
                    self.assertEqual(list(target.parent.iterdir()), [])
                finally:
                    target.unlink(missing_ok=True)  # Keep the next case independent even on failure.

    async def test_runtime_accepts_wan_fp8_scalars_metadata_and_empty_tensor(self):
        installer = Installer(None, self.models, self.nodes, allow_runtime_models=True)
        data = safetensors(b'{"wan.weight":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[2,4]},'
                           b'"scalar":{"dtype":"F8_E5M2","shape":[],"data_offsets":[1,2]},'
                           b'"empty":{"dtype":"BF16","shape":[0,2],"data_offsets":[1,1]},'
                           b'"bias":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},'
                           b'"__metadata__":{"format":"pt"}}')

        async def download(_http, _item, stream, _progress):
            stream.write(data)

        installer.download = download
        admitted = installer.admit_model(model(data))
        self.assertEqual(await installer.install_admitted(None, admitted), 'installed')
        self.assertEqual(await installer.install_admitted(None, admitted), 'present')
        self.assertEqual((self.models / 'loras/weights.safetensors').read_bytes(), data)

    async def test_runtime_rejects_existing_invalid_bytes_but_equal_catalog_package_remains_present(self):
        installer = Installer(self.catalog, self.models, self.nodes, reload_catalog=True, allow_runtime_models=True)
        data = b'weights'  # Matches the owner-approved catalog hash, but not the runtime format policy.
        target = self.models / 'loras/weights.safetensors'
        target.parent.mkdir()
        target.write_bytes(data)
        local, runtime = installer.admit('first'), installer.admit_model(model(data))
        self.assertEqual(local, runtime)
        self.assertEqual(await installer.install_admitted(None, local), 'present')
        with self.assertRaisesRegex(BridgeError, 'invalid Safetensors'):
            await installer.install_admitted(None, runtime)
        self.assertEqual(list(target.parent.iterdir()), [target])
        self.assertEqual(target.read_bytes(), data)

    async def test_runtime_refuses_to_publish_a_replacement_staging_inode(self):
        installer = Installer(None, self.models, None, allow_runtime_models=True)
        data = safetensors()
        parent = self.models / 'loras'

        async def download(_http, _item, stream, _progress):
            stream.write(data)
            staged = next(parent.glob('.comfy-bridge-*.disabled/payload.partial'))
            staged.rename(staged.with_name('original'))
            staged.write_bytes(data)

        installer.download = download
        with self.assertRaisesRegex(BridgeError, 'staging entry changed'):
            await installer.install_admitted(None, installer.admit_model(model(data)))
        self.assertEqual(list(parent.iterdir()), [])
