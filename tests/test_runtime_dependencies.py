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
        data = b'weights'
        admitted = installer.admit_model(model(data))
        target = self.models / 'loras/weights.safetensors'
        received = b'WRONG!!'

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
