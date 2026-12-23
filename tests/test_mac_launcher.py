import os
from pathlib import Path
import stat
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'scripts' / 'mac-worker'
SEED = ROOT / 'examples' / 'wan-vace-14b-fp8-dependencies.json'


class MacLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='comfy-launcher-')
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name) / 'home with spaces'
        self.home.mkdir()
        bin_dir = Path(temp.name) / 'bin'
        bin_dir.mkdir()
        caffeinate = bin_dir / 'caffeinate'
        caffeinate.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        caffeinate.chmod(0o700)
        self.catalog = self.home / '.config/comfy-bridge/packages.json'
        self.env = {**os.environ, 'HOME': str(self.home), 'PATH': f'{bin_dir}:/usr/bin:/bin'}

    def launch(self):
        return subprocess.run([LAUNCHER], cwd=self.home, env=self.env,
                              check=True, capture_output=True, text=True, timeout=5).stdout.splitlines()

    def test_seeds_private_catalog_and_passes_worker_options(self):
        self.assertEqual(self.launch(), [
            '-i', 'python', '-m', 'comfy_bridge', 'worker', '--enable-vace',
            '--enable-workflow-submit', '--allow-runtime-models',
            '--models-dir', str(self.home / 'ComfyUI-local/models'),
            '--custom-nodes-dir', str(self.home / 'ComfyUI-local/custom_nodes'),
            '--reload-dependency-catalog', '--dependency-catalog', str(self.catalog),
        ])
        self.assertEqual(self.catalog.read_bytes(), SEED.read_bytes())
        self.assertEqual(stat.S_IMODE(self.catalog.stat().st_mode), 0o600)

    def test_preserves_owner_catalog(self):
        self.catalog.parent.mkdir(parents=True)
        self.catalog.write_bytes(b'{}\n')
        self.launch()
        self.assertEqual(self.catalog.read_bytes(), b'{}\n')
