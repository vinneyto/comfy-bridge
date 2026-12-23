"""Worker-local admission and installation policy for immutable ComfyUI packages."""

import asyncio
import ctypes
import errno
import hashlib
import os
import re
import shutil
import stat
import sys
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4
from weakref import WeakValueDictionary

import aiohttp
from yarl import URL

from .capabilities import MODEL_FOLDERS
from .common import BridgeError, MODEL, PACKAGE, object_json, read_file
from .safetensors_format import verify_safetensors

MAX_MODEL = 33 << 30
MAX_ARCHIVE = 64 << 20
MAX_EXPANDED = 128 << 20
MAX_CATALOG = 128 << 10
MODEL_SOURCE = re.compile(r'/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/resolve/[0-9a-f]{40}/[A-Za-z0-9_./-]+\.safetensors', re.ASCII)
NODE_SOURCE = re.compile(r'/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/zip/[0-9a-f]{40}', re.ASCII)
MODEL_HOSTS = {'huggingface.co', 'cdn-lfs.huggingface.co', 'cdn-lfs-us-1.hf.co',
               'cdn-lfs-eu-1.hf.co', 'cas-bridge.xethub.hf.co', 'us.aws.cdn.hf.co', 'eu.aws.cdn.hf.co'}
BLOCKED_NODE_FILES = {'install.py', 'prestartup_script.py', 'setup.py', 'setup.cfg', 'pyproject.toml',
                      'package.json', 'environment.yml', 'environment.yaml', 'postinstall.py'}
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


def ignore_progress(phase, size):
    pass


def safe_url(value, kind):
    hosts = MODEL_HOSTS if kind == 'model' else {'codeload.github.com'}
    try:
        if (not isinstance(value, str) or len(value) > 16000 or '\\' in value
                or any(c.isspace() or ord(c) < 32 for c in value)):
            raise ValueError
        url = URL(value, encoded=True)
        if (url.scheme != 'https' or url.raw_host not in hosts or url.explicit_port is not None
                or url.raw_user is not None or url.raw_password is not None or '#' in value
                or not url.raw_path.startswith('/')):
            raise ValueError
        return url
    except (ValueError, UnicodeError):
        raise BridgeError('package URL or redirect is outside the approved HTTPS sources') from None


@dataclass(frozen=True, slots=True, weakref_slot=True)
class Package:
    kind: str
    url: str
    size: int
    sha256: str
    name: str
    folder: str | None = None


def entry(spec):
    if not isinstance(spec, dict):
        raise BridgeError('invalid package in local catalog')
    kind = spec.get('kind')
    if not isinstance(kind, str) or kind not in ('model', 'node'):
        raise BridgeError('invalid package kind')
    keys = {'kind', 'url', 'size', 'sha256', 'name'} | ({'folder'} if kind == 'model' else set())
    if spec.keys() != keys:
        raise BridgeError('unexpected package fields')
    valid = (type(spec['size']) is int and 0 < spec['size'] <= (MAX_MODEL if kind == 'model' else MAX_ARCHIVE)
             and isinstance(spec['sha256'], str) and re.fullmatch(r'[0-9a-f]{64}', spec['sha256'], re.ASCII)
             and isinstance(spec['name'], str) and len(spec['name']) <= 160)
    if not valid:
        raise BridgeError('invalid package size, checksum or name')
    url = safe_url(spec['url'], kind)
    path = url.raw_path
    if (url.raw_query_string or any(part in ('', '.', '..') for part in path[1:].split('/'))
            or '?' in spec['url']):
        raise BridgeError('catalog requires an immutable upstream URL')
    if kind == 'model':
        if (url.raw_host != 'huggingface.co' or not MODEL_SOURCE.fullmatch(path)
                or path.rsplit('/', 1)[-1] != spec['name']
                or not MODEL.fullmatch(spec['name']) or spec['name'].startswith('.')
                or not isinstance(spec['folder'], str) or spec['folder'] not in MODEL_FOLDERS):
            raise BridgeError('model must have a pinned revision, safetensors basename and known category')
    elif not NODE_SOURCE.fullmatch(path) or not PACKAGE.fullmatch(spec['name']):
        raise BridgeError('node pack must have a pinned GitHub ZIP and a safe folder name')
    return Package(**spec)


def existing(name, directory):
    try:
        return os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None


def same_file_version(current, expected):
    return (current is not None and os.path.samestat(current, expected)
            and (current.st_size, current.st_mtime_ns, current.st_ctime_ns)
            == (expected.st_size, expected.st_mtime_ns, expected.st_ctime_ns))


def verified_payload(stream, item, runtime_model, expected=None):
    current = os.fstat(stream.fileno())
    if (not stat.S_ISREG(current.st_mode) or current.st_size != item.size
            or (expected is not None and not same_file_version(current, expected))):
        return None
    stream.seek(0)
    if hashlib.file_digest(stream, 'sha256').hexdigest() != item.sha256:
        return None
    if runtime_model:
        verify_safetensors(stream, current.st_size)
        if not same_file_version(os.fstat(stream.fileno()), current):
            return None
    return current


def matches_file(name, directory, item, runtime_model, current):
    with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory), 'rb') as f:
        return verified_payload(f, item, runtime_model, current if runtime_model else None) is not None


@contextmanager
def directory_fd(parts, *, start=None, create=False):
    fd = os.open('/', DIR_FLAGS) if start is None else os.dup(start)
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            child = os.open(part, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def same_at(name, fd, expected):
    current = existing(name, fd)
    return expected is not None and current is not None and os.path.samestat(current, expected)


def exclusive_rename(source_fd, source, dest_fd, dest):
    # Both platforms have a kernel no-replace operation. Never emulate it with a
    # preflight existence check or a placeholder directory.
    if sys.platform == 'darwin':
        symbol, flags = 'renameatx_np', 0x04  # RENAME_EXCL
    elif sys.platform.startswith('linux'):
        symbol, flags = 'renameat2', 0x01  # RENAME_NOREPLACE
    else:
        raise BridgeError('atomic node publication is unsupported on this platform')
    rename = getattr(ctypes.CDLL(None, use_errno=True), symbol, None)
    if rename is None:
        raise BridgeError('atomic node publication is unsupported on this platform')
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(source_fd, os.fsencode(source), dest_fd, os.fsencode(dest), flags) != 0:
        error = ctypes.get_errno()
        if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
            raise BridgeError('filesystem does not support atomic node publication')
        raise OSError(error, os.strerror(error))


async def local_io(fn, *args):
    task = asyncio.create_task(asyncio.to_thread(fn, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        # Do not close/reuse directory FDs or remove staging under a live thread.
        await asyncio.gather(task, return_exceptions=True)
        raise


def unpack(scratch_fd):
    root = None
    seen = {}
    entries = []
    total = 0
    try:
        with os.fdopen(os.open('payload.partial', os.O_RDONLY | os.O_NOFOLLOW, dir_fd=scratch_fd), 'rb') as archive, zipfile.ZipFile(archive) as z:
            infos = z.infolist()
            if not 0 < len(infos) <= 2048:
                raise BridgeError('node ZIP entry limit exceeded')
            for info in infos:
                path = info.orig_filename.rstrip('/')
                parts = path.split('/')
                if (len(parts) > 18 or len(path) > 400
                        or any(not re.fullmatch(r'[A-Za-z0-9_. -]{1,140}', a, re.ASCII)
                               or a in ('.', '..') or a.casefold() in ('.git', '__macosx')
                               or a.endswith(('.', ' ')) for a in parts)):
                    raise BridgeError('unsafe path in node ZIP')
                root = root or parts[0]
                directory = info.is_dir()
                if parts[0] != root or (len(parts) == 1 and not directory):
                    raise BridgeError('node ZIP must have one enclosing folder')
                mode = stat.S_IFMT(info.external_attr >> 16)
                if (mode not in (0, stat.S_IFDIR if directory else stat.S_IFREG) or info.flag_bits & 1
                        or (directory and info.file_size != 0)):
                    raise BridgeError('unsupported file in node ZIP')
                if len(parts) == 1:
                    continue
                leaf = parts[-1].casefold()
                if (not directory and (leaf in BLOCKED_NODE_FILES or leaf.startswith(('requirements', 'install.'))
                                       or leaf.endswith(('.pth', '.so', '.dylib', '.dll', '.exe', '.whl')))):
                    raise BridgeError('node pack needs separate review for dependencies or hooks')
                relative = tuple(parts[1:])
                folded = tuple(a.casefold() for a in relative)
                for i in range(1, len(folded) + 1):
                    key = folded[:i]
                    is_dir = i < len(folded) or directory
                    previous = seen.setdefault(key, (relative[:i], is_dir))
                    if previous != (relative[:i], is_dir):
                        raise BridgeError('conflicting paths in node ZIP')
                total += info.file_size
                if total > MAX_EXPANDED:
                    raise BridgeError('node ZIP expanded size limit exceeded')
                entries.append((info, relative, directory))
            if not any(r == ('__init__.py',) and not d for _, r, d in entries):
                raise BridgeError('node ZIP has no package entrypoint')
            os.mkdir('staged', mode=0o700, dir_fd=scratch_fd)
            with directory_fd(('staged',), start=scratch_fd) as stage_fd:
                for info, relative, directory in entries:
                    with directory_fd(relative if directory else relative[:-1], start=stage_fd, create=True) as dest_fd:
                        if not directory:
                            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                            with z.open(info) as source, os.fdopen(os.open(relative[-1], flags, 0o600, dir_fd=dest_fd), 'wb') as dest:
                                shutil.copyfileobj(source, dest, length=1 << 20)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError, FileExistsError, EOFError):
        raise BridgeError('invalid or duplicate entry in node ZIP') from None


class Installer:
    """Static by default; hot callers should admit once and queue the returned package."""

    def __init__(self, path, models, nodes, *, reload_catalog=False, allow_runtime_models=False):
        self.models = Path(models).resolve(strict=True) if models is not None else None
        self.nodes = Path(nodes).resolve(strict=True) if nodes is not None else None
        if (self.models is not None and not self.models.is_dir()
                or self.nodes is not None and not self.nodes.is_dir()):
            raise BridgeError('configured install roots must already be directories')
        if self.models == Path('/') or self.nodes == Path('/'):
            raise BridgeError('install roots must not be the filesystem root')
        self.root_ids = {root: root.stat() for root in (self.models, self.nodes) if root is not None}
        if self.models is not None and self.nodes is not None and any(
            os.path.samestat(self.root_ids[one], ancestor.stat())
            for one, other in ((self.models, self.nodes), (self.nodes, self.models))
            for ancestor in (other, *other.parents)
        ):
            raise BridgeError('install roots must be distinct and not nested')
        self._reload_catalog = reload_catalog
        self._allow_runtime_models = allow_runtime_models is True
        if self._allow_runtime_models and self.models is None:
            raise BridgeError('runtime model admission requires an explicit model root')
        if path is None and (self._reload_catalog or not self._allow_runtime_models):
            raise BridgeError('dependency install requires an explicit local catalog')
        self._catalog_path = Path(path).absolute() if path is not None else None
        initial = self._read_catalog()
        self._packages = None if self._reload_catalog else initial
        self._admitted = WeakValueDictionary()
        self._runtime_admitted = WeakValueDictionary()

    def _read_catalog(self):
        if self._catalog_path is None:
            return MappingProxyType({})
        try:
            if self._reload_catalog:
                # The owner can replace the existing file atomically. Read a single
                # bounded snapshot; never follow a replacement symlink or block on a FIFO.
                flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                fd = os.open(self._catalog_path, flags)
                try:
                    if not stat.S_ISREG(os.fstat(fd).st_mode):
                        raise BridgeError('local package catalog must be a regular file')
                    with os.fdopen(fd, 'rb', closefd=False) as file:
                        data = file.read(MAX_CATALOG + 1)
                finally:
                    os.close(fd)
                if len(data) > MAX_CATALOG:
                    raise BridgeError('local package catalog exceeds size limit')
            else:
                data = read_file(self._catalog_path, MAX_CATALOG)
            raw = object_json(data)
        except OSError:
            raise BridgeError('local package catalog could not be read') from None
        if (len(raw) > 128 or (not raw and not self._reload_catalog)
                or any(not PACKAGE.fullmatch(key) for key in raw)):
            raise BridgeError('invalid local catalog size or package ID')
        packages = {key: entry(spec) for key, spec in raw.items()}
        targets = {(v.kind, v.folder, v.name.casefold()) for v in packages.values()}
        if len(targets) != len(packages):
            raise BridgeError('duplicate destination in local catalog')
        if any((v.kind == 'model' and self.models is None) or (v.kind == 'node' and self.nodes is None)
               for v in packages.values()):
            raise BridgeError('local catalog requires an explicit root for each enabled package kind')
        return MappingProxyType(packages)

    @property
    def packages(self):
        """Catalog snapshot for inspection; use admit() to retain a package for a job."""
        return self._read_catalog() if self._reload_catalog else self._packages

    @property
    def reload_catalog(self):
        return self._reload_catalog

    @property
    def allow_runtime_models(self):
        return self._allow_runtime_models

    def list(self):
        return [{'id': key, 'kind': v.kind, 'name': v.name, 'size': v.size}
                for key, v in sorted(self.packages.items())]

    def _remember(self, item, *, runtime_model=False):
        # Identity (not equality) binds admission to this installer without
        # keeping unloaded snapshots or finished jobs alive. Track provenance
        # separately even when a runtime model equals a catalog package.
        admissions = self._runtime_admitted if runtime_model else self._admitted
        admissions[id(item)] = item
        return item

    def admit(self, key):
        """Pin a locally granted package from the current catalog for a job."""
        packages = self.packages
        item = packages.get(key) if isinstance(key, str) else None
        if item is None:
            raise BridgeError('package is not in the local catalog')
        return self._remember(item)

    def admit_model(self, spec):
        """Admit an opt-in model descriptor, never a custom node or root override."""
        if not self._allow_runtime_models:
            raise BridgeError('runtime model admission is disabled on this worker')
        if self._reload_catalog:
            self._read_catalog()  # A broken configured catalog closes new admission.
        snapshot = spec.copy() if isinstance(spec, dict) else None
        if snapshot is None or snapshot.get('kind') != 'model':
            raise BridgeError('runtime package descriptors must be for models')
        return self._remember(entry(snapshot), runtime_model=True)

    async def download(self, http, item, stream, progress=ignore_progress):
        url = safe_url(item.url, item.kind)
        timeout = aiohttp.ClientTimeout(total=None, connect=25, sock_read=90)
        async with asyncio.timeout(7200):
            for _ in range(6):
                async with http.get(url, allow_redirects=False, timeout=timeout, auto_decompress=False,
                                    headers={'Accept-Encoding': 'identity'}) as response:
                    if response.status in (301, 302, 303, 307, 308):
                        url = safe_url(response.headers.get('Location'), item.kind)
                        continue
                    if (response.status != 200 or response.headers.get('Content-Encoding', 'identity') != 'identity'
                            or response.content_length not in (None, item.size)):
                        raise BridgeError('upstream refused the download or returned an unexpected size')
                    received = 0
                    async for chunk in response.content.iter_chunked(1 << 20):
                        received += len(chunk)
                        if received > item.size:
                            raise BridgeError('download exceeds its pinned size')
                        stream.write(chunk)
                        progress('downloading', received)
                    if received != item.size:
                        raise BridgeError('download is incomplete')
                    return
            raise BridgeError('upstream redirect limit exceeded')

    async def install(self, http, key, *, progress=ignore_progress):
        return await self.install_admitted(http, self.admit(key), progress=progress)

    async def install_admitted(self, http, item, *, progress=ignore_progress):
        """Install the exact admitted package without consulting the catalog again."""
        if not isinstance(item, Package):
            raise BridgeError('package was not admitted by this installer')
        runtime_model = self._runtime_admitted.get(id(item)) is item
        if not runtime_model and self._admitted.get(id(item)) is not item:
            raise BridgeError('package was not admitted by this installer')
        root = self.models if item.kind == 'model' else self.nodes
        folders = (item.folder,) if item.folder else ()
        try:
            with directory_fd(root.parts[1:]) as root_fd:
                if not os.path.samestat(os.fstat(root_fd), self.root_ids[root]):
                    raise BridgeError('approved directory changed; restart after checking local paths')
                with directory_fd(folders, start=root_fd, create=True) as parent_fd:
                    return await self.install_at(http, item, root, parent_fd, progress, runtime_model)
        except (NotADirectoryError, FileNotFoundError) as exc:
            raise BridgeError('approved directory changed or is not a real directory') from exc

    def require_current(self, root, item, parent_fd):
        with directory_fd(root.parts[1:]) as root_fd:
            same_root = os.path.samestat(os.fstat(root_fd), self.root_ids[root])
            same_parent = (same_at(item.folder, root_fd, os.fstat(parent_fd)) if item.folder
                           else os.path.samestat(os.fstat(root_fd), os.fstat(parent_fd)))
            if not same_root or not same_parent:
                raise BridgeError('approved directory changed; restart after checking local paths')

    async def install_at(self, http, item, root, parent_fd, progress, runtime_model):
        current = existing(item.name, parent_fd)
        if current is not None:
            if (item.kind == 'model' and stat.S_ISREG(current.st_mode)
                    and await local_io(matches_file, item.name, parent_fd, item, runtime_model, current)):
                self.require_current(root, item, parent_fd)
                readback = existing(item.name, parent_fd)
                if (same_file_version(readback, current) if runtime_model
                        else readback is not None and os.path.samestat(readback, current)):
                    return 'present'
            raise BridgeError('existing destination will not be overwritten')
        space = item.size + (MAX_EXPANDED if item.kind == 'node' else 0)
        disk = os.fstatvfs(parent_fd)
        if disk.f_bavail * disk.f_frsize < space + (128 << 20):
            raise BridgeError('not enough free disk space for the pinned package')
        temp = f'.comfy-bridge-{uuid4().hex}.disabled'
        os.mkdir(temp, mode=0o700, dir_fd=parent_fd)
        with directory_fd((temp,), start=parent_fd) as scratch_fd:
            scratch = os.fstat(scratch_fd)
            try:
                flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                with os.fdopen(os.open('payload.partial', flags, 0o600, dir_fd=scratch_fd), 'w+b') as stream:
                    progress('downloading', 0)
                    await self.download(http, item, stream, progress)
                    stream.flush()
                    progress('verifying', item.size)
                    verified = await local_io(verified_payload, stream, item, runtime_model)
                    if verified is None:
                        raise BridgeError('download size or checksum does not match the catalog')
                    return await self._publish(item, root, parent_fd, scratch_fd, verified)
            finally:
                if same_at(temp, parent_fd, scratch):
                    shutil.rmtree(temp, dir_fd=parent_fd)

    async def _publish(self, item, root, parent_fd, scratch_fd, verified):
        file = 'payload.partial'
        if item.kind == 'node':
            if not same_file_version(existing(file, scratch_fd), verified):
                raise BridgeError('verified staging entry changed')
            await local_io(unpack, scratch_fd)
            file = 'staged'
            verified = existing(file, scratch_fd)
        self.require_current(root, item, parent_fd)
        if verified is None or not same_file_version(existing(file, scratch_fd), verified):
            raise BridgeError('verified staging entry changed')
        try:
            if item.kind == 'node':
                exclusive_rename(scratch_fd, file, parent_fd, item.name)
            else:
                os.link(file, item.name, src_dir_fd=scratch_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
        except FileExistsError:
            raise BridgeError('existing destination will not be overwritten') from None
        if not same_at(item.name, parent_fd, verified):
            raise BridgeError('published package readback did not match')
        if item.kind == 'node':
            with directory_fd((item.name,), start=parent_fd) as node_fd:
                if not stat.S_ISREG(os.stat('__init__.py', dir_fd=node_fd, follow_symlinks=False).st_mode):
                    raise BridgeError('published node pack has no Python entrypoint')
            return 'restart_required'
        return 'installed'
