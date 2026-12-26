import argparse
import asyncio
import base64
import getpass
import io
import logging
import secrets
import sys
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp
from aiohttp import web

from . import __version__
from .common import (
    MAX_ASSET, MAX_COMMAND, MAX_REPLY, MAX_VIDEO_INPUT, MAX_VIDEO_REFERENCE, NO_JOB_OPS, OPS, TOKEN,
    WORKFLOW_TITLE, BridgeError, bounded, clean_png,
    command_json, loopback, object_json, origin, read_file, session, wire, write_new,
)
from .oidc import OIDC, RELAY, browser_login
from .dependencies import Installer
from .relay import Relay
from .worker import Worker
from .video import clean_mp4, clip_info, workflow_video_profile
from .workflow_media import MAX_TOTAL_MEDIA, POLICY, media_limit
from .workflows import workflow_input_filename

LOCAL_RELAY = "http://127.0.0.1:8765"
LOCAL_COMFY = "http://127.0.0.1:8188"


@asynccontextmanager
async def serve_app(app, host="127.0.0.1", port=0):
    if not loopback(host):
        raise BridgeError("relay listener must be on loopback")
    runner = web.AppRunner(app, access_log=None, handler_cancellation=True,
                           auto_decompress=False, shutdown_timeout=2)
    await runner.setup()
    try:
        await web.TCPSite(runner, host, port).start()
        _, actual_port, *_ = runner.addresses[0]
        label = f"[{host}]" if ":" in host else host
        yield f"http://{label}:{actual_port}"
    finally:
        await runner.cleanup()


def access_token(path):
    if path:
        try:
            value = read_file(path, 256).decode("ascii").strip()
        except UnicodeError:
            raise BridgeError("invalid access token") from None
    elif sys.stdin.isatty():
        value = getpass.getpass("Access token: ").strip()
    else:
        raise BridgeError("provide --token-file or use an interactive terminal")
    if not TOKEN.fullmatch(value):
        raise BridgeError("expected a 64-character access token")
    return value


async def invoke(http, base, token, command):
    raw = wire(command)
    if len(raw) > MAX_COMMAND:
        raise BridgeError("command exceeds limit")
    command_json(raw)
    headers = {"Authorization": "Bearer " + token, "Content-Type": "application/json"}
    try:
        async with http.post(
            base + "/v1/commands", headers=headers, data=io.BytesIO(raw),
            allow_redirects=False, timeout=aiohttp.ClientTimeout(total=35, connect=5),
        ) as response:
            if response.status != 200:
                raise BridgeError(f"relay HTTP {response.status}; check job status before retrying submit")
            value = object_json(await bounded(response.content, MAX_REPLY))
    except (aiohttp.ClientError, TimeoutError):
        raise BridgeError("relay request failed; check job status before retrying submit") from None
    if value.get("id", "") != command.get("id", ""):
        raise BridgeError("unexpected relay job ID")
    if value.get("error") is not None and not isinstance(value["error"], str):
        raise BridgeError("invalid relay error response")
    return value


def checked(result):
    if result.get("error"):
        raise BridgeError(result["error"])
    return result


def show(result):
    print(wire({k: v for k, v in result.items() if k != "data"}).decode(), flush=True)


def build_submit(ident, graph, editor, name=None):
    document = object_json(read_file(editor, MAX_COMMAND))
    if name:
        extra = document.get("extra")
        if extra is None:
            extra = document["extra"] = {}
        if not isinstance(extra, dict):
            raise BridgeError("editor JSON extra must be an object to set a workflow name")
        extra[WORKFLOW_TITLE] = name[:256]
    return {"op": "submit", "id": ident, "graph": object_json(read_file(graph, MAX_COMMAND)), "editor": document}


def build_workflow_submit(ident, graph_path, binds):
    graph = object_json(read_file(graph_path, POLICY.max_graph_bytes))
    if len(binds) > POLICY.max_media:
        raise BridgeError("too many workflow media bindings")
    media, total = {}, 0
    for spec in binds:
        binding, sep, path = spec.partition('=')
        alias, colon, format = binding.partition(':')
        if not (sep and colon and path) or alias in media:
            raise BridgeError("expected a unique --media ALIAS:FORMAT=FILE")
        workflow_input_filename(ident, alias, format)
        raw = read_file(path, media_limit(format))
        total += len(raw)
        if total > MAX_TOTAL_MEDIA:
            raise BridgeError("workflow media exceeds total byte limit")
        media[alias] = {"format": format, "data": base64.b64encode(raw).decode("ascii")}
    return {"op": "workflow-submit", "id": ident, "graph": graph, "media": media}


def save_asset(result, path):
    from .common import GEOMETRY_FORMATS
    from .geometry_assets import validate_geometry_asset

    data = result.get("data")
    if not isinstance(data, str):
        raise BridgeError("relay did not return an asset")
    try:
        image = base64.b64decode(data, validate=True)
    except ValueError:
        raise BridgeError("relay returned invalid base64") from None
    if not image or len(image) > MAX_ASSET:
        raise BridgeError("asset size is invalid")
    fmt = result.get("format")
    if isinstance(fmt, str) and fmt in GEOMETRY_FORMATS:
        if Path(path).suffix.lower() != f'.{fmt}':
            raise BridgeError(f"3D output requires a .{fmt} filename")
        write_new(path, validate_geometry_asset(image, fmt))
    elif fmt == "mp4":
        if Path(path).suffix.lower() != '.mp4':
            raise BridgeError("video output requires an .mp4 filename")
        write_new(path, clean_mp4(image, profile=workflow_video_profile(clip_info(image))))
    elif "format" in result:
        raise BridgeError("unknown output format")
    else:
        write_new(path, clean_png(image))


async def smoke(http, args):
    # Starts the real bridge on an ephemeral loopback port and uses your running ComfyUI.
    worker = Worker(args.comfy, http)
    await worker.probe()
    op_token, worker_token = secrets.token_hex(32), secrets.token_hex(32)
    relay = Relay(op_token, worker_token)
    examples = Path(__file__).resolve().parent.parent / "examples"
    async with serve_app(relay.app) as base:
        task = asyncio.create_task(worker.serve(base, worker_token))
        try:
            async with asyncio.timeout(10):
                while relay.peer is None or not relay.peer.ready:
                    if task.done():
                        task.result()
                        raise BridgeError("worker stopped before connecting")
                    await asyncio.sleep(.05)
            ping = checked(await invoke(http, base, op_token, {"op": "ping"}))
            if ping.get("state") != "online":
                raise BridgeError("worker did not report online")
            ident = str(uuid4())
            print(f"Job ID: {ident}", file=sys.stderr)
            cmd = build_submit(ident, examples / "smoke-api.json", examples / "smoke-editor.json", "Проверка Comfy Bridge")
            show(checked(await invoke(http, base, op_token, cmd)))
            async with asyncio.timeout(args.wait):
                while True:
                    job = checked(await invoke(http, base, op_token, {"op": "status", "id": ident}))
                    if job.get("state") == "completed":
                        break
                    if job.get("state") not in {"pending", "in_progress"}:
                        raise BridgeError(f"smoke job ended with state {job.get('state')}")
                    await asyncio.sleep(.5)
            image = checked(await invoke(http, base, op_token, {"op": "asset", "id": ident}))
            save_asset(image, args.out)
            show({**job, "saved_to": str(args.out)})
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


async def run_oidc_worker(worker, base, oidc, *, login=browser_login):
    monitor = asyncio.create_task(worker.monitor())
    try:
        while True:
            grant = await login(oidc)
            try:
                while True:
                    await worker.serve(base, grant.access, oidc=True,
                                       renew_at=grant.renew_at, monitor_progress=False)
                    if time.time() >= grant.deadline:
                        print("12-hour worker sign-in ended; please sign in again.", flush=True)
                        break
                    try:
                        grant = await oidc.renew(grant)
                    except BridgeError:
                        # The IdP may already have consumed the old token even if
                        # the response was lost. Never retry a rotating credential.
                        print("Worker sign-in could not be renewed; please sign in again.", flush=True)
                        break
            finally:
                del grant
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor


async def run(args):
    if args.command == "init":
        args.dir.mkdir(mode=0o700)
        for role in ("operator", "worker"):
            write_new(args.dir / f"{role}.token", (secrets.token_hex(32) + "\n").encode())
        print("Created operator.token and worker.token; keep the operator token on the relay host.")
        return
    if args.command == "relay":
        app = Relay(access_token(args.operator_token_file), access_token(args.worker_token_file)).app
        async with serve_app(app, args.host, args.port) as base:
            print(f"Relay listening at {base}", flush=True)
            await asyncio.Event().wait()
        return
    async with session() as http:
        if args.command == "inspect":
            worker = Worker(args.comfy, http)
            show(await worker.handle({"op": "capabilities"}))
        elif args.command == "worker":
            enabled = args.dependency_catalog is not None or args.allow_runtime_models
            if enabled != bool(args.models_dir or args.custom_nodes_dir):
                raise BridgeError("enable dependency install with a catalog or runtime model opt-in and explicit local install directory")
            if args.reload_dependency_catalog and args.dependency_catalog is None:
                raise BridgeError("catalog reload requires --dependency-catalog")
            installer = Installer(args.dependency_catalog, args.models_dir, args.custom_nodes_dir,
                                  reload_catalog=args.reload_dependency_catalog,
                                  allow_runtime_models=args.allow_runtime_models) if enabled else None
            worker = Worker(args.comfy, http, installer=installer, video_enabled=args.enable_vace,
                            workflow_enabled=args.enable_workflow_submit, geometry_enabled=args.enable_geometry)
            base = origin(args.relay or (LOCAL_RELAY if args.token_file else RELAY))
            await worker.probe()
            try:
                if loopback(urlsplit(base).hostname):
                    await worker.serve(base, access_token(args.token_file))
                else:
                    if base != RELAY or args.token_file:
                        raise BridgeError("public worker sign-in requires Authentik on the configured Comfy Bridge")
                    await run_oidc_worker(worker, base, await OIDC.discover(http))
            finally:
                if worker.dependency_task is not None and not worker.dependency_task.done():
                    worker.dependency_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await worker.finish_dependencies()
        elif args.command == "smoke":
            if args.out.exists() or args.out.is_symlink():
                raise BridgeError("choose a new output file; existing files are not overwritten")
            await smoke(http, args)
        elif args.command == "ctl":
            base = origin(args.relay)
            op, ident = args.op, args.id
            if op == "submit":
                if not args.graph or not args.editor:
                    raise BridgeError("submit requires --graph and --editor")
                ident = ident or str(uuid4())
                name = args.name or Path(args.editor).stem.removesuffix("-editor").replace("_", " ")
                cmd = build_submit(ident, args.graph, args.editor, name)
            elif op == "workflow-submit":
                if not args.graph or args.editor or args.name:
                    raise BridgeError("workflow-submit requires --graph; it does not accept or save editor data")
                ident = ident or str(uuid4())
                cmd = build_workflow_submit(ident, args.graph, args.media)
            elif op == "vace-submit":
                if not args.clip or not args.reference or not args.prompt:
                    raise BridgeError("vace-submit requires --clip, --reference and --prompt")
                ident = ident or str(uuid4())
                clip = clean_mp4(read_file(args.clip, MAX_VIDEO_INPUT))
                cmd = {"op": op, "id": ident, "clip": base64.b64encode(clip).decode("ascii"),
                       "reference": base64.b64encode(read_file(args.reference, MAX_VIDEO_REFERENCE)).decode("ascii"),
                       "prompt": args.prompt}
            else:
                cmd = {"op": {"watch": "status", "deps-watch": "deps-status"}.get(op, op)}
                if op not in NO_JOB_OPS:
                    cmd["id"] = ident
                if op == "deps-install":
                    ident = cmd["id"] = ident or str(uuid4())
                    cmd["package"] = args.package
                if op == "deps-install-model":
                    if not args.model_descriptor or args.package:
                        raise BridgeError("deps-install-model requires --model-descriptor (not --package)")
                    ident = cmd["id"] = ident or str(uuid4())
                    cmd["model"] = object_json(read_file(args.model_descriptor, 4096))
                if op == "asset":
                    if not args.out:
                        raise BridgeError("asset requires --out")
                    cmd["asset"] = args.index
            command_json(wire(cmd))
            if op in ("submit", "workflow-submit", "deps-install", "deps-install-model", "vace-submit"):
                print(f"Job ID: {ident}", file=sys.stderr)
            token = access_token(args.token_file)
            previous = None
            retries = 0
            while True:
                try:
                    result = await invoke(http, base, token, cmd)
                except BridgeError as exc:
                    if (op != 'deps-watch' or retries >= 24 or not str(exc).startswith(
                            ('relay HTTP 409', 'relay HTTP 502', 'relay HTTP 503', 'relay HTTP 504', 'relay request failed'))):
                        raise
                    retries += 1
                    await asyncio.sleep(5)
                    continue
                retries = 0
                if op == 'deps-watch' and isinstance(result.get('progress'), dict):
                    progress = result['progress'].copy()
                    value, total = progress.get('value'), progress.get('max')
                    if type(value) is int and type(total) is int and 0 <= value <= total and total > 0:
                        progress['percent'] = 100 if value == total else min(99.9, round(100 * value / total, 1))
                        if progress.get('phase') == 'downloading':
                            now = time.monotonic()
                            if previous is not None and value > previous[0] and now > previous[1]:
                                speed = (value - previous[0]) / (now - previous[1])
                                progress['bytes_per_second'] = round(speed)
                                progress['eta_seconds'] = round((total - value) / speed)
                            previous = (value, now)
                        result = result | {'progress': progress}
                if op == "asset" and not result.get("error"):
                    save_asset(result, args.out)
                show(result)
                checked(result)
                if op not in {'watch', 'deps-watch'} or result.get("state") not in {"pending", "in_progress"}:
                    return
                await asyncio.sleep(5 if op == 'deps-watch' else 1)


def parser():
    root = argparse.ArgumentParser(description="Private ComfyUI relay and worker")
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="create two private role tokens")
    init.add_argument("-dir", "--dir", type=Path, required=True)
    relay = sub.add_parser("relay", help="run the relay on loopback")
    relay.add_argument("--host", default="127.0.0.1")
    relay.add_argument("--port", type=int, default=8765)
    relay.add_argument("-operator-token-file", "--operator-token-file", required=True)
    relay.add_argument("-worker-token-file", "--worker-token-file", required=True)
    worker = sub.add_parser("worker", help="connect the running local ComfyUI to the relay")
    worker.add_argument("-relay", "--relay", help="default: public Authentik relay (loopback when using a token file)")
    worker.add_argument("-comfy", "--comfy", default=LOCAL_COMFY)
    worker.add_argument("-token-file", "--token-file")
    worker.add_argument("--dependency-catalog", type=Path, help="owner-approved local package catalog (opt-in)")
    worker.add_argument("--reload-dependency-catalog", action="store_true", help="read the local catalog per list/admission")
    worker.add_argument("--allow-runtime-models", action="store_true", help="allow pinned safetensors descriptors under the local models root")
    worker.add_argument("--models-dir", type=Path, help="local ComfyUI models root")
    worker.add_argument("--custom-nodes-dir", type=Path, help="local ComfyUI custom_nodes root")
    worker.add_argument("--enable-vace", action="store_true", help="opt in to the fixed short Wan VACE video profile")
    worker.add_argument("--enable-workflow-submit", action="store_true", help="opt in to reviewed declarative workflow graphs")
    worker.add_argument("--enable-geometry", action="store_true", help="opt in to reviewed single-image GLB/SPZ workflows (requires --enable-workflow-submit)")
    inspect = sub.add_parser("inspect", help="read local ComfyUI capabilities without a relay or token")
    inspect.add_argument("--comfy", default=LOCAL_COMFY)
    ctl = sub.add_parser("ctl", help="send an operator command")
    ctl.add_argument("-relay", "--relay", default=LOCAL_RELAY)
    ctl.add_argument("-token-file", "--token-file")
    ctl.add_argument("-op", "--op", default="ping", choices=sorted(OPS | {"watch", "deps-watch"}))
    for flag in ("id", "graph", "editor", "out"):
        ctl.add_argument("-" + flag, "--" + flag)
    ctl.add_argument("--name", help="display name for a submitted workflow (default: editor filename)")
    ctl.add_argument("--media", action="append", default=[], metavar="ALIAS:FORMAT=FILE",
                     help="inline png, jpeg or mp4 binding for workflow-submit (repeatable)")
    ctl.add_argument("--package", help="ID from the worker's local catalog for deps-install")
    ctl.add_argument("--model-descriptor", type=Path, help="pinned model descriptor JSON for deps-install-model")
    ctl.add_argument("--clip", type=Path, help="normalized silent H.264 MP4 for vace-submit")
    ctl.add_argument("--reference", type=Path, help="768x432 JPEG for vace-submit")
    ctl.add_argument("--prompt", help="wardrobe edit prompt for vace-submit")
    ctl.add_argument("-index", "--index", type=int, default=0)
    local = sub.add_parser("smoke", help="test the whole bridge against your running ComfyUI")
    local.add_argument("--comfy", default=LOCAL_COMFY)
    local.add_argument("--out", type=Path, default=Path("comfy-bridge-smoke.png"))
    local.add_argument("--wait", type=int, default=60)
    return root


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        asyncio.run(run(parser().parse_args()))
    except KeyboardInterrupt:
        return 130
    except (BridgeError, OSError, ValueError, TimeoutError) as exc:
        print(f"comfy-bridge: {str(exc) or 'operation timed out'}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
