import base64
import io
import ipaddress
import json
import math
import os
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import aiohttp
from PIL import Image

MAX_COMMAND = 12 << 20
MAX_ASSET = 12 << 20
MAX_REPLY = 17 << 20
UUID = re.compile(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.ASCII)
TOKEN = re.compile(r"[0-9a-f]{64}", re.ASCII)
NODE = re.compile(r"[0-9]+(?::[0-9]+)*", re.ASCII)
MODEL = re.compile(r"[a-zA-Z0-9_.-]+\.safetensors", re.ASCII)
ASSET = re.compile(r"image_[0-9]+_[0-9]+_\.png", re.ASCII)
MODELS = {"UNETLoader": "unet_name", "CLIPLoader": "clip_name", "VAELoader": "vae_name"}
NODES = {
    "CLIPTextEncode", "ConditioningZeroOut", "ReferenceMultiLatent",
    "PrimitiveStringMultiline", "EmptyFlux2LatentImage", "KSampler", "VAEDecode",
    "ImageCrop", "ImageScale", "SolidMask", "FeatherMask", "ImageCompositeMasked",
    "EmptyImage", "SaveImage", "LoadImageBase64Nak", *MODELS,
}
LIMITS = {"width": 2048, "height": 2048, "batch_size": 1, "steps": 40, "resolution.megapixels": 2}
PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", re.ASCII)
DEPS_HEADER = "X-Comfy-Bridge-Dependencies"
RUNTIME_MODEL_HEADER = "X-Comfy-Bridge-Runtime-Models"
VIDEO_HEADER = "X-Comfy-Bridge-Vace"
WORKFLOW_HEADER = "X-Comfy-Bridge-Workflow"
GEOMETRY_HEADER = "X-Comfy-Bridge-Geometry"
GEOMETRY_FORMATS = frozenset({"glb", "spz"})
MAX_VIDEO_INPUT = 4 << 20
MAX_VIDEO_REFERENCE = 1 << 20
DEPS_OPS = {"deps-list", "deps-install", "deps-install-model", "deps-status"}
NO_JOB_OPS = {"ping", "capabilities", "deps-list"}
OPS = NO_JOB_OPS | DEPS_OPS | {"submit", "vace-submit", "workflow-submit", "status", "cancel", "asset"}
WORKFLOW_TITLE = "comfy_bridge_title"


class BridgeError(Exception):
    pass


def loopback(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def origin(value, local_only=False):
    try:
        parsed = urlsplit(value)
        host, port = parsed.hostname, parsed.port
        if (host and parsed.username is None and parsed.password is None
                and parsed.path in {"", "/"} and "?" not in value and "#" not in value
                and not any(c.isspace() or ord(c) < 32 for c in value) and "\\" not in value
                and not parsed.netloc.endswith(":") and port != 0
                and (parsed.scheme == "https" or (parsed.scheme == "http" and loopback(host)))
                and (not local_only or loopback(host))):
            return f"{parsed.scheme}://{parsed.netloc}"
    except ValueError:
        pass
    raise BridgeError("expected an HTTPS origin or an explicit loopback HTTP address")


def wire(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


def object_json(raw):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("duplicate key")
        return data

    def reject_constant(value):
        raise ValueError(value)

    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite number")
        return number

    try:
        data = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant, parse_float=finite_float)
        if isinstance(data, dict):
            return data
    except (ValueError, RecursionError):
        pass
    raise BridgeError("expected a JSON object")


def command_json(raw):
    data = object_json(raw)
    op = data.get("op")
    if not isinstance(op, str) or op not in OPS:
        raise BridgeError("unknown command")
    keys = {"op"}
    if op not in NO_JOB_OPS:
        keys.add("id")
        ident = data.get("id")
        if not isinstance(ident, str) or not UUID.fullmatch(ident):
            raise BridgeError("invalid job ID")
    if op == "submit":
        keys |= {"graph", "editor"}
        if not isinstance(data.get("graph"), dict) or not isinstance(data.get("editor"), dict):
            raise BridgeError("submit requires API and editor graphs")
    if op == "workflow-submit":
        keys |= {"graph", "media"}
        if type(data.get("graph")) is not dict or type(data.get("media", {})) is not dict:
            raise BridgeError("workflow-submit requires an API graph and an optional inline media object")
    if op == "vace-submit":
        keys |= {"clip", "reference", "prompt"}
        for field, limit in (("clip", MAX_VIDEO_INPUT), ("reference", MAX_VIDEO_REFERENCE)):
            value = data.get(field)
            if not isinstance(value, str) or not 1 <= len(value) <= 4 * ((limit + 2) // 3) or not value.isascii():
                raise BridgeError("expected bounded inline MP4 and JPEG inputs")
        text = data.get("prompt")
        if (not isinstance(text, str) or not text.strip() or len(text) > 1600 or "embedding:" in text.casefold()
                or any(ord(c) < 32 and c not in "\n\t" for c in text)
                or any(0xd800 <= ord(c) <= 0xdfff for c in text)):
            raise BridgeError("expected bounded plain-text video prompt without embedding references")
    if op == "deps-install":
        keys.add("package")
        package = data.get("package")
        if not isinstance(package, str) or not PACKAGE.fullmatch(package):
            raise BridgeError("invalid local catalog package ID")
    if op == "deps-install-model":
        keys.add("model")
        model = data.get("model")
        if type(model) is not dict or len(wire(model)) > 4096:
            raise BridgeError("expected a bounded model descriptor")
    if op == "asset":
        keys.add("asset")
        idx = data.get("asset", 0)
        if type(idx) is not int or not 0 <= idx < 256:
            raise BridgeError("invalid asset index")
    if data.keys() - keys:
        raise BridgeError("unexpected command field")
    return data


def validate_editor(data):
    if (not isinstance(data, dict) or not isinstance(data.get("nodes"), list)
            or not data["nodes"] or not isinstance(data.get("links"), list)):
        raise BridgeError("expected editor JSON with nodes and links")


def workflow_path(editor, ident):
    extra = editor.get("extra")
    title = extra.get(WORKFLOW_TITLE) if isinstance(extra, dict) else None
    if not isinstance(title, str) or not title:
        return f"workflows/Remote/{ident}.json"
    # Normalize display text and allow only letters, numbers, and safe separators.
    title = unicodedata.normalize("NFC", title[:256])
    title = "".join(c if c.isalnum() or c in " _-–—" else " " for c in title)
    title = " ".join(title.split()).strip(" _-–—")
    title = title.encode("utf-8")[:120].decode("utf-8", errors="ignore").rstrip(" _-–—")
    if not title:
        return f"workflows/Remote/{ident}.json"
    return f"workflows/Remote/{title} — {ident[:8]}.json"


def validate_embedded(value):
    if not isinstance(value, str):
        raise BridgeError("only embedded JPEG/PNG inputs are permitted")
    header, _, payload = value.partition(",")
    fmt = {"data:image/png;base64": "PNG", "data:image/jpeg;base64": "JPEG"}.get(header)
    if not fmt or not payload or len(payload) > MAX_COMMAND:
        raise BridgeError("only embedded JPEG/PNG inputs are permitted")
    try:
        with Image.open(io.BytesIO(base64.b64decode(payload, validate=True)), formats=(fmt,)) as im:
            if not (1 <= im.width <= 4096 and 1 <= im.height <= 4096 and im.width * im.height <= 12_000_000):
                raise ValueError("invalid dimensions")
            if getattr(im, "is_animated", False):
                raise ValueError("animated image")
            im.verify()
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        raise BridgeError("embedded image is invalid or too large") from None


def graph_for_job(graph, ident):
    if (not isinstance(ident, str) or not UUID.fullmatch(ident)
            or not isinstance(graph, dict) or not 0 < len(graph) <= 256):
        raise BridgeError("expected a bounded ComfyUI API graph")
    result, saves = {}, []
    for key, node in graph.items():
        if (not isinstance(key, str) or len(key) > 80 or not NODE.fullmatch(key)
                or not isinstance(node, dict) or not isinstance(node.get("inputs"), dict)):
            raise BridgeError("invalid node ID or inputs")
        kind = node.get("class_type")
        if not isinstance(kind, str) or kind not in NODES:
            raise BridgeError("graph contains a node outside the worker allowlist")
        inputs = dict(node["inputs"])
        for field in inputs.keys() & LIMITS.keys():
            x = inputs[field]
            if type(x) not in {int, float} or not 0 < x <= LIMITS[field] or not math.isfinite(x):
                raise BridgeError("dimension, sampling, or batch input exceeds the worker limit")
        if kind == "LoadImageBase64Nak":
            if inputs.keys() != {"data"}:
                raise BridgeError("embedded image requires one data input")
            validate_embedded(inputs["data"])
        if kind in MODELS:
            name = inputs.get(MODELS[kind])
            if not isinstance(name, str) or not MODEL.fullmatch(name):
                raise BridgeError("model must be a local safetensors basename")
        if kind == "SaveImage":
            saves.append(key)
            inputs["filename_prefix"] = f"remote/{ident}/image_{key.replace(':', '0')}"
        result[key] = {"class_type": kind, "inputs": inputs}
    if len(saves) != 1:
        raise BridgeError("expected exactly one SaveImage output")
    return result, saves[0]


def clean_png(raw):
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG",)) as im:
            if (not 1 <= im.width <= 4096 or not 1 <= im.height <= 4096
                    or im.width * im.height > 8_500_000 or im.is_animated):
                raise ValueError("invalid image")
            image = im.convert("RGBA")
            image.info.clear()
            output = io.BytesIO()
            image.save(output, format="PNG")
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError):
        raise BridgeError("output is not a valid bounded PNG") from None
    if output.tell() > MAX_ASSET:
        raise BridgeError("output PNG exceeds limit")
    return output.getvalue()


async def bounded(stream, limit):
    out = bytearray()
    async for chunk in stream.iter_chunked(65536):
        out.extend(chunk)
        if len(out) > limit:
            raise BridgeError("body exceeds limit")
    return bytes(out)


def session():
    trace = aiohttp.TraceConfig()

    async def no_redirect(*_):
        raise BridgeError("HTTP redirects are not allowed")

    trace.on_request_redirect.append(no_redirect)
    return aiohttp.ClientSession(
        trust_env=False, cookie_jar=aiohttp.DummyCookieJar(), auto_decompress=False,
        headers={"Accept-Encoding": "identity"}, trace_configs=[trace],
        timeout=aiohttp.ClientTimeout(total=10, connect=5, sock_read=10),
    )


def read_file(path, limit):
    with Path(path).open("rb") as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise BridgeError("file exceeds limit")
    return data


def write_new(path, data):
    with open(path, "xb", opener=lambda p, flags: os.open(p, flags, 0o600)) as file:
        file.write(data)
