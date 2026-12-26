"""Bounded, opt-in inventory of the running loopback ComfyUI API."""

import asyncio
import json
import re

from .common import NODES, BridgeError, object_json

HEADER = 'X-Comfy-Bridge-Capabilities'
SCHEMA = '1'
MODEL_FOLDERS = frozenset({
    'audio_encoders', 'background_removal', 'checkpoints', 'clip', 'clip_vision', 'controlnet', 'diffusion_models',
    'geometry_estimation', 'latent_upscale_models', 'loras', 'mlx', 'sam', 'sam2', 'text_encoders',
    'unet', 'upscale_models', 'vae', 'vae_approx', 'video_models',
})
NODE_NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_. +()\[\]-]{0,127}', re.ASCII)
WEIGHT_NAME = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_. +()\[\]-]{0,171}\.(?:safetensors|gguf|ckpt|pt|pth|bin|npz|onnx|mlmodel|sft)', re.ASCII | re.IGNORECASE)
VERSION = re.compile(r'[0-9][A-Za-z0-9.+-]{0,63}', re.ASCII)
VIDEO = re.compile(r'video|animatediff|\bltx|ltxv|videocombine|temporal|wan[iv0-9]|frameinterp|rife', re.I)
AUDIO = re.compile(r'audio|musicgen|ace.?step|stable.?audio|waveform|vocoder|speech', re.I)
GEOMETRY = re.compile(r'\b3d|hunyuan3d|tripo|mesh|point.?cloud|gaussian.?splat', re.I)
OPTICAL = re.compile(r'segment|sam2|depth.?anything|pose|optical.?flow|reframe|object.?detect', re.I)


def system_summary(data):
    source = data.get('system')
    source = source if isinstance(source, dict) else {}
    result = {}
    for key in ('os', 'comfyui_version', 'ram_total', 'ram_free'):
        val = source.get(key)
        if key == 'os' and val in ('darwin', 'linux', 'nt', 'posix', 'win32'):
            result[key] = val
        elif key == 'comfyui_version' and isinstance(val, str) and VERSION.fullmatch(val):
            result[key] = val
        elif key.startswith('ram_') and type(val) is int and 0 <= val < 1 << 60:
            result[key] = val
    devices = []
    items = data.get('devices')
    if isinstance(items, list):
        for item in items[:16]:
            if not isinstance(item, dict) or item.get('type') not in ('mps', 'cpu', 'cuda', 'xpu', 'hip', 'rocm', 'directml', 'privateuseone', 'npu', 'mlu'):
                continue
            device = {'type': item['type']}
            for k in ('vram_total', 'vram_free'):
                v = item.get(k)
                if type(v) is int and 0 <= v < 1 << 60:
                    device[k] = v
            devices.append(device)
    return result, devices


def node_summary(data):
    registered, external, video, audio, geometry, vision = [], [], [], [], [], []
    valid = sorted((key, node) for key, node in data.items() if NODE_NAME.fullmatch(key) and isinstance(node, dict))
    for key, node in valid[:4096]:
        registered.append(key)
        category = node.get('category')
        category = category[:192] if isinstance(category, str) else ''
        if node.get('api_node') is True or category.lower().startswith(('api node', 'partners/')):
            external.append(key)
            continue
        hint = key + ' ' + category
        for pattern, result in ((VIDEO, video), (AUDIO, audio), (GEOMETRY, geometry), (OPTICAL, vision)):
            if pattern.search(hint):
                result.append(key)
    return dict(registered=registered, registered_count=len(valid), truncated=len(valid) > len(registered),
                video_candidates=video, audio_candidates=audio, geometry_candidates=geometry,
                vision_candidates=vision, external_api=external)


def model_names(values):
    names = set()
    for value in values:
        if not isinstance(value, str) or not 1 <= len(value) <= 480 or ':' in value or value.startswith(('/', '\\')):
            continue
        parts = re.split(r'[/\\]', value)
        if any(part in ('', '.', '..') for part in parts) or not WEIGHT_NAME.fullmatch(parts[-1]):
            continue
        names.add(parts[-1])
    return sorted(names, key=lambda x: (x.casefold(), x))


async def inventory(request):
    unavailable = []

    async def get(path, limit, kind):
        try:
            async with asyncio.timeout(4):
                code, raw = await request('GET', path, limit=limit)
                if code == 200:
                    if kind is dict:
                        return await asyncio.to_thread(object_json, raw)
                    value = json.loads(raw)
                    if isinstance(value, list):
                        return value
        except (BridgeError, TimeoutError, ValueError, RecursionError):
            pass
        unavailable.append(path)
        return None

    stats, nodes, folders = await asyncio.gather(get('/system_stats', 256 << 10, dict),
                                                 get('/object_info', 16 << 20, dict),
                                                 get('/models', 128 << 10, list))
    system, devices = system_summary(stats or {})
    selected = sorted(MODEL_FOLDERS.intersection(x for x in folders or [] if isinstance(x, str)))
    missing = []
    models = {}
    raw_models = await asyncio.gather(*(get('/models/' + f, 512 << 10, list) for f in selected))
    for folder, raw in zip(selected, raw_models):
        if raw is not None:
            candidates = model_names(raw)
            if len(candidates) > 512:
                missing.append(folder)
            models[folder] = candidates[:512]
    return {'system': system, 'devices': devices, 'nodes': node_summary(nodes or {}), 'models': models,
            'truncated_model_folders': missing, 'unavailable': sorted(unavailable),
            'bridge': {'allowed_nodes': sorted(NODES), 'output_formats': ['png']}}
