"""Worker-side bounded media preparation and pinned local registry validation."""

import asyncio
import io
from dataclasses import dataclass
from types import MappingProxyType

from PIL import Image, ImageOps

from .common import MAX_ASSET, MAX_VIDEO_INPUT, BridgeError, object_json, wire
from .geometry_workflows import GEOMETRY_MODULES, compile_geometry
from .video import (
    WORKFLOW_MAX_FPS, WORKFLOW_MAX_FRAMES, WORKFLOW_MAX_SIDE, WORKFLOW_SHORT_SIDE,
    checked_decode, clip_info, decode_media, workflow_video_profile,
)
from .workflows import REVIEWED_NODES, WorkflowMedia, WorkflowPolicy, compile_workflow_profile, workflow_input_filename

COMFY_VERSION = '0.48.0'
POLICY = WorkflowPolicy(max_media=4, max_frames=WORKFLOW_MAX_FRAMES, max_fps=WORKFLOW_MAX_FPS,
                        max_pixel_frames=WORKFLOW_MAX_SIDE * WORKFLOW_SHORT_SIDE * WORKFLOW_MAX_FRAMES)
MAX_STILL = 2 << 20
MAX_TOTAL_MEDIA = 7 << 20
MAX_CLIPS = 2
MIME = MappingProxyType({'png': 'image/png', 'jpeg': 'image/jpeg', 'mp4': 'video/mp4'})
OutputProfile = tuple[int, int, int, int | None]

# /object_info python_module is the registration's RELATIVE_PYTHON_MODULE
# (or 'nodes' for built-ins), not the Python import object's __module__.
CORE_MODULES = MappingProxyType({
    **dict.fromkeys(('CLIPTextEncode', 'ConditioningZeroOut', 'EmptyImage', 'UNETLoader', 'CLIPLoader',
                     'VAELoader', 'LoraLoader', 'KSampler', 'VAEDecode', 'VAEDecodeTiled', 'VAEEncode',
                     'VAEEncodeTiled', 'ImageScale', 'LoadImage', 'SaveImage'), 'nodes'),
    'PrimitiveStringMultiline': 'comfy_extras.nodes_primitive',
    'ReferenceMultiLatent': 'comfy_extras.nodes_edit_model',
    'EmptyFlux2LatentImage': 'comfy_extras.nodes_flux',
    'ModelSamplingSD3': 'comfy_extras.nodes_model_advanced',
    'ImageCrop': 'comfy_extras.nodes_images',
    **dict.fromkeys(('SolidMask', 'FeatherMask', 'ImageCompositeMasked', 'ImageToMask'), 'comfy_extras.nodes_mask'),
    'Canny': 'comfy_extras.nodes_canny',
    **dict.fromkeys(('LoadVideo', 'GetVideoComponents', 'CreateVideo', 'SaveVideo'), 'comfy_extras.nodes_video'),
    **dict.fromkeys(('WanVaceToVideo', 'TrimVideoLatent'), 'comfy_extras.nodes_wan'),
})


async def require_core_registry(request, graph, *, geometry=False):
    # The input is already compiled; routes are fixed and data is never exposed to the operator.
    (sc, sr), (nc, nr) = await asyncio.gather(request('GET', '/system_stats', limit=256 << 10),
                                              request('GET', '/object_info', limit=16 << 20))
    stats = (await asyncio.to_thread(object_json, sr)).get('system') if sc == 200 else None
    if not isinstance(stats, dict) or stats.get('comfyui_version') != COMFY_VERSION:
        raise BridgeError(f'declarative workflows require local ComfyUI {COMFY_VERSION}')
    if nc != 200:
        raise BridgeError('could not verify the local core node registry')
    registry = await asyncio.to_thread(object_json, nr)
    for kind in sorted({node['class_type'] for node in graph.values()}):
        item = registry.get(kind)
        module = (GEOMETRY_MODULES.get(kind) if geometry else None) or CORE_MODULES.get(kind)
        if (module is None or not isinstance(item, dict) or item.get('name') != kind
                or item.get('python_module') != module or item.get('api_node', False) is not False):
            raise BridgeError(f'local registry is missing the reviewed core class {kind}')


def media_limit(format):
    return MAX_VIDEO_INPUT if format == 'mp4' else MAX_STILL


def normalize_still(raw, format, limit, *, expected=None):
    try:
        pillow_format = {'png': 'PNG', 'jpeg': 'JPEG'}[format]
        with Image.open(io.BytesIO(raw), formats=(pillow_format,)) as original:
            w, h = original.size
            if (not 1 <= w <= POLICY.max_width or not 1 <= h <= POLICY.max_height
                    or w * h > POLICY.max_pixels or getattr(original, 'is_animated', False)):
                raise ValueError('image shape')
            image = ImageOps.exif_transpose(original).convert('RGBA' if format == 'png' else 'RGB')
            w, h = image.size
            if expected is not None and (w, h) != expected:
                raise ValueError('image shape')
            image.info.clear()
            output = io.BytesIO()
            image.save(output, format=pillow_format, **({'quality': 94} if format == 'jpeg' else {}))
    except (ValueError, SyntaxError, OSError, Image.DecompressionBombError):
        raise BridgeError('invalid bounded workflow still or unexpected dimensions') from None
    if output.tell() > limit:
        raise BridgeError('normalized workflow still exceeds byte limit')
    return output.getvalue(), WorkflowMedia(format, w, h)


@dataclass(frozen=True)
class WorkflowPlan:
    graph: dict
    output: str
    profile: OutputProfile | None
    uploads: tuple[tuple[str, bytes, str], ...]
    geometry_format: str | None = None


def prepare_workflow(cmd, *, geometry_enabled=False):
    if cmd.keys() - {'op', 'id', 'graph', 'media'}:
        raise BridgeError('unexpected declarative workflow field')
    graph, ident = cmd['graph'], cmd['id']
    if type(graph) is not dict or not 1 <= len(graph) <= POLICY.max_nodes or len(wire(graph)) > POLICY.max_graph_bytes:
        raise BridgeError('workflow graph exceeds worker limits or is empty')
    manifest = cmd.get('media', {})
    if type(manifest) is not dict or len(manifest) > POLICY.max_media:
        raise BridgeError('invalid workflow media manifest size')
    geometry = any(isinstance(n, dict) and n.get('class_type') == 'SaveGLB' for n in graph.values())
    if geometry and not geometry_enabled:
        raise BridgeError('3D workflows are disabled on this worker')
    if geometry and (len(manifest) != 1 or any(
        not isinstance(item, dict) or item.get('format') not in ('png', 'jpeg') for item in manifest.values()
    )):
        raise BridgeError('3D workflows require exactly one PNG or JPEG input')
    packed, total, clips = [], 0, 0
    for alias, item in manifest.items():
        if type(item) is not dict or item.keys() != {'format', 'data'} or type(item['format']) is not str:
            raise BridgeError('expected a typed inline workflow media binding')
        format = item['format']
        name = workflow_input_filename(ident, alias, format)
        maximum = media_limit(format)
        value = item['data']
        if type(value) is not str or not value.isascii() or not 1 <= len(value) <= 4 * ((maximum + 2) // 3):
            raise BridgeError('workflow media exceeds byte limits or is not inline base64')
        try:
            raw = decode_media(value, maximum)
        except BridgeError:
            raise BridgeError('invalid base64 workflow media or decoded byte limit exceeded') from None
        total += len(raw)
        clips += format == 'mp4'
        if total > MAX_TOTAL_MEDIA or clips > MAX_CLIPS:
            raise BridgeError('workflow media exceeds total byte or clip limits')
        packed.append((alias, name, format, raw, maximum))

    descriptors, uploads, normalized_size = {}, [], 0
    for alias, name, format, raw, maximum in packed:
        if format == 'mp4':
            info = workflow_video_profile(clip_info(raw))
            normalized = checked_decode(raw, normalize=True, profile=info, byte_limit=maximum)
            asset = WorkflowMedia('mp4', *info)
        else:
            normalized, asset = normalize_still(raw, format, maximum)
        normalized_size += len(normalized)
        if normalized_size > MAX_TOTAL_MEDIA:
            raise BridgeError('normalized workflow media exceeds total byte limit')
        descriptors[alias] = asset
        uploads.append((name, normalized, MIME[format]))

    if geometry:
        compiled, output, geometry_format = compile_geometry(graph, ident, descriptors)
        return WorkflowPlan(compiled, output, None, tuple(uploads), geometry_format)
    compiled, output, profile = compile_workflow_profile(graph, ident, media=descriptors, policy=POLICY)
    if not {n for n, _, _ in uploads} <= {value for node in compiled.values() for key, value in node['inputs'].items()
                                         if key in ('file', 'image') and isinstance(value, str)}:
        raise BridgeError('workflow declared unused media')
    if compiled[output]['class_type'] == 'SaveVideo':
        profile = workflow_video_profile(profile)
    elif profile[2] != 1:
        raise BridgeError('workflow SaveImage must produce exactly one still')
    return WorkflowPlan(compiled, output, profile, tuple(uploads))


def normalize_workflow_output(raw, profile):
    if profile[3] is None:
        return normalize_still(raw, 'png', MAX_ASSET, expected=profile[:2])[0]
    return checked_decode(raw, normalize=True, profile=profile, byte_limit=MAX_ASSET)


def capability():
    return {'enabled': True, 'comfyui_version': COMFY_VERSION,
            'reviewed_nodes': sorted(REVIEWED_NODES & CORE_MODULES.keys()),
            'max_video_frames': WORKFLOW_MAX_FRAMES, 'max_video_fps': WORKFLOW_MAX_FPS,
            'video_max_sides': [WORKFLOW_MAX_SIDE, WORKFLOW_SHORT_SIDE], 'max_media': POLICY.max_media}
