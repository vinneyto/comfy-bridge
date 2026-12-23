"""Pure compiler for a subset of the ComfyUI v0.48.0 API graph contract.

This is not a request handler or a sandbox. The worker must separately cap raw
request/media bytes, verify and stage normalized job-owned media, and verify
that the registered classes are the reviewed core implementations (not just
matching names). It must also enforce runtime resource limits and validate the
actual outputs. Static bounds here do not predict model/VRAM compatibility.
"""

import re
from collections.abc import Mapping, Set
from dataclasses import dataclass, fields, replace
from typing import Callable, Literal

from .common import BridgeError, NODE, UUID, wire


MediaFormat = Literal['png', 'jpeg', 'mp4']
_EXTENSIONS = {'png': 'png', 'jpeg': 'jpg', 'mp4': 'mp4'}
_MEDIA_NAME = re.compile(r'[a-z0-9][a-z0-9_-]{0,47}', re.ASCII)
_MODEL_NAME = re.compile(r'[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,170}\.safetensors', re.ASCII)
_PROMPT_SELECTOR = re.compile(r'embedding:|(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://|\b(?:data|file):',
                              re.IGNORECASE | re.ASCII)


def _matches(value, pattern, limit):
    return type(value) is str and len(value) <= limit and pattern.fullmatch(value) is not None


def _model_name(value):
    return _matches(value, _MODEL_NAME, 183) and '..' not in value


def _job(ident):
    if not _matches(ident, UUID, 36):
        raise BridgeError('invalid job ID')


def workflow_input_filename(ident: str, name: str, format: MediaFormat) -> str:
    """Return the exact basename a worker must stage in its ComfyUI input dir."""
    _job(ident)
    if not _matches(name, _MEDIA_NAME, 48) or type(format) is not str or format not in _EXTENSIONS:
        raise BridgeError('expected a job-local media name and PNG, JPEG or MP4 format')
    return f'bridge-{ident}-{name}.{_EXTENSIONS[format]}'


@dataclass(frozen=True, slots=True)
class WorkflowMedia:
    """Trusted descriptor of normalized media, not a byte or path validator.

    Stills must be nonanimated; MP4 must be normalized, silent, single-track
    H.264 with no external data references. Dimensions, frame count and fps
    must describe the decoded, staged content, not client-supplied headers.
    """

    format: MediaFormat
    width: int
    height: int
    frames: int = 1
    fps: float | None = None


@dataclass(frozen=True, slots=True)
class WorkflowPolicy:
    """Optional restrictions; none of these settings can broaden the schema."""

    max_graph_bytes: int = 64 << 10
    max_nodes: int = 64
    max_media: int = 16
    max_width: int = 2048
    max_height: int = 2048
    max_pixels: int = 2 << 20
    max_frames: int = 81
    max_pixel_frames: int = 1280 * 720 * 81
    max_fps: int = 60
    max_steps: int = 40
    max_total_steps: int = 120
    max_schedule_steps: int = 200
    allowed_nodes: frozenset[str] | None = None
    allowed_models: frozenset[str] | None = None

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name.startswith('max_'):
                if type(value) is not int or not 1 <= value <= field.default:
                    raise BridgeError(f'invalid workflow policy {field.name}')
            elif value is not None:
                if type(value) is not frozenset:
                    raise BridgeError(f'invalid workflow policy {field.name}')
                allowed = (value <= REVIEWED_NODES if field.name == 'allowed_nodes'
                           else all(_model_name(name) for name in value))
                if not allowed:
                    raise BridgeError(f'invalid workflow policy {field.name}')


@dataclass(frozen=True)
class _Rule:
    check: Callable | None = None
    link: str | None = None
    description: str = 'literal'


def _numeric(low, high, *, integer=False, stride=1):
    def check(value):
        return ((type(value) is int if integer else type(value) in (int, float))
                and low <= value <= high and (not integer or (value - low) % stride == 0))
    return _Rule(check, description=f'{"integer" if integer else "number"} in range {low}–{high}')


def _integer(low, high, stride=1):
    return _numeric(low, high, integer=True, stride=stride)


def _enum(*values):
    return _Rule(lambda value: type(value) is str and value in values,
                 description='one of the reviewed literal choices')


def _link(kind):
    return _Rule(link=kind)


def _prompt(value):
    return (type(value) is str and len(value) <= 4096 and value.count('(') <= 64
            and not _PROMPT_SELECTOR.search(value)
            and not any((ord(char) < 32 and char not in '\n\t') or 0xd800 <= ord(char) <= 0xdfff
                        for char in value))


_PROMPT = _Rule(_prompt, description='bounded plain text without embeddings or external selectors')
_MODEL = _Rule(_model_name, description='a local safetensors basename')
_BOOL = _Rule(lambda value: type(value) is bool, description='a boolean')
_PREFIX = _Rule(lambda value: type(value) is str and len(value) <= 256, description='a short string')
# Media is first checked as a short string, then resolved against typed bindings.
_MEDIA = _Rule(lambda value: type(value) is str and len(value) <= 100, description='named job-local media')
_DIMS = dict(width=_integer(1, 2048), height=_integer(1, 2048))
_DIMS_16 = dict(width=_integer(16, 2048, 16), height=_integer(16, 2048, 16))
_OFFSETS = dict(x=_integer(0, 2048), y=_integer(0, 2048))
_BATCH = _integer(1, 1)
_TILE = dict(overlap=_integer(0, 256, 32), temporal_size=_integer(8, 128, 4),
             temporal_overlap=_integer(4, 64, 4))
_REFERENCE_IMAGES = tuple(f'images.image{i}' for i in range(4))


@dataclass(frozen=True)
class _Node:
    outputs: tuple[str, ...]
    required: dict[str, _Rule]
    optional: dict[str, _Rule]


def _node(outputs, required, **optional):
    return _Node(tuple(outputs.split()), required, optional)


# Reviewed against v0.48.0 nodes.py and comfy_extras/{nodes_images,
# nodes_mask,nodes_flux,nodes_edit_model,nodes_primitive,nodes_model_advanced,
# nodes_canny,nodes_wan,nodes_video}.py. These are subsets, not discovered
# schemas. Unknown dynamic branches/extra fields fail closed. In particular:
# - ReferenceMultiLatent: four stills, no aspect-ratio-driven auto-resize.
# - ImageToMask: RGB (LoadImage alpha is available on its separate MASK slot).
# - CreateVideo/SaveVideo: silent/default color settings; no encoder options.
# - SaveVideo is a terminal sink here, even though upstream exposes a VIDEO slot.
_NODES = {
    'PrimitiveStringMultiline': _node('STRING', {'value': _PROMPT}),
    'CLIPTextEncode': _node('CONDITIONING', {'text': replace(_PROMPT, link='STRING'), 'clip': _link('CLIP')}),
    'ConditioningZeroOut': _node('CONDITIONING', {'conditioning': _link('CONDITIONING')}),
    'ReferenceMultiLatent': _node(
        'CONDITIONING CONDITIONING LATENT', {'positive': _link('CONDITIONING'),
                                             'resolution': _enum('keep resolution')},
        negative=_link('CONDITIONING'), vae=_link('VAE'), **dict.fromkeys(_REFERENCE_IMAGES, _link('IMAGE'))),
    'EmptyFlux2LatentImage': _node('LATENT', dict(**_DIMS_16, batch_size=_BATCH)),
    'EmptyImage': _node('IMAGE', dict(**_DIMS, batch_size=_BATCH, color=_integer(0, 0xffffff))),
    'UNETLoader': _node('MODEL', {'unet_name': _MODEL,
                                  'weight_dtype': _enum('default', 'fp8_e4m3fn', 'fp8_e4m3fn_fast', 'fp8_e5m2')}),
    'CLIPLoader': _node('CLIP', {'clip_name': _MODEL,
                                 'type': _enum('stable_diffusion', 'sd3', 'wan', 'flux2', 'flux3')},
                        device=_enum('default', 'cpu')),
    'VAELoader': _node('VAE', {'vae_name': _MODEL}),
    'LoraLoader': _node('MODEL CLIP', {'lora_name': _MODEL, 'model': _link('MODEL'), 'clip': _link('CLIP'),
                                       'strength_model': _numeric(-4, 4), 'strength_clip': _numeric(-4, 4)}),
    'ModelSamplingSD3': _node('MODEL', {'model': _link('MODEL'), 'shift': _numeric(0, 100)}),
    'KSampler': _node('LATENT', {'model': _link('MODEL'), 'positive': _link('CONDITIONING'),
                                 'negative': _link('CONDITIONING'), 'latent_image': _link('LATENT'),
                                 'seed': _integer(0, (1 << 64) - 1), 'steps': _integer(1, 40),
                                 'cfg': _numeric(0, 20), 'denoise': _numeric(0, 1),
                                 'sampler_name': _enum('euler', 'euler_ancestral', 'heun', 'dpmpp_2m',
                                                       'dpmpp_2m_sde', 'ddim', 'uni_pc', 'uni_pc_bh2'),
                                 'scheduler': _enum('normal', 'simple', 'sgm_uniform', 'karras', 'exponential',
                                                     'ddim_uniform', 'beta', 'linear_quadratic', 'kl_optimal')}),
    'VAEDecode': _node('IMAGE', {'samples': _link('LATENT'), 'vae': _link('VAE')}),
    'VAEDecodeTiled': _node('IMAGE', dict(samples=_link('LATENT'), vae=_link('VAE'),
                                          tile_size=_integer(64, 1024, 32), **_TILE)),
    'VAEEncode': _node('LATENT', {'pixels': _link('IMAGE'), 'vae': _link('VAE')}),
    'VAEEncodeTiled': _node('LATENT', dict(pixels=_link('IMAGE'), vae=_link('VAE'),
                                          tile_size=_integer(64, 1024, 64), **_TILE)),
    'ImageCrop': _node('IMAGE', dict(image=_link('IMAGE'), **_DIMS, **_OFFSETS)),
    'ImageScale': _node('IMAGE', dict(image=_link('IMAGE'), **_DIMS, crop=_enum('disabled', 'center'),
                                     upscale_method=_enum('nearest-exact', 'bilinear', 'area', 'bicubic', 'lanczos'))),
    'SolidMask': _node('MASK', dict(**_DIMS, value=_numeric(0, 1))),
    'FeatherMask': _node('MASK', dict(mask=_link('MASK'),
                                     **dict.fromkeys(('left', 'top', 'right', 'bottom'), _integer(0, 2048)))),
    'ImageCompositeMasked': _node('IMAGE', dict(destination=_link('IMAGE'), source=_link('IMAGE'),
                                                **_OFFSETS, resize_source=_BOOL), mask=_link('MASK')),
    'ImageToMask': _node('MASK', {'image': _link('IMAGE'), 'channel': _enum('red', 'green', 'blue')}),
    'Canny': _node('IMAGE', {'image': _link('IMAGE'), 'low_threshold': _numeric(0.01, 0.99),
                             'high_threshold': _numeric(0.01, 0.99)}),
    'LoadImage': _node('IMAGE MASK', {'image': _MEDIA}),
    'LoadVideo': _node('VIDEO', {'file': _MEDIA}),
    'GetVideoComponents': _node('IMAGE AUDIO FLOAT COMBO COMBO', {'video': _link('VIDEO')}),
    'WanVaceToVideo': _node('CONDITIONING CONDITIONING LATENT INT',
                           dict(positive=_link('CONDITIONING'), negative=_link('CONDITIONING'), vae=_link('VAE'),
                                **_DIMS_16, length=_integer(1, 81, 4), batch_size=_BATCH, strength=_numeric(0, 4)),
                           control_video=_link('IMAGE'), control_masks=_link('MASK'), reference_image=_link('IMAGE')),
    'TrimVideoLatent': _node('LATENT', {'samples': _link('LATENT'),
                                        'trim_amount': replace(_integer(0, 81), link='INT')}),
    'CreateVideo': _node('VIDEO', {'images': _link('IMAGE'), 'fps': replace(_numeric(1, 60), link='FLOAT')}),
    'SaveImage': _node('', {'images': _link('IMAGE')}, filename_prefix=_PREFIX),
    'SaveVideo': _node('', {'video': _link('VIDEO')}, filename_prefix=_PREFIX,
                       format=_enum('mp4'), **{'format.codec': _enum('h264')}),
}
REVIEWED_NODES = frozenset(_NODES)
_SAVE = {'SaveImage': 'image', 'SaveVideo': 'video'}
_DEFAULT_POLICY = WorkflowPolicy()


@dataclass(frozen=True)
class _Shape:
    width: int
    height: int
    frames: int = 1
    # Wan implicitly adds one 4-frame latent slice for its still reference.
    # Its conditioning/latent can carry this padding, but decoded media cannot
    # exceed the ordinary limit, so trim it before decoding at the max length.
    wan: bool = False


def _check_shape(shape, policy):
    width, height, frames = shape.width, shape.height, shape.frames
    if not (1 <= width <= policy.max_width and 1 <= height <= policy.max_height
            and width * height <= policy.max_pixels):
        raise BridgeError('workflow dimensions exceed policy')
    if not 1 <= frames <= policy.max_frames:
        raise BridgeError('workflow frame count exceeds policy')
    if width * height * frames > policy.max_pixel_frames:
        raise BridgeError('workflow pixel-frame volume exceeds policy')
    return shape


def _check_fps(fps, policy):
    if type(fps) not in (int, float) or not 1 <= fps <= policy.max_fps:
        raise BridgeError('workflow fps exceeds policy')
    return fps


def _media_bindings(media, ident, policy):
    if media is None:
        return {}
    if not isinstance(media, Mapping) or len(media) > policy.max_media:
        raise BridgeError('invalid job-local media manifest size')
    bindings = {}
    for name, asset in media.items():
        if type(asset) is not WorkflowMedia:
            raise BridgeError('expected typed job-local media descriptors')
        filename = workflow_input_filename(ident, name, asset.format)
        if any(type(field) is not int for field in (asset.width, asset.height, asset.frames)):
            raise BridgeError('expected integer job-local media dimensions and frame count')
        _check_shape(_Shape(asset.width, asset.height, asset.frames), policy)
        if asset.format == 'mp4':
            _check_fps(asset.fps, policy)
        elif asset.frames != 1 or asset.fps is not None:
            raise BridgeError('job-local PNG/JPEG must be a single still')
        bindings[name] = bindings[filename] = (filename, asset)
    return bindings


def _compile_inputs(node_id, kind, raw, classes, bindings, policy):
    schema = _NODES[kind]
    if (len(raw) > len(schema.required) + len(schema.optional)
            or schema.required.keys() - raw.keys() or raw.keys() - schema.required.keys() - schema.optional.keys()):
        raise BridgeError(f'node {node_id} has missing or unreviewed inputs')
    inputs, dependencies = {}, []
    for name, value in raw.items():
        rule = schema.required.get(name) or schema.optional[name]
        label = f'node {node_id} input {name}'
        if rule.link and (type(value) is list or rule.check is None):
            if (type(value) is not list or len(value) != 2 or not _matches(value[0], NODE, 80)
                    or type(value[1]) is not int or value[1] < 0):
                raise BridgeError(f'{label} needs a valid API link')
            source, slot = value
            if source not in classes:
                raise BridgeError(f'{label} references an unknown node')
            outputs = _NODES[classes[source]].outputs
            if slot >= len(outputs):
                raise BridgeError(f'{label} references an unknown output slot')
            if outputs[slot] != rule.link:
                raise BridgeError(f'{label} has the wrong output type')
            inputs[name] = [source, slot]
            dependencies.append(source)
        else:
            if not rule.check(value):
                raise BridgeError(f'{label} requires {rule.description}')
            if rule is _MODEL and policy.allowed_models is not None and value not in policy.allowed_models:
                raise BridgeError(f'{label} selects a model disabled by policy')
            if rule is _MEDIA:
                binding = bindings.get(value)
                if binding is None or (binding[1].format == 'mp4') != (kind == 'LoadVideo'):
                    raise BridgeError(f'{label} requires a declared job-local media input of the correct type')
                value = binding[0]
            inputs[name] = value
    return inputs, dependencies


def _topological_order(dependencies):
    active, done, order = set(), set(), []

    def visit(node):
        if node in active:
            raise BridgeError('workflow contains a cycle')
        if node not in done:
            active.add(node)
            for source in dependencies[node]:
                visit(source)
            active.remove(node)
            done.add(node)
            order.append(node)

    for node in dependencies:
        visit(node)
    return order


def _schedule(inputs, policy):
    steps, denoise = inputs['steps'], inputs['denoise']
    # v0.48.0 can build int(steps/denoise) sigmas, not just `steps`.
    if denoise == 0:
        schedule_steps = 0
    elif denoise > 0.9999:
        schedule_steps = steps
    elif denoise <= steps / (policy.max_schedule_steps + 1):
        raise BridgeError('workflow sampling schedule exceeds policy')
    else:
        schedule_steps = int(steps / denoise)
    extra = inputs['sampler_name'] in ('uni_pc', 'uni_pc_bh2') and denoise > 0
    if steps > policy.max_steps or schedule_steps + extra > policy.max_schedule_steps:
        raise BridgeError('workflow sampling exceeds policy')
    return steps


def _repeat_size(frames, target):
    # repeat_to_batch_size allocates complete repeats before slicing to target.
    return ((target + frames - 1) // frames) * frames


def _bound_graph(graph, order, bindings, policy):
    """Propagate nominal shape/scalars for reviewed operations, not VAE internals."""
    outputs, total_steps = {}, 0
    for ident in order:
        node = graph[ident]
        inputs = node['inputs']

        def get(name):
            source, slot = inputs[name]
            return outputs[source][slot]

        def checked(shape):
            return _check_shape(shape, policy)

        def dimensions(frames=1):
            return checked(_Shape(inputs['width'], inputs['height'], frames))

        result = ()
        match node['class_type']:
            case 'LoadImage' | 'LoadVideo':
                asset = bindings[inputs.get('file', inputs.get('image'))][1]
                shape = _Shape(asset.width, asset.height, asset.frames)
                if asset.format == 'mp4':
                    result = ((shape, asset.fps),)
                else:
                    # No-alpha LoadImage uses a blank 64x64 mask instead.
                    result = (shape, _Shape(max(64, shape.width), max(64, shape.height)))
            case 'EmptyImage' | 'SolidMask' | 'EmptyFlux2LatentImage':
                result = (dimensions(),)
            case 'ImageCrop':
                source = get('image')
                nominal = dimensions(source.frames)
                # v0.48.0 clamps the starting point, then slices (it does not pad).
                x, y = min(inputs['x'], source.width - 1), min(inputs['y'], source.height - 1)
                result = (replace(nominal, width=min(nominal.width, source.width - x),
                                  height=min(nominal.height, source.height - y)),)
            case 'ImageScale':
                result = (dimensions(get('image').frames),)
            case 'ImageToMask' | 'Canny':
                if node['class_type'] == 'Canny' and inputs['low_threshold'] >= inputs['high_threshold']:
                    raise BridgeError('Canny thresholds are out of order')
                result = (get('image'),)
            case 'FeatherMask':
                result = (checked(get('mask')),)
            case 'ImageCompositeMasked':
                dest, source = get('destination'), get('source')
                size = dest if inputs['resize_source'] else source
                # Resize runs before source truncation/repetition. Mask resize
                # and repetition also allocate at the source's spatial size.
                checked(replace(size, frames=_repeat_size(source.frames, dest.frames)))
                if 'mask' in inputs:
                    mask = checked(get('mask'))
                    checked(replace(size, frames=_repeat_size(mask.frames, dest.frames)))
                result = (dest,)
            case 'GetVideoComponents':
                shape, fps = get('video')
                result = (shape, None, fps, None, None)
            case 'CreateVideo':
                fps = get('fps') if type(inputs['fps']) is list else inputs['fps']
                result = ((checked(get('images')), _check_fps(fps, policy)),)
            case 'WanVaceToVideo':
                shape = dimensions(inputs['length'])
                if 'control_masks' in inputs:
                    checked(get('control_masks'))
                trim = int('reference_image' in inputs)
                result = (None, None, replace(shape, wan=True, frames=shape.frames + 4 * trim), trim)
            case 'TrimVideoLatent':
                shape = get('samples')
                trim = get('trim_amount') if type(inputs['trim_amount']) is list else inputs['trim_amount']
                if shape.wan:
                    shape = replace(shape, frames=shape.frames - 4 * trim)
                    if shape.frames < 1:
                        raise BridgeError('trim would remove every Wan latent frame')
                result = (shape,)
            case 'ReferenceMultiLatent':
                images = [get(name) for name in _REFERENCE_IMAGES if name in inputs]
                if images and ('vae' not in inputs or any(image.frames != 1 for image in images)):
                    raise BridgeError('ReferenceMultiLatent requires a VAE and still reference images')
                result = (None, None, checked(images[0]) if images else checked(_Shape(1024, 1024)))
            case 'KSampler':
                total_steps += _schedule(inputs, policy)
                if total_steps > policy.max_total_steps:
                    raise BridgeError('total workflow sampling exceeds policy')
                result = (get('latent_image'),)
            case 'VAEEncode' | 'VAEEncodeTiled' | 'VAEDecode' | 'VAEDecodeTiled':
                if 'tile_size' in inputs and (inputs['overlap'] * 4 > inputs['tile_size']
                                              or inputs['temporal_overlap'] * 2 > inputs['temporal_size']):
                    raise BridgeError('VAE tiling overlap exceeds the reviewed tile ratio')
                shape = get('samples' if 'samples' in inputs else 'pixels')
                result = (checked(replace(shape, wan=False)),)
            case 'SaveImage':
                result = (checked(get('images')), None)
            case 'SaveVideo':
                result = get('video')
                checked(result[0])
        outputs[ident] = result
    return outputs


def compile_workflow(
    graph: dict,
    ident: str,
    *,
    media: Mapping[str, WorkflowMedia] | None = None,
    installed_nodes: Set[str] | None = None,
    policy: WorkflowPolicy = _DEFAULT_POLICY,
) -> tuple[dict, str]:
    """Return a new API graph and its sole output node ID, or raise BridgeError.

    Pass a decoded, unwrapped API graph. Node ``_meta.title`` is discarded;
    unknown fields, unsupported widgets, and non-API representations are
    rejected. ``media`` maps short logical aliases to trusted descriptors. A
    loader accepts only a matching alias or its exact job-scoped basename,
    and emits the basename. ``installed_nodes`` optionally narrows by a
    trusted inventory; omission is static/offline validation only.
    """
    result, output, _ = compile_workflow_profile(graph, ident, media=media, installed_nodes=installed_nodes, policy=policy)
    return result, output


def compile_workflow_profile(graph, ident, *, media=None, installed_nodes=None, policy=_DEFAULT_POLICY):
    """Compile and return the nominal (width, height, frame count, fps) of its save."""
    _job(ident)
    if type(policy) is not WorkflowPolicy:
        raise BridgeError('expected a workflow policy')
    if type(graph) is not dict or not 1 <= len(graph) <= policy.max_nodes:
        raise BridgeError('expected a bounded ComfyUI API graph')
    if installed_nodes is not None and not isinstance(installed_nodes, Set):
        raise BridgeError('expected a set of installed workflow node names')
    bindings = _media_bindings(media, ident, policy)
    allowed = REVIEWED_NODES if policy.allowed_nodes is None else policy.allowed_nodes
    classes, saves = {}, []
    for key, node in graph.items():
        if not _matches(key, NODE, 80) or type(node) is not dict or type(node.get('inputs')) is not dict:
            raise BridgeError('invalid API node ID or inputs')
        if node.keys() - {'class_type', 'inputs', '_meta'}:
            raise BridgeError(f'node {key} has unreviewed fields')
        if '_meta' in node:
            meta = node['_meta']
            if (type(meta) is not dict or meta.keys() - {'title'}
                    or type(meta.get('title', '')) is not str or len(meta.get('title', '')) > 512):
                raise BridgeError(f'node {key} has unsupported metadata')
        kind = node.get('class_type')
        if type(kind) is not str or kind not in allowed:
            raise BridgeError(f'node {key} is not a reviewed and enabled core class')
        if installed_nodes is not None and kind not in installed_nodes:
            raise BridgeError(f'node {key} is not installed')
        classes[key] = kind
        if kind in _SAVE:
            saves.append(key)
    if len(saves) != 1:
        raise BridgeError('expected exactly one SaveImage or SaveVideo output')

    result, dependencies = {}, {}
    for key, kind in classes.items():
        inputs, dependencies[key] = _compile_inputs(key, kind, graph[key]['inputs'], classes, bindings, policy)
        if kind in _SAVE:
            inputs['filename_prefix'] = f"remote/{ident}/{_SAVE[kind]}_{key.replace(':', '0')}"
            if kind == 'SaveVideo':
                inputs.update({'format': 'mp4', 'format.codec': 'h264'})
        result[key] = {'class_type': kind, 'inputs': inputs}
    if any(len(wire(candidate)) > policy.max_graph_bytes for candidate in (graph, result)):
        raise BridgeError('workflow graph size exceeds policy')
    output = saves[0]
    shape, fps = _bound_graph(result, _topological_order(dependencies), bindings, policy)[output]
    return result, output, (shape.width, shape.height, shape.frames, fps)
