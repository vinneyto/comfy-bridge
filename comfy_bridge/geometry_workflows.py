"""Compile two exact, single-photo ComfyUI v0.48.0 geometry topologies.

The caller must opt in separately, verify the live core registry, stage one
normalized still under the compiled name, and verify/download only the job's
own native output. This module does not run ComfyUI or establish GPU readiness.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from .common import NODE, BridgeError
from .workflows import WorkflowMedia, WorkflowPolicy, workflow_input_filename

# ComfyUI v0.48.0 (96489a738aa2b10cf8505d63348543d5d9e0595a):
# /object_info reports RELATIVE_PYTHON_MODULE from the core registration.
GEOMETRY_MODULES = MappingProxyType({
    **dict.fromkeys(('LoadImage', 'CLIPVisionEncode', 'CLIPVisionLoader',
                     'KSampler', 'UNETLoader', 'VAELoader'), 'nodes'),
    'ImageOnlyCheckpointLoader': 'comfy_extras.nodes_video_model',
    'ModelSamplingAuraFlow': 'comfy_extras.nodes_model_advanced',
    **dict.fromkeys(('Hunyuan3Dv2Conditioning', 'EmptyLatentHunyuan3Dv2', 'VAEDecodeHunyuan3D',
                     'VoxelToMesh'), 'comfy_extras.nodes_hunyuan3d'),
    'SaveGLB': 'comfy_extras.nodes_save_3d',
    **dict.fromkeys(('LoadBackgroundRemovalModel', 'RemoveBackground'), 'comfy_extras.nodes_bg_removal'),
    **dict.fromkeys(('TripoSplatPreprocessImage', 'TripoSplatConditioning', 'VAEDecodeTripoSplat'),
                    'comfy_extras.nodes_triposplat'),
    'SplatToFile3D': 'comfy_extras.nodes_gaussian_splat',
})


@dataclass(frozen=True)
class _Link:
    role: str
    slot: int = 0


@dataclass(frozen=True)
class _Int:
    low: int
    high: int
    step: int = 1

    def accepts(self, value):
        return type(value) is int and self.low <= value <= self.high and (value - self.low) % self.step == 0


@dataclass(frozen=True)
class _Node:
    kind: str
    inputs: Mapping[str, _Link | _Int | int | float | str]


def _node(kind, **inputs):
    return _Node(kind, inputs)


_SEED = _Int(0, (1 << 64) - 1)
_STEPS = _Int(1, 40)
_STILL_POLICY = WorkflowPolicy()
# Release-matched Comfy-Org/workflow_templates v0.11.130
# (3e8383770ee8e4e7fb0665a7184e149f78fb7a5c), templates/3d_hunyuan3d-v2.1.json.
# Retain the single-view surface-net mesh path and pin batch/decoder settings.
_HUNYUAN = {
    'photo': _node('LoadImage'),  # The compiler supplies the job-owned binding.
    'checkpoint': _node('ImageOnlyCheckpointLoader', ckpt_name='hunyuan_3d_v2.1.safetensors'),
    'sampling': _node('ModelSamplingAuraFlow', model=_Link('checkpoint'), shift=1.0, sampling='flow'),
    'vision': _node('CLIPVisionEncode', clip_vision=_Link('checkpoint', 1), image=_Link('photo'), crop='center'),
    'conditioning': _node('Hunyuan3Dv2Conditioning', clip_vision_output=_Link('vision')),
    'latent': _node('EmptyLatentHunyuan3Dv2', resolution=_Int(1024, 4096), batch_size=1),
    'sampler': _node('KSampler', model=_Link('sampling'), positive=_Link('conditioning'),
                     negative=_Link('conditioning', 1), latent_image=_Link('latent'), seed=_SEED, steps=_STEPS,
                     cfg=5.0, sampler_name='euler', scheduler='normal', denoise=1.0),
    'decode': _node('VAEDecodeHunyuan3D', samples=_Link('sampler'), vae=_Link('checkpoint', 2),
                    num_chunks=8000, octree_resolution=256),
    'mesh': _node('VoxelToMesh', voxel=_Link('decode'), algorithm='surface net', threshold=0.6),
    'save': _node('SaveGLB', mesh=_Link('mesh')),
}
# templates/3d_triposplat_image_to_gaussian_splat.json at the same template pin:
# fix auto-remove-background ON (direct BiRefNet foreground mask, not the
# inverted-alpha/preview routes), live preview OFF, and keep only the SPZ sink.
_TRIPOSPLAT = {
    'photo': _node('LoadImage'),
    'background_model': _node('LoadBackgroundRemovalModel', bg_removal_name='birefnet.safetensors'),
    'mask': _node('RemoveBackground', bg_removal_model=_Link('background_model'), image=_Link('photo')),
    'preprocess': _node('TripoSplatPreprocessImage', image=_Link('photo'), mask=_Link('mask'),
                        erode_radius=1, size=_Int(256, 1024, 16)),
    'vision': _node('CLIPVisionLoader', clip_name='dino_v3_vit_h.safetensors'),
    'flux_vae': _node('VAELoader', vae_name='flux2-vae.safetensors'),
    'conditioning': _node('TripoSplatConditioning', clip_vision=_Link('vision'), vae=_Link('flux_vae'),
                          image=_Link('preprocess')),
    'unet': _node('UNETLoader', unet_name='triposplat_fp16.safetensors', weight_dtype='default'),
    'sampler': _node('KSampler', model=_Link('unet'), positive=_Link('conditioning'),
                     negative=_Link('conditioning', 1), latent_image=_Link('conditioning', 2),
                     seed=_SEED, steps=_STEPS, cfg=3.0, sampler_name='dpmpp_2m', scheduler='simple', denoise=1.0),
    'splat_vae': _node('VAELoader', vae_name='triposplat_vae_decoder_fp16.safetensors'),
    'decode': _node('VAEDecodeTripoSplat', samples=_Link('sampler'), vae=_Link('splat_vae'),
                    num_gaussians=_Int(32768, 262144, 32), seed=_SEED),
    'spz': _node('SplatToFile3D', splat=_Link('decode'), format='spz'),
    'save': _node('SaveGLB', mesh=_Link('spz')),
}


def _still(ident, media):
    if not isinstance(media, Mapping) or len(media) != 1:
        raise BridgeError('geometry workflows require exactly one named still')
    alias, asset = next(iter(media.items()))
    if (type(asset) is not WorkflowMedia or type(asset.format) is not str or asset.format not in ('png', 'jpeg')
            or type(asset.frames) is not int or asset.frames != 1 or asset.fps is not None):
        raise BridgeError('expected a typed job-local PNG or JPEG still')
    filename = workflow_input_filename(ident, alias, asset.format)
    width, height = asset.width, asset.height
    if (type(width) is not int or type(height) is not int
            or not 1 <= width <= _STILL_POLICY.max_width or not 1 <= height <= _STILL_POLICY.max_height
            or width * height > _STILL_POLICY.max_pixels):
        raise BridgeError('geometry still dimensions exceed policy')
    return alias, asset, filename


def _node_id(value):
    return type(value) is str and len(value) <= 80 and NODE.fullmatch(value) is not None


def _node_kind(key, node):
    if (not _node_id(key) or type(node) is not dict or len(node) > 3
            or node.keys() - {'class_type', 'inputs', '_meta'} or type(node.get('inputs')) is not dict):
        raise BridgeError('invalid geometry API node ID, fields or inputs')
    if '_meta' in node:
        meta = node['_meta']
        if (type(meta) is not dict or len(meta) > 1 or meta.keys() - {'title'}
                or type(meta.get('title', '')) is not str or len(meta.get('title', '')) > 512):
            raise BridgeError(f'geometry node {key} has unsupported metadata')
    kind = node.get('class_type')
    if type(kind) is not str or kind not in GEOMETRY_MODULES:
        raise BridgeError(f'geometry node {key} is not a reviewed core class')
    return kind


def _literal_matches(value, expected):
    # Comfy exports FLOAT widgets as either integer or decimal JSON numbers.
    if type(expected) is float:
        return type(value) in (int, float) and value == expected
    return type(value) is type(expected) and value == expected


def compile_geometry(
    graph: dict, ident: str, media: Mapping[str, WorkflowMedia],
) -> tuple[dict, str, Literal['glb', 'spz']]:
    """Return a new API prompt, sole SaveGLB node ID, and native format.

    Node IDs may vary, but each reviewed role and output slot must match
    exactly. LoadImage accepts only the caller's single declared media alias.
    The compiler discards UI titles and replaces any filename_prefix widget
    value with its own job-scoped prefix.
    """
    if type(graph) is not dict or len(graph) not in (len(_HUNYUAN), len(_TRIPOSPLAT)):
        raise BridgeError('expected a reviewed single-photo geometry API graph')
    alias, asset, filename = _still(ident, media)
    classes = {key: _node_kind(key, node) for key, node in graph.items()}
    sinks = [key for key, kind in classes.items() if kind == 'SaveGLB']
    if len(sinks) != 1:
        raise BridgeError('expected exactly one geometry SaveGLB output')
    sink = sinks[0]
    if len(graph) == len(_HUNYUAN):
        template, format = _HUNYUAN, 'glb'
    else:
        template, format = _TRIPOSPLAT, 'spz'
    result, assigned = {}, {}

    def bind(role, key):
        schema = template[role]
        if classes.get(key) != schema.kind or (role in assigned and assigned[role] != key):
            raise BridgeError(f'geometry node {key} does not match the reviewed {role} role')
        if role in assigned:
            return
        if key in result:
            raise BridgeError(f'geometry node {key} cannot fill multiple reviewed roles')
        assigned[role] = key
        raw = graph[key]['inputs']
        inputs = {}
        result[key] = {'class_type': schema.kind, 'inputs': inputs}
        if role == 'photo':
            if len(raw) != 1 or not _literal_matches(raw.get('image'), alias):
                raise BridgeError('geometry LoadImage requires the declared still alias')
            inputs['image'] = filename
            return

        expected_keys = schema.inputs.keys()
        # SaveGLB's only widget is discarded. AuraFlow's optional sampling
        # widget has the same reviewed default when omitted (pinned blueprint).
        if role == 'save':
            prefix = raw.get('filename_prefix', '')
            if type(prefix) is not str or len(prefix) > 256:
                raise BridgeError('geometry filename_prefix must be a short string')
            inputs['filename_prefix'] = f"remote/{ident}/{format}_{key.replace(':', '0')}"
            if 'filename_prefix' in raw:
                expected_keys = expected_keys | {'filename_prefix'}
        elif role == 'sampling' and 'sampling' not in raw:
            expected_keys = expected_keys - {'sampling'}
        if raw.keys() != expected_keys:
            raise BridgeError(f'geometry node {key} has missing or unreviewed inputs')

        for name, rule in schema.inputs.items():
            label = f'geometry node {key} input {name}'
            value = raw.get(name, 'flow') if name == 'sampling' else raw[name]
            if isinstance(rule, _Link):
                if (type(value) is not list or len(value) != 2 or not _node_id(value[0])
                        or type(value[1]) is not int or value[1] != rule.slot):
                    raise BridgeError(f'{label} requires the reviewed API link and output slot')
                source, slot = value
                bind(rule.role, source)
                inputs[name] = [source, slot]
            elif isinstance(rule, _Int):
                if not rule.accepts(value):
                    raise BridgeError(f'{label} must be an integer in {rule.low}–{rule.high} (step {rule.step})')
                inputs[name] = value
            elif not _literal_matches(value, rule):
                raise BridgeError(f'{label} must match the reviewed literal')
            else:
                inputs[name] = rule

    bind('save', sink)
    if result.keys() != graph.keys():
        raise BridgeError('geometry graph must contain only nodes feeding its reviewed output')
    if format == 'spz':
        size = result[assigned['preprocess']]['inputs']['size']
        # The stock preprocessor first resizes the short edge to size before
        # square cropping; a bounded input area alone does not bound that resize.
        short, long = sorted((asset.width, asset.height))
        if size * long > _STILL_POLICY.max_width * short:
            raise BridgeError('TripoSplat intermediate resize exceeds the reviewed long edge')
    return result, sink, format
