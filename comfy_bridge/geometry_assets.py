"""Artifact gate for the bridge's untextured mesh and TripoSplat outputs."""

import json
import math
import struct
import zlib
from typing import NamedTuple

from .common import MAX_ASSET, BridgeError, object_json

_GLB_HEADER = struct.Struct('<4sII')
_GLB_CHUNK = struct.Struct('<I4s')
_MAX_GLTF_JSON = 2 << 20
_MATERIAL_EXTENSIONS = {'KHR_materials_unlit', 'KHR_materials_emissive_strength'}
_COMPONENTS = {5121: 'B', 5123: 'H', 5125: 'I', 5126: 'f'}
_DIMENSIONS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
_ATTRIBUTES = {'POSITION': (3,), 'NORMAL': (3,), 'TANGENT': (4,),
               'TEXCOORD_0': (2,), 'COLOR_0': (3, 4)}
_FLOAT_MAX = 3.4028234663852886e38

# ComfyUI v0.48.0: nodes_gaussian_splat._gaussian_spz_bytes and
# nodes_triposplat._NUM_GAUSSIANS_MAX. This is a writer profile, not all SPZ.
_SPZ_HEADER = struct.Struct('<4sIIBBBB')
_SPZ_MAX_POINTS = 1 << 20
_SPZ_POINT_BYTES = 9 + 1 + 3 + 3 + 3  # XYZ, alpha, RGB, scales, rotations; SH degree 0
_INFLATE_BLOCK = 64 << 10


def validate_geometry_asset(raw: bytes, format: str) -> bytes:
    """Return checked GLB or stock v2 SPZ bytes, stripping optional GLB extras."""
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_ASSET:
        raise BridgeError('invalid geometry asset size')
    if format == 'glb':
        return _validate_glb(raw)
    if format == 'spz':
        _validate_spz(raw)
        return raw
    raise BridgeError('unsupported geometry asset format')


def _validate_spz(raw):
    # The stock saver uses gzip.compress: no optional header fields (including
    # filename/comment), no concatenated members, no unwrapped NGSP or zstd.
    if not raw.startswith(b'\x1f\x8b\x08\x00'):
        raise BridgeError('invalid SPZ gzip header')
    stream = zlib.decompressobj(16 | zlib.MAX_WBITS)
    offset = 0

    def read(limit):
        nonlocal offset
        block = stream.unconsumed_tail
        if not block and offset < len(raw):
            block = raw[offset:offset + _INFLATE_BLOCK]
            offset += len(block)
        try:
            return stream.decompress(block, limit)
        except zlib.error as exc:
            raise BridgeError('invalid SPZ gzip stream') from exc

    header = bytearray()
    while len(header) < _SPZ_HEADER.size:
        part = read(_SPZ_HEADER.size - len(header))
        header.extend(part)
        if len(header) < _SPZ_HEADER.size and (stream.eof or (not part and offset == len(raw))):
            raise BridgeError('truncated SPZ header')
    magic, version, points, degree, fractional_bits, flags, reserved = _SPZ_HEADER.unpack(header)
    if (magic, version, degree, fractional_bits, flags, reserved) != (b'NGSP', 2, 0, 12, 0, 0):
        raise BridgeError('unsupported SPZ header')
    if not 0 < points <= _SPZ_MAX_POINTS:
        raise BridgeError('invalid SPZ point count')

    remaining = points * _SPZ_POINT_BYTES
    while not stream.eof:
        # Allow one extra byte to detect overflow without trusting gzip ISIZE.
        # Discard each block; neither input copying nor inflation scales with
        # the claimed count beyond the fixed block size.
        part = read(min(remaining + 1, _INFLATE_BLOCK))
        remaining -= len(part)
        if remaining < 0 or (not stream.eof and not part and offset == len(raw)):
            raise BridgeError('invalid SPZ payload length')
    if remaining or stream.unused_data or offset != len(raw):
        raise BridgeError('invalid SPZ payload length or trailing data')


def _need(condition, reason):
    if not condition:
        raise BridgeError(f'invalid GLB: {reason}')


def _validate_glb(raw):
    _need(len(raw) >= 28 and _GLB_HEADER.unpack_from(raw) == (b'glTF', 2, len(raw)), 'header')

    def chunk(offset, kind, limit):
        _need(offset + _GLB_CHUNK.size <= len(raw), 'missing chunk')
        size, tag = _GLB_CHUNK.unpack_from(raw, offset)
        start = offset + _GLB_CHUNK.size
        _need(tag == kind and 0 < size <= limit and size % 4 == 0 and start + size <= len(raw),
              'chunk type, alignment or length')
        return start, start + size

    json_start, json_end = chunk(_GLB_HEADER.size, b'JSON', _MAX_GLTF_JSON)
    bin_start, bin_end = chunk(json_end, b'BIN\x00', MAX_ASSET)
    _need(bin_end == len(raw), 'unexpected trailing chunks')
    try:
        text = raw[json_start:json_end].decode('utf-8')
        _need(text.rstrip(' ').endswith('}'), 'JSON chunk padding')
        doc = object_json(text)
    except (UnicodeError, BridgeError) as exc:
        raise BridgeError('invalid GLB: expected UTF-8 glTF JSON') from exc
    binary = memoryview(raw)[bin_start:bin_end]
    stripped = _strip_extras(doc)
    _validate_gltf(doc, binary)
    if not stripped:
        return raw

    # SaveGLB stores prompt + extra_pnginfo in asset.extras. Rebuild only
    # the JSON chunk and container lengths, not the geometry or BIN padding.
    clean = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')
    clean += b' ' * (-len(clean) % 4)
    new_len = _GLB_HEADER.size + _GLB_CHUNK.size + len(clean) + len(raw) - json_end
    _need(new_len <= MAX_ASSET and len(clean) <= _MAX_GLTF_JSON, 'sanitized size')
    return b''.join((_GLB_HEADER.pack(b'glTF', 2, new_len), _GLB_CHUNK.pack(len(clean), b'JSON'),
                     clean, memoryview(raw)[json_end:]))


def _strip_extras(doc):
    changed = False
    budget = 65536

    def visit(value):
        nonlocal changed, budget
        budget -= 1
        _need(budget >= 0, 'too many JSON values')
        if isinstance(value, dict):
            if 'extras' in value:
                del value['extras']
                changed = True
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
        elif isinstance(value, str):
            # json.loads accepts escaped lone surrogates, which are not Unicode
            # scalar values and cannot be re-encoded as UTF-8 after stripping.
            try:
                value.encode('utf-8')
            except UnicodeError as exc:
                raise BridgeError('invalid GLB: malformed Unicode string') from exc

    try:
        visit(doc)
    except RecursionError as exc:
        raise BridgeError('invalid GLB: JSON nesting') from exc
    return changed


def _fields(obj, allowed, label):
    _need(isinstance(obj, dict) and obj.keys() <= set(allowed.split()) | {'name'},
          f'unsupported {label} fields')
    _need('name' not in obj or isinstance(obj['name'], str), f'{label} name')


def _items(value, label):
    _need(isinstance(value, list) and value, f'expected nonempty {label} list')
    return value


def _uint(value, end, label, start=0):
    _need(type(value) is int and start <= value < end, label)
    return value


def _vector(value, size, label):
    _need(isinstance(value, list) and len(value) == size and
          all(type(v) in (float, int) and -_FLOAT_MAX <= v <= _FLOAT_MAX for v in value), label)
    return value


class _Accessor(NamedTuple):
    count: int
    dimensions: int
    component: int
    normalized: bool
    target: int | None
    vertex_aligned: bool
    has_bounds: bool
    index_max: int | None


def _accessor_extrema(records, dimensions):
    lower = [math.inf] * dimensions
    upper = [-math.inf] * dimensions
    for row in records:
        for col, value in enumerate(row):
            if not math.isfinite(value):
                raise BridgeError('invalid GLB: nonfinite accessor data')
            if value < lower[col]:
                lower[col] = value
            if value > upper[col]:
                upper[col] = value
    return {'min': tuple(lower), 'max': tuple(upper)}


def _read_accessors(doc, binary):
    buffers = _items(doc.get('buffers'), 'buffers')
    _need(len(buffers) == 1, 'expected one embedded buffer')
    _fields(buffers[0], 'byteLength', 'buffer')
    length = _uint(buffers[0].get('byteLength'), len(binary) + 1, 'buffer length', start=1)
    _need(len(binary) - length <= 3 and not any(binary[length:]), 'BIN padding')

    views = []
    for view in _items(doc.get('bufferViews'), 'bufferViews'):
        _fields(view, 'buffer byteOffset byteLength byteStride target', 'bufferView')
        _uint(view.get('buffer'), 1, 'bufferView buffer')
        offset = _uint(view.get('byteOffset', 0), length, 'bufferView offset')
        size = _uint(view.get('byteLength'), length - offset + 1, 'bufferView length', start=1)
        stride = target = None
        if 'byteStride' in view:
            stride = _uint(view['byteStride'], 253, 'bufferView stride', start=4)
            _need(stride % 4 == 0, 'bufferView stride alignment')
        if 'target' in view:
            target = _uint(view['target'], 34964, 'bufferView target', start=34962)
        views.append((offset, size, stride, target))

    accessors = []
    work_left = MAX_ASSET  # Aliased views may not multiply the binary scan without bound.
    for accessor in _items(doc.get('accessors'), 'accessors'):
        _fields(accessor, 'bufferView byteOffset componentType count type normalized min max', 'accessor')
        view = views[_uint(accessor.get('bufferView'), len(views), 'accessor bufferView')]
        start, size, stride, target = view
        offset = _uint(accessor.get('byteOffset', 0), size, 'accessor offset')
        component = accessor.get('componentType')
        shape = accessor.get('type')
        _need(type(component) is int and component in _COMPONENTS and
              isinstance(shape, str) and shape in _DIMENSIONS, 'accessor component type or shape')
        dimensions = _DIMENSIONS[shape]
        record = struct.Struct('<' + _COMPONENTS[component] * dimensions)
        component_size = record.size // dimensions
        step = stride if stride is not None else record.size
        count = _uint(accessor.get('count'), size + 1, 'accessor count', start=1)
        end = offset + (count - 1) * step + record.size
        _need(step >= record.size and end <= size and offset % component_size == 0 and
              (start + offset) % component_size == 0, 'accessor size or alignment')
        normalized = accessor.get('normalized', False)
        _need(type(normalized) is bool and (not normalized or component in (5121, 5123)),
              'accessor normalization')
        bounds = {}
        for name in ('min', 'max'):
            if name in accessor:
                values = _vector(accessor[name], dimensions, f'accessor {name}')
                if component == 5126:
                    # glTF stores FLOAT bounds as JSON numbers; compare as binary32.
                    bounds[name] = record.unpack(record.pack(*values))
                else:
                    _need(all(type(val) is int and 0 <= val < 1 << (component_size * 8) for val in values),
                          f'accessor {name} component range')
                    bounds[name] = tuple(values)
        work_left -= count * record.size
        _need(work_left >= 0, 'accessor validation budget')
        is_index = dimensions == 1 and not normalized and component != 5126 and stride is None
        index_max = None
        if bounds or component == 5126 or is_index:
            values = (record.iter_unpack(binary[start + offset:start + end]) if step == record.size else
                      (record.unpack_from(binary, pos) for pos in range(start + offset, start + end, step)))
            if bounds:
                extrema = _accessor_extrema(values, dimensions)
                _need(all(extrema[key] == expected for key, expected in bounds.items()), 'incorrect accessor bounds')
                if is_index:
                    index_max = extrema['max'][0]
            elif component == 5126:
                _need(all(math.isfinite(value) for row in values for value in row), 'nonfinite vertex data')
            else:
                index_max = max(value for (value,) in values)
        if index_max is not None:
            _need(index_max < (1 << (component_size * 8)) - 1, 'reserved maximum index')
        accessors.append(_Accessor(count, dimensions, component, normalized, target,
                                   offset % 4 == 0 and (start + offset) % 4 == 0 and
                                   (count == 1 or step % 4 == 0), len(bounds) == 2, index_max))
    return accessors


def _validate_materials(doc):
    used = doc.get('extensionsUsed', [])
    required = doc.get('extensionsRequired', [])
    for extensions in (used, required):
        _need(isinstance(extensions, list) and
              all(isinstance(ext, str) and ext in _MATERIAL_EXTENSIONS for ext in extensions) and
              len(set(extensions)) == len(extensions), 'unsupported extensions')
    _need(set(required) <= set(used), 'undeclared required extension')
    materials = _items(doc['materials'], 'materials') if 'materials' in doc else []
    for mat in materials:
        _fields(mat, 'pbrMetallicRoughness emissiveFactor doubleSided alphaMode alphaCutoff extensions', 'material')
        if 'doubleSided' in mat:
            _need(type(mat['doubleSided']) is bool, 'doubleSided flag')
        if 'alphaMode' in mat:
            _need(mat['alphaMode'] in ('OPAQUE', 'MASK', 'BLEND'), 'alphaMode')
        if 'alphaCutoff' in mat:
            _vector([mat['alphaCutoff']], 1, 'alphaCutoff')
        pbr = mat.get('pbrMetallicRoughness', {})
        _fields(pbr, 'baseColorFactor metallicFactor roughnessFactor', 'untextured PBR material')
        if 'baseColorFactor' in pbr:
            _vector(pbr['baseColorFactor'], 4, 'baseColorFactor')
        for name in ('metallicFactor', 'roughnessFactor'):
            if name in pbr:
                _vector([pbr[name]], 1, name)
        if 'emissiveFactor' in mat:
            _vector(mat['emissiveFactor'], 3, 'emissiveFactor')
        extensions = mat.get('extensions', {})
        _need(isinstance(extensions, dict) and extensions.keys() <= set(used), 'unsupported material extension')
        if 'KHR_materials_unlit' in extensions:
            _need(extensions['KHR_materials_unlit'] == {}, 'unlit extension payload')
        if 'KHR_materials_emissive_strength' in extensions:
            payload = extensions['KHR_materials_emissive_strength']
            _need(isinstance(payload, dict) and payload.keys() == {'emissiveStrength'}, 'emissive extension payload')
            _vector([payload['emissiveStrength']], 1, 'emissiveStrength')
    return len(materials)


def _validate_meshes(doc, accessors, material_count):
    meshes = _items(doc.get('meshes'), 'meshes')
    for mesh in meshes:
        _fields(mesh, 'primitives', 'mesh')
        for primitive in _items(mesh.get('primitives'), 'primitives'):
            _fields(primitive, 'attributes indices mode material', 'primitive')
            attrs = primitive.get('attributes')
            _need(isinstance(attrs, dict) and 'POSITION' in attrs and attrs.keys() <= _ATTRIBUTES.keys(),
                  'unsupported vertex attributes')
            pos = accessors[_uint(attrs['POSITION'], len(accessors), 'position accessor index')]
            _need(pos.has_bounds, 'missing POSITION bounds')
            for name, index in attrs.items():
                attr = accessors[_uint(index, len(accessors), 'vertex accessor index')]
                valid_component = attr.component == 5126 or (
                    name in ('TEXCOORD_0', 'COLOR_0') and attr.normalized)
                _need(attr.dimensions in _ATTRIBUTES[name] and valid_component and attr.count == pos.count and
                      attr.target in (None, 34962) and attr.vertex_aligned, f'{name} accessor shape or count')

            count = pos.count
            if 'indices' in primitive:
                indices = accessors[_uint(primitive['indices'], len(accessors), 'index accessor index')]
                _need(indices.index_max is not None and indices.index_max < pos.count and
                      indices.target in (None, 34963), 'triangle indices')
                count = indices.count
            mode = _uint(primitive.get('mode', 4), 7, 'primitive mode')
            if mode == 1:
                _need(count % 2 == 0, 'line element count')
            elif mode in (2, 3):
                _need(count >= 2, 'line strip element count')
            elif mode == 4:
                _need(count % 3 == 0, 'triangle element count')
            elif mode in (5, 6):
                _need(count >= 3, 'triangle strip element count')
            if 'material' in primitive:
                _uint(primitive['material'], material_count, 'material index')
    return len(meshes)


def _validate_scene(doc, mesh_count):
    nodes = _items(doc['nodes'], 'nodes') if 'nodes' in doc else []
    parents = set()
    children = []
    for node in nodes:
        _fields(node, 'mesh children matrix rotation translation scale', 'node')
        if 'mesh' in node:
            _uint(node['mesh'], mesh_count, 'node mesh index')
        _need('matrix' not in node or not node.keys() & {'rotation', 'translation', 'scale'}, 'node transforms')
        for name, size in (('matrix', 16), ('rotation', 4), ('translation', 3), ('scale', 3)):
            if name in node:
                _vector(node[name], size, f'node {name}')
        kids = _items(node['children'], 'children') if 'children' in node else []
        for child in kids:
            _uint(child, len(nodes), 'child node index')
            _need(child not in parents, 'node has multiple parents')
            parents.add(child)
        children.append(kids)
    roots = set(range(len(nodes))) - parents
    stack = [(root, 1) for root in roots]
    visited = 0
    while stack:
        index, depth = stack.pop()
        visited += 1
        _need(depth <= 64, 'node hierarchy too deep')
        stack.extend((child, depth + 1) for child in children[index])
    _need(visited == len(nodes), 'cyclic node hierarchy')

    scenes = _items(doc['scenes'], 'scenes') if 'scenes' in doc else []
    for scene in scenes:
        _fields(scene, 'nodes', 'scene')
        if 'nodes' in scene:
            scene_roots = _items(scene['nodes'], 'root nodes')
            for root in scene_roots:
                _need(type(root) is int and root in roots, 'scene root index')
            _need(len(set(scene_roots)) == len(scene_roots), 'duplicate scene roots')
    if 'scene' in doc:
        _uint(doc['scene'], len(scenes), 'default scene index')


def _validate_gltf(doc, binary):
    # An allowlist, not a generic glTF reader. In particular there are no URI
    # fields, textured materials, image decoders, or arbitrary extensions.
    _fields(doc, 'asset buffers bufferViews accessors meshes nodes scenes scene materials extensionsUsed extensionsRequired',
            'glTF document')
    asset = doc.get('asset')
    _fields(asset, 'version minVersion generator copyright', 'asset')
    _need(asset.get('version') == '2.0' and asset.get('minVersion', '2.0') == '2.0', 'asset version')
    _need(all(isinstance(asset.get(key, ''), str) for key in ('generator', 'copyright')), 'asset metadata')
    accessors = _read_accessors(doc, binary)
    materials = _validate_materials(doc)
    meshes = _validate_meshes(doc, accessors, materials)
    _validate_scene(doc, meshes)
