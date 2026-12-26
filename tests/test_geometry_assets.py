import gzip
import json
import random
import struct
import unittest
from io import BytesIO

from comfy_bridge.common import MAX_ASSET, BridgeError


def triangle_gltf():
    return {
        'asset': {'version': '2.0', 'generator': 'ComfyUI'},
        'buffers': [{'byteLength': 48}],
        'bufferViews': [
            {'buffer': 0, 'byteLength': 36, 'target': 34962},
            {'buffer': 0, 'byteOffset': 36, 'byteLength': 12, 'target': 34963},
        ],
        'accessors': [
            {'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
             'min': [0, 0, 0], 'max': [1, 1, 0]},
            {'bufferView': 1, 'componentType': 5125, 'count': 3, 'type': 'SCALAR'},
        ],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1, 'mode': 4}]}],
        'nodes': [{'mesh': 0}],
        'scenes': [{'nodes': [0]}],
        'scene': 0,
    }


def _chunk(kind, payload):
    return struct.pack('<I4s', len(payload), kind) + payload


def _glb_container(*chunks, version=2):
    body = b''.join(chunks)
    return struct.pack('<4sII', b'glTF', version, 12 + len(body)) + body


def glb_fixture(document=None, binary=None):
    """Deterministic indexed triangle in the stock ComfyUI mesh saver layout."""
    if document is None:
        document = triangle_gltf()
    if binary is None:
        binary = struct.pack('<9f3I', 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 2)
    metadata = json.dumps(document, separators=(',', ':')).encode('utf-8')
    metadata += b' ' * (-len(metadata) % 4)
    binary += b'\x00' * (-len(binary) % 4)
    return _glb_container(_chunk(b'JSON', metadata), _chunk(b'BIN\x00', binary))


def _spz_header(magic=b'NGSP', version=2, count=1, degree=0, frac=12, flags=0, reserved=0):
    return struct.pack('<4sIIBBBB', magic, version, count, degree, frac, flags, reserved)


def spz_fixture():
    """Deterministic one-point SPZ: fixed point origin, opaque, identity rotation."""
    return gzip.compress(_spz_header() + bytes(9) + bytes([255]) + bytes([128]) * 9, mtime=0)


class GeometryAssetTests(unittest.TestCase):
    def validate(self, raw, fmt):
        from comfy_bridge.geometry_assets import validate_geometry_asset
        return validate_geometry_asset(raw, fmt)

    def test_valid_fixtures_are_byte_exact(self):
        for fmt, raw in [('glb', glb_fixture()), ('spz', spz_fixture())]:
            with self.subTest(format=fmt):
                self.assertEqual(self.validate(raw, fmt), raw)

    def test_disallows_wrong_formats_and_oversized_input(self):
        for fmt, raw in [('png', glb_fixture()), ('GLB', glb_fixture()), ('glb', b''),
                         ('glb', spz_fixture()), ('spz', glb_fixture()),
                         ('glb', bytes(MAX_ASSET + 1)), ('spz', bytes(MAX_ASSET + 1))]:
            with self.subTest(format=fmt, size=len(raw)), self.assertRaises(BridgeError):
                self.validate(raw, fmt)

    def test_glb_rejects_malformed_chunk_layout(self):
        good = glb_fixture()
        json_end = 20 + struct.unpack_from('<I', good, 12)[0]
        json_chunk, bin_chunk = good[12:json_end], good[json_end:]
        for raw in (b'glTF', good[:-1], good + b' ', good[:4] + b'\x01' + good[5:],
                    _glb_container(bin_chunk, json_chunk), _glb_container(json_chunk),
                    _glb_container(json_chunk, json_chunk, bin_chunk),
                    _glb_container(json_chunk, bin_chunk, bin_chunk),
                    _glb_container(json_chunk, bin_chunk, _chunk(b'EXTR', b'abcd')),
                    _glb_container(_chunk(b'JSON', b'{} '), bin_chunk),
                    _glb_container(struct.pack('<I4s', 0xFFFFFFFC, b'JSON'), bin_chunk)):
            with self.subTest(size=len(raw)), self.assertRaises(BridgeError):
                self.validate(raw, 'glb')

    def test_glb_rejects_nonspace_json_padding(self):
        raw = glb_fixture()
        json_end = 20 + struct.unpack_from('<I', raw, 12)[0]
        self.assertEqual(raw[json_end - 1:json_end], b' ')
        with self.assertRaises(BridgeError):
            self.validate(raw[:json_end - 1] + b'\x09' + raw[json_end:], 'glb')

    def test_glb_rejects_invalid_json_and_non_geometry(self):
        for raw_json in (b'{}', b'[]', b'{"asset":{"version":"2.0"}}',
                         b'{"asset":{},"asset":{}}', b'{"asset":\xff}',
                         b'{"asset":NaN}', b'{"asset":1e9999}',
                         b'[' * 1200 + b']' * 1200):
            with self.subTest(prefix=raw_json[:25]), self.assertRaises(BridgeError):
                self.validate(_glb_container(_chunk(b'JSON', raw_json + b' ' * (-len(raw_json) % 4)),
                                             _chunk(b'BIN\x00', bytes(48))), 'glb')
        for update in ({'asset': {'version': '1.0'}}, {'asset': {'version': '2.0', 'minVersion': '3.0'}},
                       {'meshes': []}, {'meshes': [{'primitives': [{}]}]}):
            with self.subTest(update=update), self.assertRaises(BridgeError):
                self.validate(glb_fixture(triangle_gltf() | update), 'glb')

    def test_glb_rejects_external_resources_and_unknown_extensions(self):
        for uri in ('../../secret.bin', 'https://example.invalid/track', 'file:///etc/passwd',
                    'data:application/octet-stream;base64,AAAA', None):
            doc = triangle_gltf()
            doc['buffers'][0]['uri'] = uri
            with self.subTest(uri=uri), self.assertRaises(BridgeError):
                self.validate(glb_fixture(doc), 'glb')
        for update in ({'images': [{'uri': 'untrusted.png'}]}, {'extensionsUsed': ['VENDOR_network']},
                       {'extensions': {'VENDOR_network': {'source': 'https://example.invalid/'}}},
                       {'materials': [{'extensions': {'VENDOR_network': {'source': '/secret'}}}]}):
            with self.subTest(update=update), self.assertRaises(BridgeError):
                self.validate(glb_fixture(triangle_gltf() | update), 'glb')

    def test_glb_strips_extras_including_stock_prompt_and_preserves_binary(self):
        doc = triangle_gltf()
        doc['asset']['extras'] = {'prompt': '{"secret":"workflow marker"}', 'workflow': 'workflow marker'}
        doc['meshes'][0]['primitives'][0]['extras'] = {'uri': 'https://example.invalid/private'}
        doc['extras'] = ['optional asset metadata']
        raw = glb_fixture(doc)
        cleaned = self.validate(raw, 'glb')
        self.assertNotEqual(cleaned, raw)
        self.assertEqual(cleaned, glb_fixture())
        self.assertEqual(self.validate(cleaned, 'glb'), cleaned)

    def test_glb_rejects_bad_buffer_lengths_and_geometry_references(self):
        for section, index, update in (
                ('buffers', 0, {'byteLength': 49}), ('buffers', 0, {'byteLength': 44}),
                ('bufferViews', 0, {'buffer': False}), ('bufferViews', 1, {'byteOffset': 40}),
                ('bufferViews', 0, {'byteStride': 8}), ('accessors', 0, {'count': 1000000000}),
                ('accessors', 0, {'count': True}), ('accessors', 0, {'type': []}),
                ('accessors', 0, {'bufferView': 10}), ('accessors', 0, {'byteOffset': 2}),
                ('accessors', 0, {'componentType': 5125}), ('accessors', 0, {'min': None}),
                ('accessors', 0, {'sparse': {}}), ('accessors', 1, {'count': 2}),
                ('nodes', 0, {'mesh': 1}), ('nodes', 0, {'children': [0]}),
                ('scenes', 0, {'nodes': [1]})):
            doc = triangle_gltf()
            doc[section][index].update(update)
            with self.subTest(section=section, update=update), self.assertRaises(BridgeError):
                self.validate(glb_fixture(doc), 'glb')

    def test_glb_rejects_invalid_values_in_the_binary(self):
        raw = glb_fixture()
        for broken in (raw[:-4] + struct.pack('<I', 3),
                       raw[:-48] + struct.pack('<f', float('nan')) + raw[-44:]):
            with self.subTest(), self.assertRaises(BridgeError):
                self.validate(broken, 'glb')

    def test_glb_rejects_incorrect_position_bounds(self):
        doc = triangle_gltf()
        doc['accessors'][0]['max'] = [1, 0.5, 0]
        with self.assertRaises(BridgeError):
            self.validate(glb_fixture(doc), 'glb')

    def test_glb_accepts_wire_limit(self):
        doc = triangle_gltf()
        doc['buffers'][0]['byteLength'] = MAX_ASSET
        bin_length = MAX_ASSET - len(glb_fixture(doc, b''))
        doc['buffers'][0]['byteLength'] = bin_length
        raw = glb_fixture(doc, glb_fixture()[-48:] + bytes(bin_length - 48))
        self.assertEqual(len(raw), MAX_ASSET)
        self.assertEqual(self.validate(raw, 'glb'), raw)

    def test_glb_accepts_untextured_material_and_zero_padding(self):
        doc = triangle_gltf()
        doc['extensionsUsed'] = ['KHR_materials_unlit']
        doc['materials'] = [{'extensions': {'KHR_materials_unlit': {}}, 'doubleSided': True}]
        doc['meshes'][0]['primitives'][0]['material'] = 0
        doc['buffers'][0]['byteLength'] = 39
        doc['bufferViews'][1]['byteLength'] = 3
        doc['accessors'][1]['componentType'] = 5121
        raw = glb_fixture(doc, glb_fixture()[-48:-12] + bytes([0, 1, 2]))
        self.assertEqual(self.validate(raw, 'glb'), raw)
        with self.assertRaises(BridgeError):
            self.validate(raw[:-1] + b'X', 'glb')

    def test_spz_only_accepts_stock_v2_header_and_lengths(self):
        for update in ({'magic': b'WRNG'}, {'version': 1}, {'version': 3}, {'version': 4},
                       {'count': 0}, {'count': 2}, {'count': 0xFFFFFFFF}, {'degree': 1},
                       {'frac': 24}, {'flags': 1}, {'reserved': 1}):
            raw = gzip.compress(_spz_header(**update) + bytes(19), mtime=0)
            with self.subTest(header=update), self.assertRaises(BridgeError):
                self.validate(raw, 'spz')
        packed = gzip.decompress(spz_fixture())
        for raw in (packed, gzip.compress(b'NGSP', mtime=0), gzip.compress(packed[:-1], mtime=0),
                    gzip.compress(packed + b'\x00', mtime=0)):
            with self.subTest(size=len(raw)), self.assertRaises(BridgeError):
                self.validate(raw, 'spz')

    def test_spz_rejects_trailing_members_truncation_bad_crc_and_gzip_metadata(self):
        good = spz_fixture()
        named = BytesIO()
        with gzip.GzipFile(filename='private-name', fileobj=named, mode='wb', mtime=0) as writer:
            writer.write(gzip.decompress(good))
        for broken in (good[:-1], good + b'\x00', good + good, named.getvalue(),
                       good[:-8] + bytes([good[-8] ^ 1]) + good[-7:]):
            with self.subTest(size=len(broken)), self.assertRaises(BridgeError):
                self.validate(broken, 'spz')

    def test_spz_decompression_accepts_stock_max_and_rejects_excess(self):
        # Stock TripoSplat allows 1,048,576 points. The packed result can exceed
        # 12 MiB after inflation without exceeding either bound on the wire.
        points = 1 << 20
        packed = _spz_header(count=points) + bytes(points * 19)
        raw = gzip.compress(packed, mtime=0)
        self.assertEqual(self.validate(raw, 'spz'), raw)
        for oversized in (_spz_header(count=points + 1) + packed[16:] + bytes(19),
                          _spz_header() + packed[16:]):
            with self.subTest(count=oversized[8:12]), self.assertRaises(BridgeError):
                self.validate(gzip.compress(oversized, mtime=0), 'spz')

    def test_spz_validates_multiple_input_blocks(self):
        payload = random.Random(12).randbytes(8192 * 19)
        raw = gzip.compress(_spz_header(count=8192) + payload, mtime=0)
        self.assertGreater(len(raw), 128 << 10)
        self.assertEqual(self.validate(raw, 'spz'), raw)
        for bad in (raw[:-12], raw + b'\x00'):
            with self.assertRaises(BridgeError):
                self.validate(bad, 'spz')


if __name__ == '__main__':
    unittest.main()
