"""Bounded Safetensors structure validation without loading tensor data."""

import json

from .common import BridgeError

MAX_HEADER = 8 << 20  # Worker policy, deliberately below the upstream limit.
MAX_U64 = (1 << 64) - 1
# Byte-aligned Dtype variants from safetensors/src/tensor.rs. Packed sub-byte
# formats aren't supported by this validator. Wan FP8 e4m3fn is F8_E4M3 on disk.
DTYPE_BITS = {
    'BOOL': 8, 'U8': 8, 'I8': 8,
    'F8_E4M3': 8, 'F8_E5M2': 8, 'F8_E8M0': 8, 'F8_E4M3FNUZ': 8, 'F8_E5M2FNUZ': 8,
    'I16': 16, 'U16': 16, 'F16': 16, 'BF16': 16,
    'I32': 32, 'U32': 32, 'F32': 32,
    'I64': 64, 'U64': 64, 'F64': 64, 'C64': 64,
}


def _unique_utf8_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError
        # The JSON decoder permits escaped lone surrogates even after strict
        # UTF-8 decoding. Metadata strings and object keys must be Unicode.
        key.encode('utf-8')
        if isinstance(value, str):
            value.encode('utf-8')
        result[key] = value
    return result


def _unsigned(value):
    if value.startswith('-') or len(value) > 20:
        raise ValueError
    number = int(value)
    if number > MAX_U64:
        raise ValueError
    return number


def _reject_number(_value):
    raise ValueError


def _ranges(tensors, data_size):
    ranges = []
    for info in tensors.values():
        if not isinstance(info, dict) or info.keys() != {'dtype', 'shape', 'data_offsets'}:
            raise ValueError
        dtype, shape, offsets = info['dtype'], info['shape'], info['data_offsets']
        if (not isinstance(dtype, str) or dtype not in DTYPE_BITS
                or not isinstance(shape, list) or not isinstance(offsets, list)
                or len(offsets) != 2 or any(type(n) is not int for n in offsets)):
            raise ValueError
        start, end = offsets
        if not 0 <= start <= end <= data_size:
            raise ValueError
        bits = DTYPE_BITS[dtype]
        empty = False
        for dim in shape:
            if type(dim) is not int:
                raise ValueError
            if dim == 0:
                empty = True
            else:
                # Even empty tensors must have a representable stride/product.
                if dim > MAX_U64 // bits:
                    raise ValueError
                bits *= dim
        if end - start != (0 if empty else bits // 8):
            raise ValueError
        ranges.append((start, end))
    return ranges


def verify_safetensors(stream, file_size):
    """Verify the bounded header against the size of the already-open file."""
    try:
        stream.seek(0)
        prefix = stream.read(8)
        length = int.from_bytes(prefix, 'little')
        if len(prefix) != 8 or not 2 <= length <= min(MAX_HEADER, file_size - 8):
            raise ValueError
        header = stream.read(length)
        if len(header) != length or not header.startswith(b'{'):
            raise ValueError
        decoder = json.JSONDecoder(object_pairs_hook=_unique_utf8_object, parse_int=_unsigned,
                                   parse_float=_reject_number, parse_constant=_reject_number)
        text = header.decode('utf-8')
        tensors, end = decoder.raw_decode(text)
        if len(text.rstrip(' ')) != end:
            raise ValueError
        metadata = tensors.pop('__metadata__', {})
        if not isinstance(metadata, dict) or any(not isinstance(value, str) for value in metadata.values()):
            raise ValueError
        data_size = file_size - 8 - length
        cursor = 0
        # JSON key order is irrelevant; empty intervals at a boundary sort first.
        for start, stop in sorted(_ranges(tensors, data_size)):
            if start != cursor:
                raise ValueError
            cursor = stop
        if cursor != data_size:
            raise ValueError
    except (ValueError, RecursionError):
        raise BridgeError('invalid Safetensors format or unsupported header') from None