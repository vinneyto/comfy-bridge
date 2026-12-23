"""One fixed, opt-in short Wan VACE job profile; no arbitrary video graph execution."""

import base64
import io
import os
import platform
import re
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from struct import unpack_from
from tempfile import TemporaryDirectory

from PIL import Image

from .common import BridgeError, MAX_VIDEO_INPUT, read_file, object_json

PROFILE = (768, 432, 33, 16)
WORKFLOW_MAX_SIDE = 1280
WORKFLOW_SHORT_SIDE = 720
WORKFLOW_MAX_FRAMES = 33
WORKFLOW_MAX_FPS = 30
OUTPUT_NODE = '114'
EDITOR = Path(__file__).with_name('wan-vace-editor.json')
BUNDLED_FFMPEG = {
    ('darwin', 'arm64'): 'ffmpeg-macos-aarch64-v7.1',
    ('darwin', 'x86_64'): 'ffmpeg-macos-x86_64-v7.1',
    ('linux', 'aarch64'): 'ffmpeg-linux-aarch64-v7.0.2',
    ('linux', 'x86_64'): 'ffmpeg-linux-x86_64-v7.0.2',
}


def bundled_ffmpeg():
    name = BUNDLED_FFMPEG.get((sys.platform, platform.machine()))
    if name is None:
        raise BridgeError('bundled video codec is not available on this platform')
    executable = files('imageio_ffmpeg').joinpath('binaries', name)
    if not isinstance(executable, Path) or not executable.is_absolute() or executable.is_symlink() or (
            not executable.is_file() or not os.access(executable, os.X_OK)):
        raise BridgeError('the pinned FFmpeg wheel is missing its bundled executable')
    return str(executable)


def boxes(raw, start, end):
    chunks = []
    while start < end and len(chunks) < 128:
        if end - start < 8:
            break
        size, kind = unpack_from('>I4s', raw, start)
        if size < 8 or size > end - start:
            break
        chunks.append((kind, start, start + size))
        start += size
    if start != end:
        raise BridgeError('invalid or unsupported MP4 box layout')
    return chunks


def unique(items, kind):
    found = [i for i in items if i[0] == kind]
    if len(found) != 1:
        raise BridgeError('MP4 is not a single-track H.264 clip')
    return found[0]


def children(raw, box, skip=0):
    _, begin, end = box
    if begin + 8 + skip > end:
        raise BridgeError('invalid MP4 field')
    return boxes(raw, begin + 8 + skip, end)


def fields(raw, box, offset, fmt, size):
    _, begin, end = box
    if begin + 8 + offset + size > end:
        raise BridgeError('truncated MP4 header')
    return unpack_from(fmt, raw, begin + 8 + offset)


def inspect_mp4(raw):
    top = boxes(raw, 0, len(raw))
    if not top or top[0][0] != b'ftyp' or any(t[0] not in {b'ftyp', b'free', b'mdat', b'moov'} for t in top):
        raise BridgeError('expected a normal, non-fragmented MP4')
    unique(top, b'ftyp')
    unique(top, b'mdat')
    movie = children(raw, unique(top, b'moov'))
    if any(t[0] == b'mvex' for t in movie):
        raise BridgeError('fragmented video is not supported')
    track = children(raw, unique(movie, b'trak'))
    media = children(raw, unique(track, b'mdia'))
    if fields(raw, unique(media, b'hdlr'), 8, '>4s', 4) != (b'vide',):
        raise BridgeError('expected one silent video track')
    header = unique(media, b'mdhd')
    version, = fields(raw, header, 0, '>B', 1)
    if version == 0:
        timescale, duration = fields(raw, header, 12, '>II', 8)
    elif version == 1:
        timescale, duration = fields(raw, header, 20, '>IQ', 12)
    else:
        raise BridgeError('unsupported MP4 time header')
    minf = children(raw, unique(media, b'minf'))
    dinf = children(raw, unique(minf, b'dinf'))
    dref = unique(dinf, b'dref')
    if fields(raw, dref, 4, '>I', 4) != (1,):
        raise BridgeError('MP4 external references are not supported')
    refs = children(raw, dref, 8)
    if len(refs) != 1 or fields(raw, unique(refs, b'url '), 0, '>I', 4) != (1,) or refs[0][2] - refs[0][1] != 12:
        raise BridgeError('MP4 external references are not supported')
    stbl = children(raw, unique(minf, b'stbl'))
    stsd = unique(stbl, b'stsd')
    codecs = children(raw, stsd, 8)
    if fields(raw, stsd, 4, '>I', 4) != (1,) or len(codecs) != 1 or codecs[0][0] not in (b'avc1', b'avc3'):
        raise BridgeError('expected one H.264 sample entry')
    if fields(raw, codecs[0], 6, '>H', 2) != (1,):
        raise BridgeError('unexpected sample data reference')
    width, height = fields(raw, codecs[0], 24, '>HH', 4)
    _, nframes = fields(raw, unique(stbl, b'stsz'), 4, '>II', 8)
    stts = unique(stbl, b'stts')
    if fields(raw, stts, 4, '>I', 4) != (1,):
        raise BridgeError('expected constant frame rate')
    n, step = fields(raw, stts, 8, '>II', 8)
    if not timescale or not step or n != nframes or duration != n * step or timescale % step:
        raise BridgeError('inconsistent MP4 frame timing')
    metadata = [b for layer in (movie, track, media) for b in layer if b[0] in {b'udta', b'meta', b'uuid'}]
    return (width, height, nframes, timescale // step), metadata


def clip_info(raw):
    return inspect_mp4(raw)[0]


def workflow_video_profile(profile):
    w, h, frames, fps = profile
    if (type(w) is not int or type(h) is not int or type(frames) is not int
            or type(fps) not in (int, float) or not 1 <= fps <= WORKFLOW_MAX_FPS or int(fps) != fps
            or not 2 <= min(w, h) <= WORKFLOW_SHORT_SIDE or max(w, h) > WORKFLOW_MAX_SIDE
            or w % 2 or h % 2 or not 1 <= frames <= WORKFLOW_MAX_FRAMES):
        raise BridgeError('workflow MP4 requires even dimensions within 720p, 1–33 frames and integer 1–30 fps')
    return w, h, frames, int(fps)


def clean_mp4(raw, *, profile=PROFILE):
    profile = workflow_video_profile(profile) if profile != PROFILE else PROFILE
    info, metadata = inspect_mp4(raw)
    if info != profile:
        w, h, frames, fps = profile
        raise BridgeError(f'MP4 must be H.264 {w}x{h}, {frames} frames, {fps} fps, without audio')
    result = bytearray(raw)
    for _, start, end in metadata:
        # Preserve offsets of all media data; replace private tags with padding.
        result[start+4:end] = b'free' + bytes(end - start - 8)
    return bytes(result)


def checked_decode(raw, *, normalize=False, profile=PROFILE, byte_limit=MAX_VIDEO_INPUT):
    raw = clean_mp4(raw, profile=profile)
    w, h, frames, fps = profile
    # libavcodec checks stride-aligned storage too (e.g. 720 wide may use
    # 768). This is only an allocation ceiling; showinfo checks visible size.
    aligned_pixels = ((w + 63) // 64 * 64) * ((h + 63) // 64 * 64)
    with TemporaryDirectory(prefix='comfy-bridge-vace-') as tmp:
        source, target = Path(tmp, 'in.mp4'), Path(tmp, 'out.mp4')
        source.write_bytes(raw)
        # Fixed subprocess, decoder, input and limits. Read at most one frame
        # past the profile to detect excess decoded frames, without GPU work.
        try:
            binary = bundled_ffmpeg()
            argv = [binary, '-nostdin', '-hide_banner', '-nostats', '-loglevel', 'info', '-xerror',
                    '-max_alloc', str(64 << 20), '-filter_threads', '1', '-threads', '1',
                    '-err_detect', 'explode', '-max_pixels', str(aligned_pixels), '-protocol_whitelist', 'file',
                    '-f', 'mov', '-enable_drefs', '0', '-use_absolute_path', '0', '-c:v', 'h264', '-i', str(source),
                    '-map', '0:v:0', '-an', '-sn', '-dn', '-map_metadata', '-1', '-map_chapters', '-1',
                    '-vf', 'showinfo=checksum=0', '-frames:v', str(frames + 1)]
            if normalize:
                argv += ['-c:v', 'libx264', '-threads', '1', '-preset', 'veryfast', '-crf', '21',
                         '-pix_fmt', 'yuv420p', '-r', str(fps), '-movflags', '+faststart',
                         '-fs', str(byte_limit), '-f', 'mp4', str(target)]
            else:
                argv += ['-f', 'null', '-']
            completed = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.PIPE, timeout=14, check=True)
        except (RuntimeError, OSError, subprocess.SubprocessError):
            raise BridgeError('bounded H.264 decode failed') from None
        decoded = re.findall(rb'\[Parsed_showinfo_\d+ @ [^\]]+\] n:\s*(\d+)\s+pts:.*?\bs:(\d+)x(\d+)\b', completed.stderr)
        if [tuple(map(int, x)) for x in decoded] != [(i,w,h) for i in range(frames)]:
            raise BridgeError(f'H.264 decode did not yield {frames} frames at {w}x{h}')
        if normalize:
            return clean_mp4(read_file(target, byte_limit), profile=profile)
        return raw


def decode_media(value, limit):
    try:
        data = base64.b64decode(value, validate=True)
    except (TypeError, ValueError):
        raise BridgeError('invalid base64 video media') from None
    if not 0 < len(data) <= limit:
        raise BridgeError('video media exceeds approved limits')
    return data


def prepare_media(cmd, clip_limit, jpg_limit):
    clip = checked_decode(decode_media(cmd['clip'], clip_limit), normalize=True)
    reference = decode_media(cmd['reference'], jpg_limit)
    out = io.BytesIO()
    try:
        with Image.open(io.BytesIO(reference), formats=['JPEG']) as im:
            if im.size != PROFILE[:2]:
                raise ValueError('size')
            im.convert('RGB').save(out, format='JPEG', quality=94)
    except (ValueError, SyntaxError, OSError, Image.DecompressionBombError):
        raise BridgeError('invalid reference JPEG; expected 768x432') from None
    return clip, out.getvalue()


def names(ident):
    return f'bridge-{ident}-control.mp4', f'bridge-{ident}-reference.jpg'


def graph_and_editor(ident, text):
    editor = object_json(read_file(EDITOR, 128 << 10))
    nodes = {n['id']:n for n in editor['nodes']}
    source, reference = names(ident)
    prefix = f'remote/{ident}/video_114'
    editor['extra']['comfy_bridge_title'] = 'Wan VACE 1.3B — Video'
    nodes[145]['widgets_values'][0] = source
    nodes[134]['widgets_values'][0] = reference
    nodes[114]['widgets_values'] = [prefix, 'mp4', 'h264']
    nodes[6]['widgets_values'][0] = text
    nodes[150]['widgets_values'] = ['## Remote Wan VACE 1.3B\n'
                                  'Inputs were uploaded by Comfy Bridge for this job. Output is H.264 MP4.']
    values = {68: ('fps',), 3: ('seed', None, 'steps', 'cfg', 'sampler_name', 'scheduler', 'denoise'),
              48: ('shift',), 106: ('unet_name', 'weight_dtype'), 105: ('vae_name',),
              110: ('clip_name', 'type', 'device'), 49: ('width', 'height', 'length', 'batch_size', 'strength'),
              114: ('filename_prefix', 'format', 'format.codec'), 147: ('low_threshold', 'high_threshold'),
              107: ('lora_name', 'strength_model', 'strength_clip'), 6: ('text',), 7: ('text',),
              145: ('file', None), 134: ('image', None), 58: (), 8: (), 144: ()}
    links = {link[0]: ([str(link[1]), link[2]]) for link in editor['links']}
    graph = {}
    for ident, keys in values.items():
        node = nodes[ident]
        inputs = {k:v for k,v in zip(keys, node.get('widgets_values', [])) if k}
        inputs.update({x['name']: links[x['link']] for x in node['inputs'] if x.get('link') is not None})
        graph[str(ident)] = {'class_type':node['type'], 'inputs':inputs}
    return graph, editor
