import copy
import unittest
from dataclasses import replace

from comfy_bridge.common import BridgeError, NODES
from comfy_bridge.video import graph_and_editor
from comfy_bridge.workflows import REVIEWED_NODES, WorkflowMedia, WorkflowPolicy, compile_workflow, workflow_input_filename

JOB = '12345678-1234-1234-1234-123456789abc'
OTHER = '12345678-1234-1234-1234-123456789abd'


def node(class_type, **inputs):
    return {'class_type': class_type, 'inputs': inputs}


def image_graph():
    return {'7:2': node('SaveImage', images=['42', 0]),
            '42': node('EmptyImage', width=640, height=480, batch_size=1, color=0)}


def masked_graph():
    graph, _ = graph_and_editor(JOB, 'Edit the subject only.')
    graph['106']['inputs']['unet_name'] = 'wan2.1_vace_14B_fp8_e4m3fn.safetensors'
    graph.pop('107')  # The fixed preset's LoRA targets the 1.3B checkpoint.
    graph['48']['inputs']['model'] = ['106', 0]
    for key in ('6', '7'):
        graph[key]['inputs']['clip'] = ['110', 0]
    graph['49']['inputs'].update(width=1280, height=720, length=81, control_masks=['602', 0])
    graph['145']['inputs']['file'] = 'control'
    graph['134']['inputs']['image'] = 'reference'
    graph['601'] = node('LoadVideo', file='mask')
    graph['603'] = node('GetVideoComponents', video=['601', 0])
    graph['602'] = node('ImageToMask', image=['603', 0], channel='red')
    graph['8'] = node('VAEDecodeTiled', samples=['58', 0], vae=['105', 0],
                      tile_size=256, overlap=64, temporal_size=16, temporal_overlap=4)
    graph['68']['inputs']['fps'] = ['144', 2]
    return graph


class WorkflowCompilerTests(unittest.TestCase):
    def setUp(self):
        self.compile = compile_workflow
        self.policy = WorkflowPolicy()
        self.filename = workflow_input_filename
        self.media_type = WorkflowMedia
        self.reviewed = REVIEWED_NODES
        self.media = {
            'control': self.media_type('mp4', 1280, 720, 81, 16),
            'reference': self.media_type('jpeg', 1280, 720),
            'mask': self.media_type('mp4', 1280, 720, 81, 16),
        }

    def test_pure_image_graph_with_namespaced_ids_and_discarded_metadata(self):
        raw = image_graph()
        raw['7:2']['inputs']['filename_prefix'] = '/irrelevant/user/prefix'
        raw['42']['_meta'] = {'title': 'Editing UI only'}
        before = copy.deepcopy(raw)
        compiled, output = self.compile(raw, JOB)
        self.assertEqual(raw, before)
        self.assertEqual(output, '7:2')
        self.assertEqual(compiled['7:2']['inputs']['filename_prefix'], f'remote/{JOB}/image_702')
        self.assertNotIn('_meta', compiled['42'])
        compiled['7:2']['inputs']['images'][0] = '64'
        self.assertEqual(raw, before)

    def test_existing_fixed_wan_api_graph_matches_v048_contract(self):
        raw, _ = graph_and_editor(JOB, 'Edit the subject only.')
        media = {'control': self.media_type('mp4', 768, 432, 33, 16),
                 'reference': self.media_type('jpeg', 768, 432)}
        compiled, output = self.compile(raw, JOB, media=media)
        self.assertEqual((compiled, output), (raw, '114'))

    def test_masked_720p_wan_graph_with_tiled_decode_and_typed_media(self):
        raw = masked_graph()
        compiled, output = self.compile(raw, JOB, media=self.media, installed_nodes=self.reviewed)
        self.assertEqual(output, '114')
        self.assertEqual(compiled['114']['inputs'], {
            'filename_prefix': f'remote/{JOB}/video_114', 'format': 'mp4',
            'format.codec': 'h264', 'video': ['68', 0],
        })
        for ident, field, name in [('145', 'file', 'control'), ('134', 'image', 'reference'),
                                    ('601', 'file', 'mask')]:
            self.assertEqual(compiled[ident]['inputs'][field],
                             self.filename(JOB, name, self.media[name].format))
        self.assertEqual(compiled['49']['inputs']['control_masks'], ['602', 0])
        self.assertEqual(compiled['8']['inputs']['temporal_overlap'], 4)
        self.assertEqual(compiled['68']['inputs']['fps'], ['144', 2])

    def test_different_topologies_and_reordered_node_ids(self):
        graph = {'1008': node('SaveVideo', video=['13', 0]),
                 '13': node('CreateVideo', fps=12.5, images=['999', 0]),
                 '999': node('LoadImage', image='still')}
        media = {'still': self.media_type('png', 64, 32)}
        result, output = self.compile(graph, JOB, media=media)
        self.assertEqual(output, '1008')
        self.assertEqual(result['1008']['inputs']['format'], 'mp4')
        self.assertEqual(result['1008']['inputs']['format.codec'], 'h264')
        self.assertEqual(result['999']['inputs']['image'], f'bridge-{JOB}-still.png')

        graph = masked_graph()
        graph.pop('147')
        graph['49']['inputs']['control_video'] = ['144', 0]
        graph['601'] = node('LoadImage', image='mask')
        graph.pop('603')
        graph['602']['inputs']['image'] = ['601', 0]
        graph = dict(reversed(list(graph.items())))
        result, _ = self.compile(graph, JOB, media=self.media | {'mask': self.media_type('png', 640, 360)})
        self.assertNotIn('147', result)
        self.assertEqual(result['49']['inputs']['control_video'], ['144', 0])

    def test_tiled_encode_and_decode_use_upstream_field_names(self):
        raw = image_graph()
        raw.update({'50': node('VAELoader', vae_name='model.safetensors'),
                    '51': node('VAEEncodeTiled', pixels=['42', 0], vae=['50', 0],
                               tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8),
                    '52': node('VAEDecodeTiled', samples=['51', 0], vae=['50', 0],
                               tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8)})
        raw['7:2']['inputs']['images'] = ['52', 0]
        self.assertEqual(self.compile(raw, JOB)[0]['52'], raw['52'])

    def test_reviewed_previous_nodes_except_the_inline_custom_loader(self):
        self.assertEqual(NODES - self.reviewed, {'LoadImageBase64Nak'})
        raw = {'11': node('PrimitiveStringMultiline', value='A short prompt'),
               '12': node('CLIPLoader', clip_name='enc.safetensors', type='flux3'),
               '13': node('CLIPTextEncode', text=['11', 0], clip=['12', 0]),
               '14': node('VAELoader', vae_name='model.safetensors'),
               '15': node('ReferenceMultiLatent', positive=['13', 0], resolution='keep resolution',
                          vae=['14', 0], **{'images.image0': ['42', 0]}),
               **image_graph()}
        self.assertEqual(self.compile(raw, JOB)[0]['15'], raw['15'])

    def test_unknown_classes_and_unreviewed_keys_are_rejected(self):
        for kind in ['LoadImageBase64Nak', 'VHS_VideoCombine', 'PreviewImage', 'LoadImageOutput',
                     'UnknownNode', 'OpenAIChatNode']:
            with self.subTest(kind=kind), self.assertRaisesRegex(BridgeError, 'reviewed'):
                self.compile(image_graph() | {'3': node(kind)}, JOB, installed_nodes={kind, *self.reviewed})
        for update in [{'cache': True}, {'inputs': {'images': ['42', 0], 'url': 'example.invalid'}}]:
            with self.subTest(update=update), self.assertRaisesRegex(BridgeError, 'field|input'):
                graph = image_graph()
                graph['7:2'].update(update)
                self.compile(graph, JOB)

    def test_model_only_selects_a_plain_safetensors_basename(self):
        for model in ['dir/wan.safetensors', '../wan.safetensors', 'wan.gguf', 'url:wan.safetensors',
                      'wan.safetensors [output]', ['42', 0], '.safetensors']:
            with self.subTest(model=model), self.assertRaisesRegex(BridgeError, 'safetensors'):
                graph = masked_graph()
                graph['106']['inputs']['unet_name'] = model
                self.compile(graph, JOB, media=self.media)

    def test_prompt_has_no_file_backed_embeddings_or_external_selectors(self):
        for text in ['an embedding:local', '(EMBEDDING:local:0.8)', 'https://example.invalid/',
                     'data:image/png;base64,reference', 'a\u0000b', '\ud800']:
            for primitive in [False, True]:
                with self.subTest(text=text, primitive=primitive), self.assertRaisesRegex(BridgeError, 'plain text'):
                    graph = masked_graph()
                    if primitive:
                        graph['333'] = node('PrimitiveStringMultiline', value=text)
                        graph['6']['inputs']['text'] = ['333', 0]
                    else:
                        graph['6']['inputs']['text'] = text
                    self.compile(graph, JOB, media=self.media)

    def test_strict_links_and_dag(self):
        for link, error in [(['99', 0], 'unknown node'), (['42', 1], 'output slot'),
                            (['42', -1], 'link'), (['42', True], 'link'), ([42, 0], 'link'),
                            (['42', 0, 'extra'], 'link'), ('42', 'link')]:
            with self.subTest(link=link), self.assertRaisesRegex(BridgeError, error):
                graph = image_graph()
                graph['7:2']['inputs']['images'] = link
                self.compile(graph, JOB)
        graph = image_graph()
        graph['42'] = node('ImageCrop', image=['7', 0], width=100, height=100, x=0, y=0)
        graph['7'] = node('ImageCrop', image=['42', 0], width=100, height=100, x=0, y=0)
        with self.assertRaisesRegex(BridgeError, 'cycle'):
            self.compile(graph, JOB)
        graph = image_graph() | {'9': node('SolidMask', width=32, height=32, value=1)}
        graph['7:2']['inputs']['images'] = ['9', 0]
        with self.assertRaisesRegex(BridgeError, 'type'):
            self.compile(graph, JOB)

    def test_media_references_require_this_job_and_declared_types(self):
        for value in ['unbound', 'reference', 'mask.mp4', f'bridge-{OTHER}-control.mp4',
                      'control [output]', '/tmp/control.mp4', ['144', 0]]:
            with self.subTest(value=value), self.assertRaisesRegex(BridgeError, 'job-local'):
                graph = masked_graph()
                graph['145']['inputs']['file'] = value
                self.compile(graph, JOB, media=self.media)
        for asset in [self.media_type('gif', 1280, 720), self.media_type('png', 1280, 720, 2),
                      self.media_type('mp4', 1280, 720, 81, None), self.media_type('mp4', 1280, 720, 82, 16),
                      self.media_type('mp4', 2048, 1024, 81, 16), self.media_type('mp4', 1280, 720, 81, 61),
                      {'format': 'mp4', 'width': 1280, 'height': 720}]:
            with self.subTest(asset=asset), self.assertRaises(BridgeError):
                self.compile(masked_graph(), JOB, media=self.media | {'control': asset})
        with self.assertRaises(BridgeError):
            self.filename(JOB, 'control [output]', 'mp4')
        with self.assertRaises(BridgeError):
            self.compile(masked_graph(), JOB, media=self.media | {'unrelated/path': self.media['reference']})

    def test_limits_apply_to_scalars_and_sampling_schedule(self):
        cases = [('49', 'length', 85), ('49', 'length', 80), ('49', 'batch_size', 2),
                 ('49', 'width', 2048), ('49', 'height', 721), ('3', 'steps', 41),
                 ('3', 'denoise', 1e-300), ('3', 'seed', True), ('3', 'cfg', float('nan')),
                 ('3', 'cfg', 10**400), ('3', 'sampler_name', 'dpm_adaptive'),
                 ('8', 'temporal_overlap', 16), ('68', 'fps', 61), ('68', 'fps', ['144', 1])]
        for key, field, value in cases:
            with self.subTest(key=key, field=field), self.assertRaises(BridgeError):
                graph = masked_graph()
                graph[key]['inputs'][field] = value
                self.compile(graph, JOB, media=self.media)
        for graph in ({}, {'nodes': [], 'links': []}, {'0' * 81: node('SaveImage', images=['42', 0])},
                      {str(i): node('EmptyImage', width=16, height=16, batch_size=1, color=0) for i in range(65)}):
            with self.subTest(node_count=len(graph)), self.assertRaises(BridgeError):
                self.compile(graph, JOB)
        big = image_graph() | {str(i): node('PrimitiveStringMultiline', value='雪' * 2000)
                               for i in range(50, 60)}
        with self.assertRaisesRegex(BridgeError, 'size'):
            self.compile(big, JOB)

    def test_resize_checked_against_upstream_frame_envelope(self):
        graph = masked_graph()
        graph['700'] = node('ImageScale', image=['144', 0], upscale_method='bilinear',
                            width=2048, height=1024, crop='disabled')
        graph['147']['inputs']['image'] = ['700', 0]
        with self.assertRaisesRegex(BridgeError, 'pixel.frame'):
            self.compile(graph, JOB, media=self.media)

    def test_composite_checks_frame_repetition_and_mask_resize_together(self):
        graph = image_graph() | {'90': node('EmptyImage', width=2048, height=1024, batch_size=1, color=0),
                                 '91': node('LoadVideo', file='mask'),
                                 '92': node('GetVideoComponents', video=['91', 0]),
                                 '93': node('ImageToMask', image=['92', 0], channel='red'),
                                 '94': node('ImageCompositeMasked', destination=['42', 0], source=['90', 0],
                                            x=0, y=0, resize_source=False, mask=['93', 0])}
        graph['7:2']['inputs']['images'] = ['94', 0]
        with self.assertRaisesRegex(BridgeError, 'pixel.frame'):
            self.compile(graph, JOB, media=self.media)

    def test_composite_checks_resize_before_source_frame_repetition(self):
        graph = {'70': node('LoadVideo', file='control'),
                 '71': node('GetVideoComponents', video=['70', 0]),
                 '72': node('EmptyImage', width=2048, height=1024, batch_size=1, color=0),
                 '73': node('ImageCompositeMasked', destination=['72', 0], source=['71', 0],
                            x=0, y=0, resize_source=True),
                 '74': node('SaveImage', images=['73', 0])}
        with self.assertRaisesRegex(BridgeError, 'pixel.frame'):
            self.compile(graph, JOB, media=self.media)

    def test_composite_bounds_temporary_whole_batch_repeats(self):
        graph = {'70': node('LoadVideo', file='control'),
                 '71': node('GetVideoComponents', video=['70', 0]),
                 '72': node('LoadVideo', file='source'),
                 '73': node('GetVideoComponents', video=['72', 0]),
                 '74': node('ImageCompositeMasked', destination=['71', 0], source=['73', 0],
                            x=0, y=0, resize_source=True),
                 '75': node('SaveImage', images=['74', 0])}
        media = self.media | {'source': self.media_type('mp4', 1280, 720, 50, 16)}
        with self.assertRaisesRegex(BridgeError, 'frame count'):
            self.compile(graph, JOB, media=media)

    def test_wan_reference_padding_must_be_trimmed_at_max_frames(self):
        graph = masked_graph()
        graph['8']['inputs']['samples'] = ['3', 0]
        with self.assertRaisesRegex(BridgeError, 'frame count'):
            self.compile(graph, JOB, media=self.media)

    def test_requires_exactly_one_save_and_pins_save_video_fields(self):
        for graph in [{'42': image_graph()['42']}, image_graph() | {'8': node('SaveImage', images=['42', 0])}]:
            with self.assertRaisesRegex(BridgeError, 'exactly one'):
                self.compile(graph, JOB)
        for update in [{'format': 'webm'}, {'format.codec': 'av1'}, {'codec': 'auto'},
                       {'format.codec.encoding': 're-encode'}, {'format': {'format': 'mp4'}},
                       {'filename_prefix': ['68', 0]}]:
            with self.subTest(update=update), self.assertRaises(BridgeError):
                graph = masked_graph()
                graph['114']['inputs'].update(update)
                self.compile(graph, JOB, media=self.media)
        with self.assertRaisesRegex(BridgeError, 'job ID'):
            self.compile(image_graph(), '../other')

    def test_policy_and_installation_can_only_narrow(self):
        for changes in [{'max_nodes': 65}, {'max_width': 2049}, {'max_frames': 82}, {'max_steps': True},
                        {'allowed_nodes': frozenset({'UnknownNode'})},
                        {'allowed_models': frozenset({'not-a-model'})}]:
            with self.subTest(changes=changes), self.assertRaises(BridgeError):
                replace(self.policy, **changes)
        for kwargs in [{'installed_nodes': {'SaveImage'}},
                       {'policy': replace(self.policy, allowed_nodes=frozenset({'SaveImage'}))},
                       {'policy': replace(self.policy, max_nodes=1)},
                       {'policy': replace(self.policy, max_graph_bytes=64)},
                       {'policy': replace(self.policy, max_width=639)}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(BridgeError):
                self.compile(image_graph(), JOB, **kwargs)
        with self.assertRaisesRegex(BridgeError, 'policy'):
            self.compile(masked_graph(), JOB, media=self.media,
                         policy=replace(self.policy, allowed_models=frozenset({'other.safetensors'})))
        with self.assertRaisesRegex(BridgeError, 'sampling'):
            graph = masked_graph()
            graph['10'] = copy.deepcopy(graph['3'])
            graph['58']['inputs']['samples'] = ['10', 0]
            graph['10']['inputs']['latent_image'] = ['3', 0]
            self.compile(graph, JOB, media=self.media, policy=replace(self.policy, max_total_steps=7))
        self.assertEqual(self.compile(image_graph(), JOB, installed_nodes={'SaveImage', 'EmptyImage', 'UnknownNode'})[1], '7:2')
