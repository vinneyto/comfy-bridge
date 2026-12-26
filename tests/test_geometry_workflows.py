import copy
import json
from pathlib import Path
import unittest
from types import MappingProxyType

from comfy_bridge.common import BridgeError
from comfy_bridge.geometry_workflows import GEOMETRY_MODULES, compile_geometry as compile_graph
from comfy_bridge.workflows import WorkflowMedia


IDENT = '12345678-1234-1234-1234-123456789abc'
EXAMPLES = Path(__file__).resolve().parents[1] / 'examples'
PHOTO = {'photo': WorkflowMedia('png', 1280, 720)}


def example(name):
    return json.loads((EXAMPLES / f'workflow-{name}-api.json').read_text(encoding='utf-8'))


def compile_geometry(graph, ident=IDENT, media=PHOTO):
    return compile_graph(graph, ident, media)


class GeometryWorkflowsTest(unittest.TestCase):
    def test_examples_keep_reviewed_links_and_use_owned_paths(self):
        for name, sink, format in (('hunyuan3d', '10', 'glb'), ('triposplat', '13', 'spz')):
            with self.subTest(format=format):
                raw = example(name)
                original = copy.deepcopy(raw)
                compiled, output, actual = compile_geometry(raw)
                self.assertEqual((output, actual), (sink, format))
                self.assertEqual(raw, original)
                original['1']['inputs']['image'] = f'bridge-{IDENT}-photo.png'
                original[sink]['inputs']['filename_prefix'] = f'remote/{IDENT}/{format}_{sink}'
                self.assertEqual(compiled, original)
                compiled[sink]['inputs']['mesh'][1] = 123
                self.assertEqual(raw[sink]['inputs']['mesh'][1], 0)

    def test_subgraph_ids_jpeg_metadata_and_plain_prefix_are_supported(self):
        raw = example('hunyuan3d')
        renamed = {}
        for node_id, node in reversed(raw.items()):
            for link in (v for v in node['inputs'].values() if type(v) is list):
                link[0] = f'42:{link[0]}'
            renamed[f'42:{node_id}'] = node
        renamed['42:10']['_meta'] = {'title': 'Export mesh'}
        renamed['42:10']['inputs']['filename_prefix'] = '../../%year%/ignored'
        del renamed['42:3']['inputs']['sampling']  # Optional v0.48.0 field; pin its default.
        compiled, output, format = compile_geometry(renamed, media=MappingProxyType({
            'photo': WorkflowMedia('jpeg', 1280, 720),
        }))
        self.assertEqual((output, format), ('42:10', 'glb'))
        self.assertEqual(compiled['42:1']['inputs']['image'], f'bridge-{IDENT}-photo.jpg')
        self.assertEqual(compiled[output]['inputs'], {'mesh': ['42:9', 0],
                                                     'filename_prefix': f'remote/{IDENT}/glb_42010'})
        self.assertNotIn('_meta', compiled[output])
        self.assertEqual(compiled['42:3']['inputs']['sampling'], 'flow')

    def test_geometry_provenance_matches_pinned_registration(self):
        self.assertEqual(GEOMETRY_MODULES, {
            'LoadImage': 'nodes', 'CLIPVisionEncode': 'nodes', 'CLIPVisionLoader': 'nodes',
            'KSampler': 'nodes', 'UNETLoader': 'nodes', 'VAELoader': 'nodes',
            'ImageOnlyCheckpointLoader': 'comfy_extras.nodes_video_model',
            'ModelSamplingAuraFlow': 'comfy_extras.nodes_model_advanced',
            'Hunyuan3Dv2Conditioning': 'comfy_extras.nodes_hunyuan3d',
            'EmptyLatentHunyuan3Dv2': 'comfy_extras.nodes_hunyuan3d',
            'VAEDecodeHunyuan3D': 'comfy_extras.nodes_hunyuan3d',
            'VoxelToMesh': 'comfy_extras.nodes_hunyuan3d',
            'SaveGLB': 'comfy_extras.nodes_save_3d',
            'LoadBackgroundRemovalModel': 'comfy_extras.nodes_bg_removal',
            'RemoveBackground': 'comfy_extras.nodes_bg_removal',
            'TripoSplatPreprocessImage': 'comfy_extras.nodes_triposplat',
            'TripoSplatConditioning': 'comfy_extras.nodes_triposplat',
            'VAEDecodeTripoSplat': 'comfy_extras.nodes_triposplat',
            'SplatToFile3D': 'comfy_extras.nodes_gaussian_splat',
        })
        self.assertEqual(set(GEOMETRY_MODULES), {
            node['class_type'] for name in ('hunyuan3d', 'triposplat') for node in example(name).values()
        })

    def test_rejects_noncanonical_topology_and_wrappers(self):
        graph = example('hunyuan3d')
        tripo = example('triposplat')
        for raw in ([], {'prompt': graph}, {'nodes': []}, {},
                    graph | {'11': graph['2']}, graph | {'11': graph['10']},
                    graph | {'arbitrary': graph['1']},
                    graph | {'9': graph['9'] | {'class_type': ['VoxelToMesh']}},
                    graph | {'10': graph['10'] | {'class_type': 'Save3DAdvanced'}},
                    graph | {'10': graph['10'] | {'_meta': {'side_effect': 'ignored'}}},
                    graph | {'10': graph['10'] | {'_meta': {'title': 'x' * 513}}},
                    graph | {'10': graph['10'] | {'prompt': 'ignored'}},
                    {k: v for k, v in graph.items() if k != '1'},
                    tripo | {'3': tripo['3'] | {'class_type': 'LoadImage'},
                             '1': tripo['3']}):
            with self.subTest(nodes=list(raw)):
                with self.assertRaises(BridgeError):
                    compile_geometry(raw)
        # Same count and node types, but the wrong VAE role and same typed slot.
        tripo['6']['inputs'], tripo['10']['inputs'] = tripo['10']['inputs'], tripo['6']['inputs']
        with self.assertRaises(BridgeError):
            compile_geometry(tripo)

    def test_rejects_bad_inputs_and_unreviewed_literals(self):
        mutations = {
            'hunyuan3d': [
                ('2', 'ckpt_name', 'subdir/hunyuan_3d_v2.1.safetensors'),
                ('3', 'shift', True), ('3', 'sampling', 'img_to_img_velocity'),
                ('4', 'crop', 'none'), ('4', 'clip_vision', ['2', 0]),
                ('4', 'image', ['1', False]), ('4', 'image', ['1', 0.0]),
                ('5', 'clip_vision_output', ['10', 0]),  # cycle
                ('6', 'batch_size', 2), ('6', 'resolution', 4097), ('6', 'resolution', 1023),
                ('7', 'steps', '30'), ('7', 'steps', 0), ('7', 'steps', 41),
                ('7', 'seed', False), ('7', 'seed', -1), ('7', 'seed', 1 << 64),
                ('7', 'denoise', 0.99), ('7', 'cfg', float('nan')), ('7', 'positive', ['5', 1]),
                ('8', 'vae', ['2', 1]), ('8', 'num_chunks', 500000), ('8', 'octree_resolution', 512),
                ('9', 'algorithm', 'basic'), ('10', 'filename_prefix', ['7', 0]),
                ('10', 'filename_prefix', 'a' * 257), ('10', 'format', 'spz'),
                ('10', 'mesh', ['9', 0, 'extra']), ('10', 'mesh', ('9', 0)),
            ],
            'triposplat': [
                ('2', 'bg_removal_name', 'birefnet_hr.safetensors'),
                ('3', 'resolution', 4096), ('4', 'mask', ['1', 1]),
                ('4', 'erode_radius', 0), ('4', 'size', 1025), ('4', 'size', 257),
                ('5', 'clip_name', 'different.safetensors'), ('8', 'weight_dtype', 'fp8_e4m3fn'),
                ('8', 'unet_name', 'different.safetensors'), ('9', 'latent_image', ['7', 0]),
                ('11', 'num_gaussians', 32767), ('11', 'num_gaussians', 65537),
                ('11', 'num_gaussians', 262176), ('11', 'seed', -1), ('12', 'format', 'ply'),
            ],
        }
        for name, changes in mutations.items():
            for node, field, value in changes:
                with self.subTest(graph=name, field=field, value=value):
                    raw = example(name)
                    raw[node]['inputs'][field] = value
                    with self.assertRaises(BridgeError):
                        compile_geometry(raw)
        raw = example('triposplat')
        del raw['11']['inputs']['seed']
        with self.assertRaises(BridgeError):
            compile_geometry(raw)

    def test_only_bounded_numeric_tunables_are_forwarded(self):
        hunyuan = example('hunyuan3d')
        hunyuan['6']['inputs']['resolution'] = 1024
        hunyuan['7']['inputs'].update(seed=(1 << 64) - 1, steps=40)
        compiled, _, _ = compile_geometry(hunyuan)
        self.assertEqual(compiled['6']['inputs']['resolution'], 1024)
        self.assertEqual(compiled['7']['inputs']['seed'], (1 << 64) - 1)
        self.assertEqual(compiled['7']['inputs']['steps'], 40)

        tripo = example('triposplat')
        tripo['4']['inputs']['size'] = 256
        tripo['9']['inputs'].update(seed=0, steps=1)
        tripo['11']['inputs'].update(num_gaussians=32768, seed=(1 << 64) - 1)
        compiled, _, _ = compile_geometry(tripo)
        for node in ('4', '9', '11'):
            self.assertEqual(compiled[node], tripo[node])

    def test_only_one_bounded_still_can_be_bound_by_alias(self):
        graph = example('hunyuan3d')
        for media in (None, {}, {'other': PHOTO['photo']}, PHOTO | {'other': PHOTO['photo']},
                      {'photo': {'format': 'png', 'width': 100, 'height': 100}},
                      *({'photo': asset} for asset in (
                          WorkflowMedia('mp4', 512, 512, 1, 24), WorkflowMedia('png', True, 512),
                          WorkflowMedia('png', 0, 100), WorkflowMedia('png', 2049, 100),
                          WorkflowMedia('jpeg', 2048, 2048), WorkflowMedia('png', 512, 512, True),
                          WorkflowMedia('png', 512, 512, 2), WorkflowMedia('jpeg', 512, 512, 1, 24),
                      ))):
            with self.subTest(media=media):
                with self.assertRaises(BridgeError):
                    compile_geometry(graph, media=media)
        for alias in (f'bridge-{IDENT}-photo.png', '../photo', 'PHOTO', 'https://example.test/a.png', ['1', 0]):
            graph['1']['inputs']['image'] = alias
            with self.subTest(alias=alias):
                with self.assertRaises(BridgeError):
                    compile_geometry(graph)
        graph['1']['inputs']['image'] = '../photo'
        with self.assertRaises(BridgeError):
            compile_geometry(graph, media={'../photo': PHOTO['photo']})
        with self.assertRaises(BridgeError):
            compile_geometry(example('hunyuan3d'), ident='../not-a-job-id')

    def test_preprocess_bounds_intermediate_resize_not_only_photo_area(self):
        raw = example('triposplat')
        photo = {'photo': WorkflowMedia('png', 2048, 512)}
        with self.assertRaises(BridgeError):
            compile_geometry(raw, media=photo)
        raw['4']['inputs']['size'] = 512  # Intermediate resize is 2048×512.
        compile_geometry(raw, media=photo)
        raw['4']['inputs']['size'] = 528  # Still only 2048×512 on input; now 2112×528 internally.
        with self.assertRaises(BridgeError):
            compile_geometry(raw, media=photo)


if __name__ == '__main__':
    unittest.main()
