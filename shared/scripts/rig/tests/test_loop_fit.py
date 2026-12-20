"""GGUF byte counts and physical versus logical layers."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fit


class LoopFit(unittest.TestCase):
    def test_packed_block_sizes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'header.gguf'
            for kind, elements, expected in ((40, 64, 36), (41, 128, 18), (42, 64, 18)):
                path.write_bytes(struct.pack('<4sIQQQ1sIQIQ', b'GGUF', 3, 1, 0, 1, b'x', 1, elements, kind, 0))
                self.assertEqual(fit.read_header(str(path))[1], {'x': expected})

    def test_revisited_layers_have_distinct_cache_but_shared_weights(self):
        values = {'block_count': 4, 'embedding_length': 128, 'attention.head_count': 2,
                  'attention.head_count_kv': [2, 1, 2, 2], 'attention.sliding_window': 1024,
                  'attention.sliding_window_pattern': [False, True, False, True],
                  'loop.start': 1, 'loop.end': 3, 'loop.count': 3}
        meta = {'general.architecture': 'inkling2_loop'}
        meta.update({'inkling2_loop.' + k: v for k, v in values.items()})
        shape = fit.shape_from_header(meta, {f'blk.{i}.attn_q.weight': 32 for i in range(4)})
        self.assertEqual(shape.n_layers, 8)
        self.assertEqual(sum(shape.weights), 128)
        self.assertEqual(shape.kv_per_token[4:], shape.kv_per_token[1:3] * 2)
        self.assertEqual(shape.kv_window[4:], [1024, None] * 2)
        self.assertEqual(len(shape.fixed_state), 8)
        meta['inkling2_loop.loop.end'] = 5
        with self.assertRaises(fit.FitError):
            fit.shape_from_header(meta, {})

    def test_whole_model_loops_multiply_kv_but_not_weights(self):
        values = {'block_count': 2, 'embedding_length': 128, 'attention.head_count': 2,
                  'attention.head_count_kv': 1, 'attention.key_length': 64,
                  'attention.value_length': 64, 'num_loops': 2}
        meta = {'general.architecture': 'nanbeige'}
        meta.update({'nanbeige.' + k: v for k, v in values.items()})
        shape = fit.shape_from_header(meta, {f'blk.{i}.attn_q.weight': 32 for i in range(2)})
        self.assertEqual(shape.kv_per_token, [2 * (64 + 64) * 34 / 32] * 2)
        self.assertEqual(sum(shape.weights), 64)
        self.assertIn('looped transformer: 2 KV streams', shape.notes)
