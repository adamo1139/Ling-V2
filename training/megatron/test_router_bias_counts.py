"""CPU regression against actual Megatron methods, without CUDA/distributed imports.

AST extraction omits module imports/initialization only; routing kernels and
counter methods execute unchanged from the supplied checkout.
"""
import argparse
import ast
import math
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
import unittest
import torch

ROOT = Path(__file__).resolve().parents[2] / 'Megatron-LM-core_v0.13.0'


def load_router(root):
    ns = dict(torch=torch, Optional=Optional, partial=partial, math=math)
    source = ast.parse((root / 'megatron/core/transformer/moe/moe_utils.py').read_text())
    names = {'get_capacity', 'group_limited_topk', 'topk_softmax_with_capacity'}
    nodes = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'moe_utils.py', 'exec'), ns)
    source = ast.parse((root / 'megatron/core/transformer/moe/router.py').read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'TopKRouter')
    names = {'_accumulate_expert_counts', 'routing', 'aux_loss_load_balancing',
             'seq_aux_loss_load_balancing', 'compute_routing_scores_for_aux_loss'}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=methods, type_ignores=[]), 'router.py', 'exec'), ns)
    # Auxiliary coefficient is zero; these callables are never evaluated.
    ns['switch_load_balancing_loss_func'] = ns['sequence_load_balancing_loss_func'] = lambda **kw: None
    cls = type('CPURouter', (), {n.name: ns[n.name] for n in methods})
    router = cls()
    router.config = SimpleNamespace(num_moe_experts=4, moe_expert_capacity_factor=1.25,
        moe_pad_expert_input_to_capacity=True, moe_token_drop_policy='probs',
        moe_router_pre_softmax=False, moe_router_num_groups=None, moe_router_group_topk=None,
        moe_router_topk_scaling_factor=1.0, deterministic_mode=False)
    router.topk = 2
    router.score_function = 'sigmoid'
    router.expert_bias = torch.zeros(4)
    router.local_tokens_per_expert = torch.zeros(4)
    router.enable_expert_bias = router.training = True
    router.apply_z_loss = lambda logits: logits
    router.apply_load_balancing_loss = lambda activation, **kw: activation
    return router


class BiasCountsTests(unittest.TestCase):
    def test_hf_group_selection_matches_megatron(self):
        source = ast.parse((ROOT / 'megatron/core/transformer/moe/moe_utils.py').read_text())
        node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'group_limited_topk')
        ns = {'torch': torch}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'moe_utils.py', 'exec'), ns)
        # Top-2 prefers group 0, while the full group sum prefers group 2.
        scores = torch.full((1, 128), 0.01)
        scores[0, :2] = 0.99
        scores[0, 16:32] = 0.8
        scores[0, 32:48] = 0.7
        for directory in ('models', 'bailing_arch_files'):
            path = Path(__file__).resolve().parents[2] / directory / 'modeling_bailing_moe_v2.py'
            tree = ast.parse(path.read_text())
            cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BailingMoeV2Gate')
            method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'group_limited_topk')
            hf = {'torch': torch}
            exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), hf)
            for k in (4, 32):
                with self.subTest(directory=directory, topk=k):
                    gate = SimpleNamespace(n_group=8, num_experts=128, top_k=k, topk_group=2)
                    values, indices = hf['group_limited_topk'](gate, scores)
                    expected_values, expected_indices = ns['group_limited_topk'](scores, k, 1, 128, 8, 2)
                    torch.testing.assert_close(indices, expected_indices)
                    torch.testing.assert_close(values, expected_values)

    def test_original_demand_and_guards(self):
        logits = torch.tensor([4., 3., -3., -4.]).repeat(16, 1, 1)
        for mode in ('none', 'aux_loss', 'seq_aux_loss'):
            for capacity, pad in ((1.25, True), (1.25, False), (None, False)):
                with self.subTest(mode=mode, capacity=capacity, pad=pad):
                    router = load_router(ROOT)
                    router.routing_type = mode
                    router.config.moe_expert_capacity_factor = capacity
                    router.config.moe_pad_expert_input_to_capacity = pad
                    _, mapping = router.routing(logits)
                    torch.testing.assert_close(router.local_tokens_per_expert, torch.tensor([16.,16.,0.,0.]))
                    if pad:
                        self.assertEqual(mapping.sum(0).tolist(), [10,10,10,10])
                    counts = router.local_tokens_per_expert
                    self.assertEqual(torch.sign(counts.mean()-counts).tolist(), [-1.,-1.,1.,1.])
                    with torch.no_grad():
                        router.routing(logits)
                    torch.testing.assert_close(counts, torch.tensor([16.,16.,0.,0.]))
                    router.training = False
                    router.routing(logits)
                    torch.testing.assert_close(counts, torch.tensor([16.,16.,0.,0.]))
                    router.training = True
                    router.routing(logits)
                    torch.testing.assert_close(counts, torch.tensor([32.,32.,0.,0.]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--megatron-path', type=Path, default=ROOT)
    args, remaining = parser.parse_known_args()
    ROOT = args.megatron_path
    unittest.main(argv=[__file__] + remaining)
