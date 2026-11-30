import unittest

import torch

from cmuon import CMuonAdamW, newton_schulz, tag_cmuon_parameter


def reference_ns(matrix):
    x = matrix.clone()
    if not torch.count_nonzero(x):
        return x
    x /= torch.linalg.vector_norm(x)
    for _ in range(5):
        gram = x @ x.T
        x = 3.4445 * x + (-4.7750 * gram + 2.0315 * gram @ gram) @ x
    return x


class TestCMuon(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2026)

    def test_batched_ns(self):
        for shape in [(3, 5), (5, 3)]:
            rank_one = torch.randn(shape[0], 1) @ torch.randn(1, shape[1])
            matrices = torch.stack([torch.zeros(shape), rank_one, 500 * torch.randn(shape)])
            expected = torch.stack([reference_ns(x) for x in matrices])
            torch.testing.assert_close(newton_schulz(matrices), expected, atol=1e-5, rtol=1e-4)

    def test_parameter_assignment(self):
        cases = [
            ("self_attention.linear_qkv.weight", (3072, 1), 128),
            ("self_attention.linear_proj.weight", (8, 8), 8),
            ("mlp.linear_fc1.weight", (16, 8), 8),
            ("mlp.linear_fc2.weight", (8, 8), 8),
            ("mlp.experts.linear_fc1.weight127", (6, 8), 3),
            ("mlp.shared_experts.linear_fc1.weight", (6, 8), 3),
            ("mlp.experts.linear_fc2.weight0", (8, 3), 8),
            ("mlp.shared_experts.linear_fc2.weight", (8, 3), 8),
            ("mlp.router.weight", (4, 8), None),
            ("mlp.linear_fc1.layer_norm_weight", (8,), None),
            ("self_attention.linear_qkv.layer_norm_weight", (8,), None),
            ("self_attention.q_layernorm.weight", (8,), None),
            ("embedding.word_embeddings.weight", (16, 8), None),
            ("output_layer.weight", (16, 8), None),
        ]
        for name, shape, expected in cases:
            with self.subTest(name=name):
                param = torch.nn.Parameter(torch.empty(shape))
                tag_cmuon_parameter("module.decoder.layers.0." + name, param, 128)
                self.assertEqual(getattr(param, "cmuon_rows", None), expected)
                if name.endswith("linear_qkv.weight"):
                    self.assertEqual(param.shape[0], (16 + 2 * 4) * param.cmuon_rows)

    def test_shared_stack_uses_each_parameters_live_group(self):
        # The two tagged weights have the same shape and chunk size.
        tagged = [torch.randn(6, 4), torch.randn(6, 4)]
        untagged = [torch.randn(5), torch.randn(4, 2)]
        expected = [p.clone() for p in tagged]
        adam_reference = [p.clone() for p in untagged]
        momentum = [torch.zeros_like(p) for p in tagged]
        for p in tagged:
            p.cmuon_rows = 2
        defaults = dict(lr=0.01, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8)
        opt = CMuonAdamW([{"params": [p, q]} for p, q in zip(tagged, untagged)], **defaults)
        adam = torch.optim.AdamW([{"params": [q]} for q in adam_reference], **defaults)
        for step in (1, 2):
            for i, p in enumerate(tagged):
                lr, wd = 0.01 * (i + step), 0.2 * (i + step - 1)
                opt.param_groups[i].update(lr=lr, weight_decay=wd)
                adam.param_groups[i].update(lr=lr, weight_decay=wd)
                p.grad = torch.randn_like(p)
                untagged[i].grad = torch.randn_like(untagged[i])
                adam_reference[i].grad = untagged[i].grad.clone()
                momentum[i].mul_(0.95).add_(p.grad)
                direction = p.grad + 0.95 * momentum[i]
                updates = torch.cat([reference_ns(x) for x in direction.split(2)])
                expected[i].mul_(1 - lr * wd).add_(updates, alpha=-lr * 0.2 * 4**0.5)
            opt.step()
            adam.step()
            for actual, ref in zip(tagged + untagged, expected + adam_reference):
                torch.testing.assert_close(actual, ref)

    def test_skip_missing_gradients(self):
        for tagged in (True, False):
            p = torch.ones(3, 4)
            if tagged:
                p.cmuon_rows = 3
            opt = CMuonAdamW([p], lr=0.1, weight_decay=1.0, betas=(0.9, 0.95), eps=1e-8)
            opt.step()
            self.assertFalse(opt.state)
            torch.testing.assert_close(p, torch.ones_like(p))


if __name__ == "__main__":
    unittest.main()
