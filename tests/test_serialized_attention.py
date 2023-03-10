import unittest

import torch
from torch.nn import functional as F

from models.serialization import ORDERS, curve_codes, serialize_points
from models.serialized_attention import InterleavedRoPE3D, MultiCurveAttention, SerializedGCN, transfer_scores


class SerializationTests(unittest.TestCase):
    def test_skipping_leading_zero_hilbert_passes_is_bit_exact(self):
        from models.serialization import curve_codes
        for active_depth in range(1, 17):
            grid = torch.randint(0, 1 << active_depth, (3, 257, 3))
            for order in ('z', 'z-trans', 'hilbert', 'hilbert-trans'):
                expected = curve_codes(grid, 16, order)
                actual = curve_codes(grid, 16, order, active_depth=active_depth)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_morton_known_octants_and_transposition(self):
        points = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 1, 1]])
        torch.testing.assert_close(curve_codes(points, 1), torch.tensor([0, 1, 2, 4, 7]))
        torch.testing.assert_close(curve_codes(points, 1, 'z-trans'), curve_codes(points[:, [1, 0, 2]], 1))

    def test_hilbert_is_continuous_and_bijective(self):
        for depth in (1, 2, 3):
            axis = torch.arange(1 << depth)
            grid = torch.cartesian_prod(axis, axis, axis)
            for order in ('hilbert', 'hilbert-trans'):
                codes = curve_codes(grid, depth, order)
                sorted_codes, index = codes.sort()
                torch.testing.assert_close(sorted_codes, torch.arange(len(grid)))
                step = (grid[index[1:]] - grid[index[:-1]]).abs().sum(-1)
                self.assertTrue(torch.all(step == 1))

    def test_curves_and_inverses_preserve_every_point(self):
        points = torch.rand(2, 193, 3) * 10 - 5
        orders, inverse = serialize_points(points)
        self.assertEqual(tuple(orders.shape), (2, 4, 193))
        identity = torch.arange(193).expand_as(orders)
        torch.testing.assert_close(orders.gather(-1, inverse), identity)
        self.assertFalse(torch.equal(orders[:, 0], orders[:, 1]))

    def test_range_and_order_validation(self):
        with self.assertRaises(ValueError):
            curve_codes(torch.tensor([[2, 0, 0]]), depth=1)
        with self.assertRaises(ValueError):
            serialize_points(torch.zeros(1, 1, 3), orders=['invalid'])


class RoPETests(unittest.TestCase):
    def test_adjacent_pairs_interleave_xyz(self):
        rope = InterleavedRoPE3D(8)
        x = torch.tensor([[[[1., 0, 1, 0, 1, 0, 1, 0]]]])
        position = torch.tensor([[[0., 0., 1.]]])
        out = rope(x, position)
        torch.testing.assert_close(out[..., :4], x[..., :4])
        torch.testing.assert_close(out[..., 6:], x[..., 6:])
        self.assertAlmostEqual(out[0, 0, 0, 4].item(), torch.cos(torch.tensor(1.)).item(), places=6)
        self.assertAlmostEqual(out[0, 0, 0, 5].item(), torch.sin(torch.tensor(1.)).item(), places=6)

    def test_norms_and_relative_position_translation(self):
        torch.manual_seed(5)
        rope = InterleavedRoPE3D(17).double()
        q, k = torch.randn(2, 3, 13, 17, dtype=torch.float64), torch.randn(2, 3, 13, 17, dtype=torch.float64)
        pos = torch.randn(2, 13, 3, dtype=torch.float64)
        qr, kr = rope(q, pos), rope(k, pos)
        torch.testing.assert_close(qr.norm(dim=-1), q.norm(dim=-1))
        torch.testing.assert_close(qr[..., -1], q[..., -1])
        shifted = pos + torch.tensor([3., -2., 1.], dtype=torch.float64)
        torch.testing.assert_close(qr @ kr.transpose(-1, -2),
                                   rope(q, shifted) @ rope(k, shifted).transpose(-1, -2), atol=1e-10, rtol=1e-10)


class AttentionTests(unittest.TestCase):
    def test_shifted_patches_cross_old_boundaries_without_wrapping(self):
        q = torch.zeros(1, 1, 16, 2)
        value = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16, 1).expand(-1, -1, -1, 2).clone().requires_grad_()
        shifted = MultiCurveAttention(2, 1, patch_size=8, patch_shift=4)
        actual = shifted._patch_attention(q, q, value)
        torch.testing.assert_close(actual[0, 0, :, 0], torch.tensor([1.5] * 4 + [7.5] * 8 + [13.5] * 4))
        cross_boundary = torch.autograd.grad(actual[0, 0, 7, 0], value, retain_graph=True)[0]
        self.assertGreater(float(cross_boundary[0, 0, 8, 0]), 0)
        no_wrap = torch.autograd.grad(actual[0, 0, 0, 0], value)[0]
        self.assertEqual(float(no_wrap[0, 0, 15, 0]), 0)

    def test_patch_attention_matches_full_attention_for_one_patch(self):
        torch.manual_seed(1)
        module = MultiCurveAttention(32, 4, patch_size=32).double()
        points, x = torch.rand(1, 17, 3, dtype=torch.float64), torch.randn(1, 17, 32, dtype=torch.float64)
        orders, inverse = serialize_points(points)
        result = module(x, points, orders, inverse)
        q, k, v = module.qkv(x).reshape(1, 17, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = module.rope(q, points), module.rope(k, points)
        expected = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 17, 32)
        torch.testing.assert_close(result, module.proj(expected), atol=1e-10, rtol=1e-10)

    def test_uneven_patches_batches_and_backward(self):
        module = MultiCurveAttention(32, 4, patch_size=8)
        points = torch.rand(2, 29, 3)
        features = torch.randn(2, 29, 32, requires_grad=True)
        orders, inverse = serialize_points(points)
        result = module(features, points, orders, inverse)
        self.assertEqual(result.shape, features.shape)
        separately = torch.cat([module(features[i:i + 1], points[i:i + 1], orders[i:i + 1], inverse[i:i + 1])
                                for i in range(2)])
        torch.testing.assert_close(result, separately)
        result.square().mean().backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_vectorized_heads_match_separate_curve_patches(self):
        module = MultiCurveAttention(32, 4, patch_size=7, order_offset=1).double()
        points, features = torch.rand(1, 23, 3, dtype=torch.float64), torch.randn(1, 23, 32, dtype=torch.float64)
        orders, inverse = serialize_points(points)
        actual = module(features, points, orders, inverse)
        q, k, v = module.qkv(features).reshape(1, 23, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = module.rope(q, points), module.rope(k, points)
        per_head = []
        for head in range(4):
            curve = (head + 1) % 4
            order = orders[:, curve, None, :, None].expand(1, 1, 23, 8)
            unsort = inverse[:, curve, None, :, None].expand_as(order)
            values = [value[:, head:head + 1].gather(2, order) for value in (q, k, v)]
            patches = [F.scaled_dot_product_attention(*[value[:, :, start:start + 7] for value in values])
                       for start in range(0, 23, 7)]
            per_head.append(torch.cat(patches, dim=2).gather(2, unsort))
        expected = torch.cat(per_head, dim=1).transpose(1, 2).reshape(1, 23, 32)
        torch.testing.assert_close(actual, module.proj(expected), atol=1e-10, rtol=1e-10)

    def test_checkpoint_matches_outputs_and_gradients(self):
        torch.manual_seed(2)
        a = SerializedGCN(4, 32, ['self', 'cross', 'self'], patch_size=8, cross_tokens=6)
        b = SerializedGCN(4, 32, ['self', 'cross', 'self'], patch_size=8, cross_tokens=6, checkpoint_attention=False)
        b.load_state_dict(a.state_dict())
        coords = (torch.rand(1, 3, 23), torch.rand(1, 3, 19))
        features = (torch.randn(1, 32, 23), torch.randn(1, 32, 19))
        out_a, out_b = a(*coords, *features), b(*coords, *features)
        for x, y in zip(out_a, out_b):
            torch.testing.assert_close(x, y)
        sum(x.square().mean() for x in out_a).backward()
        sum(x.square().mean() for x in out_b).backward()
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x.grad, y.grad)

    def test_score_transfer_matches_dense_values_and_gradients(self):
        torch.manual_seed(9)
        args = [torch.randn(19, 8, dtype=torch.float64, requires_grad=True),
                torch.randn(23, 8, dtype=torch.float64, requires_grad=True),
                torch.randn(23, 1, dtype=torch.float64, requires_grad=True),
                torch.tensor(0.7, dtype=torch.float64, requires_grad=True)]
        copied = [value.detach().clone().requires_grad_() for value in args]
        actual = transfer_scores(*args, chunk_size=7)
        q, k, values, temp = copied
        expected = ((q @ k.T) / temp).softmax(-1) @ values
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for x, y in zip(args, copied):
            torch.testing.assert_close(x.grad, y.grad, atol=1e-9, rtol=1e-9)


if __name__ == '__main__':
    unittest.main()
