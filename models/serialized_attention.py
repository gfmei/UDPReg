"""Multi-curve patch attention and adjacent-pair, axis-interleaved 3D RoPE.

Spatial self-attention follows the PTv3 serialization/patch idea. Cross-cloud
attention uses global pooled tokens: source and target are unaligned, so their
absolute spatial coordinates must not define cross-attention neighborhoods.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from models.serialization import ORDERS, serialize_points


class InterleavedRoPE3D(nn.Module):
    """Rotate adjacent channel pairs, assigning successive pairs to x, y, z.

    Unlike axis chunks, this handles head widths such as 64. An odd final
    channel is left unchanged. RoPE is applied to queries/keys, never values.
    """
    def __init__(self, head_dim, base=10000.0, coord_scale=1.0):
        super().__init__()
        if head_dim < 2 or not math.isfinite(base) or base <= 0 or not math.isfinite(coord_scale) or coord_scale <= 0:
            raise ValueError('RoPE needs head_dim >= 2 and positive finite base/coordinate scale')
        pairs = torch.arange(head_dim // 2)
        self.register_buffer('axes', pairs % 3, persistent=False)
        self.register_buffer('inv_freq', base ** (-(pairs // 3).float() / max(1, math.ceil(len(pairs) / 3))),
                             persistent=False)
        self.coord_scale = coord_scale
        self.rotary_dim = len(pairs) * 2

    def forward(self, x, positions):
        # x: (B, H, N, D); positions: (B, N, 3).
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        phase = positions.to(dtype)[..., self.axes] * self.inv_freq.to(dtype) / self.coord_scale
        cosine, sine = phase.cos().unsqueeze(1), phase.sin().unsqueeze(1)
        pairs = x[..., :self.rotary_dim].to(dtype).reshape(*x.shape[:-1], -1, 2)
        even, odd = pairs.unbind(-1)
        rotated = torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1)
        rotated = rotated.flatten(-2).to(x.dtype)
        return torch.cat((rotated, x[..., self.rotary_dim:]), dim=-1)


class MultiCurveAttention(nn.Module):
    """Give each head one curve, rotating curve assignment between blocks.

    Each head attends within fixed-size serialized patches. A shorter tail is
    processed separately, without padded keys or a large attention mask.
    """
    def __init__(self, channels, heads, patch_size=128, rope_base=10000., rope_scale=1., order_offset=0, patch_shift=0):
        super().__init__()
        if channels % heads or channels // heads < 2 or patch_size < 1:
            raise ValueError('attention needs divisible channels/heads and a positive patch size')
        self.heads, self.dim, self.patch_size = heads, channels // heads, patch_size
        self.order_offset = order_offset
        if not 0 <= patch_shift < patch_size:
            raise ValueError('patch shift must be between zero and patch size')
        self.patch_shift = patch_shift
        self.qkv, self.proj = nn.Linear(channels, channels * 3), nn.Linear(channels, channels)
        self.rope = InterleavedRoPE3D(self.dim, rope_base, rope_scale)

    def _patch_attention(self, q, k, v):
        prefix = min(self.patch_shift, q.shape[-2]) if q.shape[-2] > self.patch_size else 0
        if prefix:
            first = F.scaled_dot_product_attention(q[:, :, :prefix], k[:, :, :prefix], v[:, :, :prefix])
            rest = self._unshifted_attention(q[:, :, prefix:], k[:, :, prefix:], v[:, :, prefix:])
            return torch.cat((first, rest), dim=-2)
        return self._unshifted_attention(q, k, v)

    def _unshifted_attention(self, q, k, v):
        b, h, n, d = q.shape
        size = min(self.patch_size, n)
        full = n // size * size

        def pack(value):
            return value[:, :, :full].reshape(b, h, -1, size, d).permute(0, 2, 1, 3, 4).reshape(-1, h, size, d)

        attended = F.scaled_dot_product_attention(pack(q), pack(k), pack(v))
        attended = attended.reshape(b, -1, h, size, d).permute(0, 2, 1, 3, 4).reshape(b, h, full, d)
        if full < n:
            tail = F.scaled_dot_product_attention(q[:, :, full:], k[:, :, full:], v[:, :, full:])
            attended = torch.cat((attended, tail), dim=2)
        return attended

    def forward(self, x, positions, orders, inverses):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, self.dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rope(q, positions), self.rope(k, positions)
        curves = orders.shape[1]
        # Heads are independent in SDPA, so each can use a different point
        # permutation in the same fused call rather than looping over curves.
        curve_ids = (torch.arange(self.heads, device=orders.device) + self.order_offset) % curves
        permutation = orders[:, curve_ids, :, None].expand(b, self.heads, n, self.dim)
        inverse = inverses[:, curve_ids, :, None].expand_as(permutation)
        attended = self._patch_attention(*(value.gather(2, permutation) for value in (q, k, v)))
        output = attended.gather(2, inverse)
        return self.proj(output.transpose(1, 2).reshape(b, n, c))


class SerializedBlock(nn.Module):
    def __init__(self, channels, heads, **kwargs):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.attn = MultiCurveAttention(channels, heads, **kwargs)
        self.ffn = nn.Sequential(nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels))

    def forward(self, x, positions, orders, inverses):
        x = x + self.attn(self.norm1(x), positions, orders, inverses)
        return x + self.ffn(self.norm2(x))


class PooledCrossAttention(nn.Module):
    """Global cross attention with a bounded number of reference tokens."""
    def __init__(self, channels, heads, max_tokens=256, order_index=0):
        super().__init__()
        if max_tokens < 1:
            raise ValueError('max cross tokens must be positive')
        self.heads, self.dim, self.max_tokens, self.order_index = heads, channels // heads, max_tokens, order_index
        self.norm, self.source_norm = nn.LayerNorm(channels), nn.LayerNorm(channels)
        self.q, self.kv, self.proj = nn.Linear(channels, channels), nn.Linear(channels, channels * 2), nn.Linear(channels, channels)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, channels * 2), nn.GELU(), nn.Linear(channels * 2, channels))

    def forward(self, x, source, source_orders):
        b, n, c = x.shape
        if source.shape[1] > self.max_tokens:
            order = source_orders[:, self.order_index % source_orders.shape[1]]
            source = source.gather(1, order[..., None].expand_as(source))
            source = F.adaptive_avg_pool1d(source.transpose(1, 2), self.max_tokens).transpose(1, 2)
        q = self.q(self.norm(x)).reshape(b, n, self.heads, self.dim).transpose(1, 2)
        k, v = self.kv(self.source_norm(source)).reshape(b, -1, 2, self.heads, self.dim).permute(2, 0, 3, 1, 4).unbind(0)
        message = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(message)
        return x + self.ffn(self.ffn_norm(x))


class SerializedGCN(nn.Module):
    def __init__(self, heads, channels, layer_names, patch_size=128, orders=ORDERS,
                 grid_size=0.2, depth=16, rope_base=10000., rope_scale=1.,
                 cross_tokens=256, checkpoint_attention=True, shift_patches=False):
        super().__init__()
        if channels % heads or not orders or any(order not in ORDERS for order in orders):
            raise ValueError('invalid attention head count or serialization orders')
        self.orders, self.grid_size, self.depth = tuple(orders), grid_size, depth
        self.names, self.use_checkpoint = tuple(layer_names), checkpoint_attention
        self.layers = nn.ModuleList()
        order_offset = 0
        for name in self.names:
            if name == 'self':
                self.layers.append(SerializedBlock(channels, heads, patch_size=patch_size, rope_base=rope_base,
                                                    rope_scale=rope_scale, order_offset=order_offset,
                                                    patch_shift=patch_size // 2 if shift_patches and order_offset % 2 else 0))
                order_offset += 1
            elif name == 'cross':
                self.layers.append(PooledCrossAttention(channels, heads, cross_tokens, order_offset))
            else:
                raise ValueError(f'unknown attention layer: {name}')

    def forward(self, coords0, coords1, desc0, desc1, serialized_orders=None, serialization_depth=None):
        positions = [coords0.transpose(1, 2), coords1.transpose(1, 2)]
        features = [desc0.transpose(1, 2), desc1.transpose(1, 2)]
        orders, inverses = [], []
        depth = self.depth if serialization_depth is None else serialization_depth
        if not 1 <= depth <= self.depth:
            raise ValueError('runtime serialization depth must fit the configured maximum')
        for i, coords in enumerate(positions):
            if serialized_orders is None:
                order, inverse = serialize_points(coords, self.grid_size, depth, self.orders)
            else:
                order = serialized_orders[i]
                order = order.unsqueeze(0) if order.ndim == 2 else order
                inverse = torch.empty_like(order)
                inverse.scatter_(-1, order, torch.arange(coords.shape[1], device=order.device).expand_as(order))
            orders.append(order)
            inverses.append(inverse)
        for name, layer in zip(self.names, self.layers):
            if name == 'self':
                args = [(features[i], positions[i], orders[i], inverses[i]) for i in range(2)]
            else:
                # Both directions see the same pre-update features.
                args = [(features[i], features[1 - i], orders[1 - i]) for i in range(2)]
            if self.training and self.use_checkpoint and torch.is_grad_enabled():
                features = [checkpoint(layer, *entry, use_reentrant=False) for entry in args]
            else:
                features = [layer(*entry) for entry in args]
        return tuple(value.transpose(1, 2) for value in features)


def transfer_scores(queries, keys, scores, temperature, chunk_size=256):
    """Exact softmax score transfer, with bounded query chunks in forward/backward.

    Repeating the scalar values across head channels permits fused SDPA kernels.
    Checkpointing prevents fallback implementations from retaining all N*M logits.
    """
    if chunk_size < 1:
        raise ValueError('score transfer chunk size must be positive')
    channels = queries.shape[-1]

    def attend(query, key, value, temp):
        q = (query * (math.sqrt(channels) / temp))[None, None]
        k = key[None, None]
        v = value.expand(-1, channels).contiguous()[None, None]
        return F.scaled_dot_product_attention(q, k, v)[0, 0, :, :1]

    output = []
    for query in queries.split(chunk_size):
        if torch.is_grad_enabled() and any(value.requires_grad for value in (query, keys, scores, temperature)):
            output.append(checkpoint(attend, query, keys, scores, temperature, use_reentrant=False))
        else:
            output.append(attend(query, keys, scores, temperature))
    return torch.cat(output, dim=0)
