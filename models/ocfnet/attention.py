"""Keep OCFNet's attention interface and plug in UDPReg's serialized attention."""

import torch
from torch import nn
from torch.nn import functional as F

from models.serialized_attention import SerializedGCN, transfer_scores


class OverlapAttention(nn.Module):
    def __init__(self, heads, channels, nets, rope=True, rope_theta=100., config=None):
        super().__init__()
        self.voxel_size = config.input_voxel_size
        self.score_chunk = config.get('score_transfer_chunk_size', 256)
        self.attention = SerializedGCN(heads, channels, nets,
            patch_size=config.get('attention_patch_size', 128),
            orders=config.get('serialization_orders', ('z', 'z-trans', 'hilbert', 'hilbert-trans')),
            grid_size=config.get('serialization_grid_size', self.voxel_size * 8),
            depth=config.get('serialization_depth', 16), rope_base=config.get('rope_base', 10000.),
            rope_scale=config.get('rope_scale', self.voxel_size * 8),
            cross_tokens=config.get('cross_attention_tokens', 256),
            checkpoint_attention=config.get('checkpoint_attention', True),
            shift_patches=config.get('attention_shift_patches', False))

    def forward(self, source_points, target_points, source, target, source_mask, target_mask):
        outputs = [torch.zeros_like(source), torch.zeros_like(target)]
        for batch in range(len(source)):
            a, b = source_mask[batch], target_mask[batch]
            positions = [source_points[batch, a] * (self.voxel_size * 8),
                         target_points[batch, b] * (self.voxel_size * 8)]
            extent = max(float((cloud.amax(0) - cloud.amin(0)).max()) for cloud in positions)
            bound = int(extent / self.attention.grid_size) + 2
            depth = min(self.attention.depth, max(1, bound.bit_length()))
            result = self.attention(*[value.T[None] for value in positions],
                source[batch, a].T[None], target[batch, b].T[None], serialization_depth=depth)
            outputs[0][batch, a], outputs[1][batch, b] = [value[0].T for value in result]
        return tuple(outputs)

    def transfer_scores(self, source, target, source_scores, target_scores, source_mask, target_mask, temperature):
        with torch.cuda.amp.autocast(enabled=False):
            output = [torch.zeros_like(source_scores, dtype=torch.float32),
                      torch.zeros_like(target_scores, dtype=torch.float32)]
            for batch in range(len(source)):
                a, b = source_mask[batch], target_mask[batch]
                queries = [F.normalize(source[batch, a].float(), dim=-1),
                           F.normalize(target[batch, b].float(), dim=-1)]
                output[0][batch, a] = transfer_scores(queries[0], queries[1], target_scores[batch, b].float(),
                    temperature, self.score_chunk)
                output[1][batch, b] = transfer_scores(queries[1], queries[0], source_scores[batch, a].float(),
                    temperature, self.score_chunk)
        return tuple(output)
