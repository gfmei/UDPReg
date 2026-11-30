"""UDPReg's full-point interface to the imported OCFNet ResUNetBN2C."""

import torch
from torch import nn
from easydict import EasyDict

try:
    import spconv.pytorch as spconv
except ImportError as error:
    raise ImportError('Install requirements-spconv.txt for CUDA 12, or the matching spconv CUDA wheel.') from error

from models.ocfnet.common import SparseInstanceNorm
from models.ocfnet.resunet import ResUNetBN2C


class SparseRegistrationUNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        adapted = EasyDict(dict(config))
        adapted.update(voxel_size=config.input_voxel_size, out_feats_dim=config.final_feats_dim,
            attention_feats_dim=config.gnn_feats_dim, normalize_feature=True,
            bn_momentum=config.get('bn_momentum', .05),
            conv1_kernel_size=config.get('sparse_stem_kernel_size', 5))
        self.backbone = ResUNetBN2C(adapted)

    @property
    def final(self):
        return self.backbone.final

    def forward(self, batch, is_normal=False):
        if not self.training:
            # spconv's implicit-GEMM inference path does not cast weights under
            # autocast, so inference runs in fp32.
            with torch.cuda.amp.autocast(enabled=False):
                return self._forward(batch)
        return self._forward(batch)

    def _forward(self, batch):
        if not batch['voxel_features'].is_cuda:
            raise RuntimeError('The OCFNet spconv backbone requires CUDA.')
        # Clouds are stacked source_0, target_0, source_1, ...: all sources form
        # one sparse batch and all targets another, indexed by pair. Attention
        # and instance normalization inside the backbone are per pair.
        clouds = batch['voxel_coords'][:, 0].long()
        pairs = int(len(batch['voxel_offsets']) // 2)
        if pairs < 1 or len(batch['voxel_offsets']) % 2:
            raise ValueError('sparse inputs must stack source/target clouds in pairs')
        tensors, rows = [], []
        shape = batch['spatial_shape'].tolist()
        for side in (0, 1):
            selected = torch.where(clouds % 2 == side)[0]
            coordinates = batch['voxel_coords'][selected].clone().int()
            coordinates[:, 0] = coordinates[:, 0] // 2
            tensors.append(spconv.SparseConvTensor(batch['voxel_features'][selected], coordinates.contiguous(),
                                                   shape, pairs))
            rows.append(selected)
        source, target, overlap, saliency = self.backbone(*tensors)
        # The decoder restores the input voxel order of each side; scatter both
        # sides back to the collated voxel order before mapping to points.
        order = torch.cat(rows)
        features = torch.cat((source, target))

        def restore(values):
            out = values.new_empty(values.shape)
            out[order] = values
            return out

        inverse = batch['voxel_inverse']
        return restore(features)[inverse], restore(overlap)[inverse], restore(saliency)[inverse]
