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
        if config.get('attention_backend', 'serialized') != 'serialized':
            raise ValueError('the spconv backbone uses serialized attention')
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
            # spconv 2.3.6's native stem honors autocast, but its implicit-GEMM
            # inference path does not cast weights. Keep inference uniformly
            # fp32 so a native 5x5 stem cannot feed fp16 into fp32 convolutions.
            with torch.cuda.amp.autocast(enabled=False):
                return self._forward(batch)
        return self._forward(batch)

    def _forward(self, batch):
        if not batch['voxel_features'].is_cuda:
            raise RuntimeError('The OCFNet spconv backbone requires CUDA; use --backbone kpconv for CPU diagnostics.')
        tensors = []
        shape = batch['spatial_shape'].tolist()
        for cloud in (0, 1):
            rows = torch.where(batch['voxel_coords'][:, 0] == cloud)[0]
            coordinates = batch['voxel_coords'][rows].clone().int()
            coordinates[:, 0] = 0
            tensors.append(spconv.SparseConvTensor(batch['voxel_features'][rows], coordinates.contiguous(), shape, 1))
        source, target, overlap, saliency = self.backbone(*tensors)
        inverse = batch['voxel_inverse']
        return torch.cat((source, target))[inverse], overlap[inverse], saliency[inverse]
