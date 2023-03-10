def build_model(config):
    """Construct the configured backbone; keep old checkpoints explicitly usable."""
    backbone = config.get('backbone', 'kpconv')
    if backbone == 'spconv':
        from models.spconv_backbone import SparseRegistrationUNet
        return SparseRegistrationUNet(config)
    if backbone == 'kpconv':
        from models.architectures import KPFCNN
        return KPFCNN(config)
    raise ValueError(f'unknown registration backbone: {backbone}')
