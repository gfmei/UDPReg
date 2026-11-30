def build_model(config):
    """Construct the sparse-convolution registration model."""
    backbone = config.get('backbone', 'spconv')
    if backbone != 'spconv':
        raise ValueError(f'unsupported registration backbone: {backbone}; only spconv is available')
    from models.spconv_backbone import SparseRegistrationUNet
    return SparseRegistrationUNet(config)
