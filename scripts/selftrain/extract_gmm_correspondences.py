"""Extract correspondences from a UDPReg checkpoint for teacher fusion.

`--source` defaults to this repository.
Saves, per pair, correspondences as coordinate pairs (frame of each cloud):
  'udp'  : GMM + patch-OT readout (the method's own correspondences)
  'feat' : mutual nearest neighbours of learned descriptors on overlap-weighted samples
"""
import argparse
import pickle
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', default=str(Path(__file__).resolve().parents[2]),
                   help='UDPReg source directory (default: this repository)')
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--pairs', required=True)
    p.add_argument('--indices', default=None)
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--samples', type=int, default=5000)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    sys.path.insert(0, a.source)
    from datasets.dataloader import collate_fn_descriptor
    from datasets.indoor import IndoorDataset
    from lib.utils import load_config, setup_seed
    from models.model import UDPReg

    setup_seed(0)
    config = EasyDict(load_config(a.config))
    config.setdefault('training_regime', 'unsupervised')
    config.update(mode='val', compute_superpoints=False, w_superpoint_consistency=0., max_input_points=0,
                  self_view_probability=0.)
    config.root = a.root
    model = UDPReg(config).cuda().eval()
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    assert state.get('training_regime') == 'unsupervised', 'only unsupervised checkpoints are allowed'
    model.load_state_dict(state['state_dict'])
    names = pickle.load(open(a.pairs, 'rb'))
    indices = np.load(a.indices) if a.indices else np.arange(len(names['src']))
    info = dict(src=[names['src'][i] for i in indices], tgt=[names['tgt'][i] for i in indices])
    dataset = IndoorDataset(info, config, data_augmentation=False)
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=a.workers, pin_memory=True,
                                         collate_fn=partial(collate_fn_descriptor, config=config))
    out, started = {}, time.time()
    rng = np.random.default_rng(0)
    with torch.inference_mode():
        for n, batch in enumerate(loader):
            batch = {k: [x.cuda(non_blocking=True) for x in v] if isinstance(v, list) else v.cuda(non_blocking=True)
                     for k, v in batch.items()}
            with torch.cuda.amp.autocast():
                output = model(batch)
            pairs, conf = model.point_correspondences(output)
            split = int(batch['stack_lengths'][0][0])
            pts = batch['points'][0].float()
            src, tgt = pts[:split], pts[split:]
            feats = F.normalize(output['features'].float(), dim=-1)
            ov = output['overlap'].float()
            rec = dict(udp_src=src[pairs[:, 0]].cpu().numpy().astype(np.float32),
                       udp_tgt=tgt[pairs[:, 1]].cpu().numpy().astype(np.float32),
                       udp_conf=conf.float().cpu().numpy().astype(np.float32))
            sel = []
            for lo, hi in ((0, split), (split, len(pts))):
                w = ov[lo:hi].cpu().numpy().astype(np.float64).clip(1e-6)
                k = min(a.samples, hi - lo)
                sel.append(torch.as_tensor(rng.choice(hi - lo, k, replace=False, p=w / w.sum()), device=pts.device) + lo)
            fs, ft = feats[sel[0]], feats[sel[1]]
            sim = fs @ ft.T
            fwd, bwd = sim.argmax(1), sim.argmax(0)
            mutual = bwd[fwd] == torch.arange(len(fs), device=pts.device)
            i = torch.nonzero(mutual)[:, 0]
            rec.update(feat_src=pts[sel[0][i]].cpu().numpy().astype(np.float32),
                       feat_tgt=pts[sel[1][fwd[i]]].cpu().numpy().astype(np.float32),
                       feat_sim=sim[i, fwd[i]].cpu().numpy().astype(np.float32))
            out[int(indices[n])] = rec
            if (n + 1) % 200 == 0:
                print(f'{n + 1}/{len(indices)} pairs {time.time() - started:.0f}s', flush=True)
    pickle.dump(dict(correspondences=out, checkpoint=a.checkpoint, config=a.config), open(a.output, 'wb'))
    print(f'done {len(out)} pairs in {time.time() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
