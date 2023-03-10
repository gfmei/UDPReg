"""Compare local OT row priors on identical frozen predicted distributions."""

import argparse
from functools import partial
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from easydict import EasyDict
import numpy as np
import torch

from configs.models import architectures
from datasets.dataloader import collate_fn_descriptor
from datasets.indoor import IndoorDataset
from lib.probabilistic import local_teacher
from lib.unsupervised_regularizers import confidence_weighted_kl
from lib.utils import load_config, setup_seed
from models.model import UDPReg


def diagnose(args):
    if args.max_pairs<1:
        raise ValueError('max-pairs must be positive')
    setup_seed(19)
    torch.set_num_threads(4)
    cfg=EasyDict(load_config(args.config))
    cfg.update(training_regime='unsupervised',compute_superpoints=False,max_input_points=0)
    cfg.architecture=architectures[cfg.dataset]
    with args.pairs.open('rb') as handle: raw=pickle.load(handle)
    info={key:raw[key][:args.max_pairs] for key in ('src','tgt')}
    dataset=IndoorDataset(info,cfg,data_augmentation=False)
    loader=torch.utils.data.DataLoader(dataset,batch_size=1,num_workers=2,
        collate_fn=partial(collate_fn_descriptor,config=cfg,neighborhood_limits=[]))
    device=torch.device(args.device)
    model=UDPReg(cfg).to(device).eval()
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if state.get('training_regime')!='unsupervised':
        raise ValueError('Checkpoint must be verified as unsupervised')
    model.load_state_dict(state['state_dict']);del state
    rows=[]
    with torch.inference_mode():
        for index,batch in enumerate(loader):
            batch.pop('self_view',None)
            assert set(batch).isdisjoint(('rot','trans','correspondences'))
            batch={key:[item.to(device) for item in value] if isinstance(value,list)
                   else value.to(device) for key,value in batch.items()}
            output=model(batch)
            for side in ('source','target'):
                d=output[side]
                result=dict(pair_index=index,side=side,points=len(d['points']),
                    overlap_mean=float(d['overlap'].mean()),overlap_std=float(d['overlap'].std(unbiased=False)))
                for name,prior in [('uniform',None),('overlap',d['overlap'])]:
                    teacher,residual=local_teacher(d['points'],d['centers'],d['neighbors'],d['mass'],
                        cfg.get('self_transport_epsilon',.05),cfg.get('transport_iterations',30),
                        valid=d['neighbor_mask'],point_mass=prior)
                    loss=confidence_weighted_kl(d['log_probability'],teacher,d['neighbor_mask'],support=prior,
                        confidence_floor=cfg.get('teacher_confidence_floor',.1))
                    result[name]=dict(marginal_residual=float(residual),kl=float(loss))
                rows.append(result)
    summary=dict(checkpoint=str(args.checkpoint.resolve()),pairs=len(info['src']),
        real_annotations_used=False,optimizer_updates=0,
        scope='Same frozen distributions, two row measures; measures transport feasibility, not registration accuracy',
        mean_uniform_residual=float(np.mean([r['uniform']['marginal_residual'] for r in rows])),
        mean_overlap_residual=float(np.mean([r['overlap']['marginal_residual'] for r in rows])),records=rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-pairs',type=int,default=8)
    parser.add_argument('--device',default='cuda')
    diagnose(parser.parse_args())


if __name__=='__main__':
    main()
