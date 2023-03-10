"""Build reproducible filename-only research splits with cloud isolation."""

import argparse
import json
from pathlib import Path, PurePosixPath
import pickle
import posixpath

import numpy as np


def cloud_identity(path):
    return str(PurePosixPath(posixpath.normpath(str(path).replace('\\','/'))).with_suffix(''))


def clouds(pairs):
    return {cloud_identity(path) for key in ('src','tgt') for path in pairs[key]}


def prepare(train, validation, output, train_count=512, val_count=32, seed=20261125):
    if min(train_count,val_count) < 1:
        raise ValueError('Split sizes must be positive')
    for pairs in (train,validation):
        if not pairs['src'] or len(pairs['src'])!=len(pairs['tgt']):
            raise ValueError('Expected nonempty src/tgt filename lists of equal length')
    rng=np.random.default_rng(seed)
    train_ids=rng.choice(len(train['src']),min(train_count,len(train['src'])),replace=False)
    val_ids=rng.choice(len(validation['src']),min(val_count,len(validation['src'])),replace=False)
    subset=lambda pairs,ids:{key:[pairs[key][int(i)] for i in ids] for key in ('src','tgt')}
    warmup,raw_validation=subset(train,train_ids),subset(validation,val_ids)
    seen=clouds(warmup)
    selected=[i for i,(a,b) in enumerate(zip(raw_validation['src'],raw_validation['tgt']))
              if cloud_identity(a) not in seen and cloud_identity(b) not in seen]
    strict_validation=subset(raw_validation,selected)
    holdout=clouds(strict_validation)
    if not selected:
        raise ValueError('No cloud-disjoint validation pairs remain; use fewer warmup pairs or another validation split')
    selected_train=[i for i,(a,b) in enumerate(zip(train['src'],train['tgt']))
                    if cloud_identity(a) not in holdout and cloud_identity(b) not in holdout]
    strict_train=subset(train,selected_train)
    if not selected_train:
        raise ValueError('No training pairs remain after cloud isolation')
    assert not (clouds(strict_train)&holdout) and not (seen&holdout)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    for name,pairs in [('train_pairs',warmup),('val_pairs',raw_validation),
                       ('strict_train_pairs',strict_train),('strict_val_pairs',strict_validation)]:
        with (output/(name+'.pkl')).open('wb') as handle:
            pickle.dump(pairs,handle)
    audit=dict(seed=seed,warmup_pairs=len(warmup['src']),raw_validation_pairs=len(raw_validation['src']),
        strict_validation_pairs=len(strict_validation['src']),strict_validation_clouds=len(holdout),
        filtered_training_pairs=len(strict_train['src']),warmstart_training_cloud_overlap=0,
        filtered_training_cloud_overlap=0,real_annotations_used=False)
    (output/'split_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (output/'train_indices.json').write_text(json.dumps(train_ids.tolist())+'\n')
    (output/'val_indices.json').write_text(json.dumps(val_ids.tolist())+'\n')
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-info',type=Path,default=Path('configs/indoor/train_info.pkl'))
    parser.add_argument('--val-info',type=Path,default=Path('configs/indoor/val_info.pkl'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--train-pairs',type=int,default=512)
    parser.add_argument('--val-pairs',type=int,default=32)
    parser.add_argument('--seed',type=int,default=20261125)
    args=parser.parse_args()
    with args.train_info.open('rb') as handle: train=pickle.load(handle)
    with args.val_info.open('rb') as handle: validation=pickle.load(handle)
    print(json.dumps(prepare(train,validation,args.output,args.train_pairs,args.val_pairs,args.seed),indent=2))


if __name__=='__main__':
    main()
