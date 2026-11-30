"""Write a filename-only pair list for self-training.

Reads a Predator/3DMatch-style info pickle and keeps only the `src` and `tgt`
filenames. Optionally splits the pairs into scene-preserving shards for
parallel teacher jobs.
"""
import argparse
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--info', required=True, help='e.g. configs/indoor/train_info.pkl')
    p.add_argument('--output', required=True, help='filename-only pair list (.pkl)')
    p.add_argument('--shards', type=int, default=0, help='also write N scene-preserving index shards')
    a = p.parse_args()
    info = pickle.load(open(a.info, 'rb'))
    names = dict(src=[str(s) for s in info['src']], tgt=[str(t) for t in info['tgt']])
    if len(names['src']) != len(names['tgt']) or not names['src']:
        raise ValueError('expected nonempty src/tgt lists of equal length')
    del info
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(names, open(output, 'wb'))
    print(f'{len(names["src"])} pairs -> {output}')
    if a.shards > 0:
        scenes = defaultdict(list)
        for i, src in enumerate(names['src']):
            scenes[Path(src).parent.name].append(i)
        shards = [[] for _ in range(a.shards)]
        # Largest scenes first, each into the currently smallest shard.
        for scene in sorted(scenes, key=lambda s: -len(scenes[s])):
            min(shards, key=len).extend(scenes[scene])
        for k, indices in enumerate(shards):
            path = output.with_name(f'{output.stem}_shard{k}.npy')
            np.save(path, np.asarray(sorted(indices), dtype=np.int64))
            print(f'shard {k}: {len(indices)} pairs -> {path}')


if __name__ == '__main__':
    main()
