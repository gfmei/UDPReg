"""Convert pose-graph pseudo labels into a UDPReg frozen geometry-teacher file.

Rows align with the training pair list (filenames only). Each labelled row has
  pose         : 4x4 teacher transform src -> tgt (coordinates of the loaded clouds)
  pairs        : point index pairs within `radius` under that pose (descriptor targets)
  point_counts : (len(src), len(tgt)) as loaded by datasets/indoor.py
Unlabelled pairs are None.
"""
import argparse
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_A = None


def work(job):
    i, src, tgt, T = job
    a = np.load((Path(_A.root) / src).with_suffix('.npy'))
    b = np.load((Path(_A.root) / tgt).with_suffix('.npy'))
    d, j = cKDTree(b).query(a @ T[:3, :3].T + T[:3, 3], distance_upper_bound=_A.radius)
    rows = np.nonzero(np.isfinite(d))[0]
    if len(rows) < _A.min_pairs:
        return i, None
    rng = np.random.default_rng(i)
    if len(rows) > _A.max_pairs:
        rows = np.sort(rng.choice(rows, _A.max_pairs, replace=False))
    pairs = np.stack((rows, j[rows]), -1).astype(np.int32)
    return i, dict(src=src, tgt=tgt, pose=T.astype(np.float64), pairs=pairs, point_counts=(len(a), len(b)))


def init(a):
    global _A
    _A = a


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--graph', nargs='+', required=True, help='pose_graph_labels.py output(s), e.g. one per shard')
    p.add_argument('--pairs', required=True, help='training pair list (src/tgt filenames, see make_pair_list.py)')
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--max-drift-rot', type=float, default=2.)
    p.add_argument('--max-drift-trans', type=float, default=.05)
    p.add_argument('--min-fitness', type=float, default=.05)
    p.add_argument('--radius', type=float, default=.03)
    p.add_argument('--max-pairs', type=int, default=4096)
    p.add_argument('--min-pairs', type=int, default=64)
    p.add_argument('--workers', type=int, default=32)
    a = p.parse_args()
    names = pickle.load(open(a.pairs, 'rb'))
    labels = {}
    scenes = [s for path in a.graph for s in pickle.load(open(path, 'rb'))['scenes']]
    for s in scenes:
        for r in s['rows']:
            if (r['status'] == 'graph' and r['drift_rot'] < a.max_drift_rot and r['drift_trans'] < a.max_drift_trans
                    and r['icp_fitness'] >= a.min_fitness):
                labels[r['index']] = r
    jobs = []
    for i, (src, tgt) in enumerate(zip(names['src'], names['tgt'])):
        r = labels.get(i)
        if r is not None:
            assert (r['src'], r['tgt']) == (src, tgt), 'pair list and graph labels disagree'
            jobs.append((i, src, tgt, np.asarray(r['transform'])))
    rows = [None] * len(names['src'])
    with Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        for i, row in pool.imap_unordered(work, jobs, chunksize=16):
            rows[i] = row
    out = dict(kind='geometry_teacher_pairs', annotation_inputs=False,
               teacher='FPFH(camera-oriented)+SC2/RANSAC hypotheses, ICP, free-space/normal verification, '
                       'scene pose graph with cycle consistency; coordinates only',
               settings=vars(a), rows=rows)
    pickle.dump(out, open(a.output, 'wb'))
    lab = [r for r in rows if r is not None]
    print(f'labelled {len(lab)} / {len(rows)} pairs, median point pairs {int(np.median([len(r["pairs"]) for r in lab]))}')


if __name__ == '__main__':
    main()
