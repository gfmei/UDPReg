"""Compare dense and sparse GMM runtime/memory; neighborhood support changes the fit."""

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from lib.clulib import fogmm


def measure(args, count, clusters, backend):
    device = torch.device(args.device)
    torch.manual_seed(0)
    points = torch.rand(1, count, 3, device=device) * 5
    features = torch.randn(1, count, 32, device=device)
    prior = torch.ones(1, count, device=device) / count
    options = dict(knn_k=args.k, candidate_window=args.window, return_assignments=True) if backend == 'sparse' else {}
    times = []
    peak = None
    with torch.no_grad():
        fogmm(points, prior, [features], None, [1.], ['cos'], n_clus=clusters, iters=1,
              backend=backend, **options)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
        for _ in range(args.steps):
            tick = time.perf_counter()
            result = fogmm(points, prior, [features], None, [1.], ['cos'], n_clus=clusters,
                           iters=args.iterations, backend=backend, **options)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - tick)
        if device.type == 'cuda':
            peak = (torch.cuda.max_memory_allocated(device) - baseline) / 2 ** 20
    row = dict(backend=backend, points=count, clusters=clusters, iterations=args.iterations,
               median_ms=statistics.median(times) * 1000, dense_assignment_bytes=count * clusters * 4)
    if peak is not None:
        row['incremental_peak_mib'] = peak
    if backend == 'sparse':
        assignment = result[-1].coalesce()
        row.update(k=args.k, candidate_window=args.window, sparse_nnz=assignment._nnz(),
                   sparse_assignment_bytes=assignment.indices().numel() * assignment.indices().element_size()
                       + assignment.values().numel() * assignment.values().element_size())
    del result, points, features, prior
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--points', nargs='+', type=int, default=[4096, 16384])
    parser.add_argument('--clusters', nargs='+', type=int, default=[128, 512])
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--steps', type=int, default=3)
    parser.add_argument('--k', type=int, default=8)
    parser.add_argument('--window', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = []
    for count, clusters in zip(args.points, args.clusters):
        for backend in ('dense', 'sparse'):
            row = measure(args, count, clusters, backend)
            rows.append(row)
            print(json.dumps(row), flush=True)
    record = dict(device=args.device, torch_version=torch.__version__,
                  note='Sparse support/EM updates differ from the dense reference; this is a resource comparison.',
                  measurements=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
