"""Measure attention training latency and peak allocation on the selected device."""

import argparse
import gc
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from models.gcn import GCN
from models.serialization import serialize_points
from models.serialized_attention import SerializedGCN


def measure(kind, count, args):
    device = torch.device(args.device)
    names = ['self', 'cross', 'self']
    model = (GCN(args.heads, args.channels, 10, names) if kind == 'legacy' else
             SerializedGCN(args.heads, args.channels, names, patch_size=args.patch_size,
                           cross_tokens=args.cross_tokens, checkpoint_attention=True)).to(device).train()
    generator = torch.Generator().manual_seed(0)
    cpu_coords = [torch.rand(1, count, 3, generator=generator) * 20 for _ in range(2)]
    start = time.perf_counter()
    orders = [serialize_points(coord)[0][0] for coord in cpu_coords] if kind == 'serialized' else None
    preprocessing_ms = (time.perf_counter() - start) * 1000
    coords = [coord.transpose(1, 2).to(device) for coord in cpu_coords]
    features = [torch.randn(1, args.channels, count, device=device, requires_grad=True) for _ in range(2)]
    kwargs = {'serialized_orders': [order.to(device) for order in orders]} if orders is not None else {}
    use_cuda = device.type == 'cuda'

    def step():
        model.zero_grad(set_to_none=True)
        for value in features:
            value.grad = None
        with torch.cuda.amp.autocast(enabled=use_cuda and not args.no_amp):
            output = model(*coords, *features, **kwargs)
            loss = sum(value.float().square().mean() for value in output)
        loss.backward()

    for _ in range(2):
        step()
    model.zero_grad(set_to_none=True)
    for value in features:
        value.grad = None
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    times = []
    for _ in range(args.steps):
        start = time.perf_counter()
        step()
        if use_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    result = dict(backend=kind, points_per_cloud=count, median_step_ms=statistics.median(times),
                  cpu_serialization_ms=preprocessing_ms, parameters=sum(p.numel() for p in model.parameters()))
    if use_cuda:
        peak = torch.cuda.max_memory_allocated(device)
        result.update(peak_allocated_mib=peak / 2 ** 20, incremental_peak_mib=(peak - baseline) / 2 ** 20)
    del model, features, coords, kwargs
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--points', nargs='+', type=int, default=[512, 2048])
    parser.add_argument('--channels', type=int, default=256)
    parser.add_argument('--heads', type=int, default=4)
    parser.add_argument('--patch-size', type=int, default=128)
    parser.add_argument('--cross-tokens', type=int, default=256)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--no-amp', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.steps < 1 or min(args.points) < 2:
        parser.error('steps must be positive and clouds need at least two points')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    result = dict(torch_version=torch.__version__, device=args.device,
                  device_name=torch.cuda.get_device_name() if args.device.startswith('cuda') else 'CPU',
                  amp=not args.no_amp and args.device.startswith('cuda'), patch_size=args.patch_size,
                  cross_tokens=args.cross_tokens, steps=args.steps, measurements=[])
    for count in args.points:
        for kind in ('legacy', 'serialized'):
            measurement = measure(kind, count, args)
            result['measurements'].append(measurement)
            print(json.dumps(measurement), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
