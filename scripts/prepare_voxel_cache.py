"""Cache full raw 3DMatch fragments as voxel representatives or barycenters, without a point cap."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
from pathlib import Path
import pickle
import sys
import time
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.pointcloud import voxel_downsample

_archive = None
_destination = None
_voxel_size = None
_voxel_method = None


def read_vertices(payload):
    """Read binary/ASCII PLY vertex properties, ignoring later camera/face elements."""
    handle = io.BytesIO(payload)
    if handle.readline().strip() != b'ply':
        raise ValueError('expected a PLY fragment')
    format_name = handle.readline().split()[1].decode()
    endian = '<' if format_name == 'binary_little_endian' else '>'
    types = {'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
             'uchar': 'u1', 'uint8': 'u1', 'char': 'i1', 'int8': 'i1',
             'short': 'i2', 'ushort': 'u2', 'int': 'i4', 'uint': 'u4'}
    vertex = False
    count, properties = None, []
    while True:
        line = handle.readline().strip()
        if not line:
            raise ValueError('incomplete PLY header')
        fields = line.split()
        if fields[0] == b'end_header':
            break
        if fields[0] == b'element':
            vertex = fields[1] == b'vertex'
            if vertex:
                count = int(fields[2])
        elif fields[0] == b'property' and vertex:
            properties.append((fields[2].decode(), endian + types[fields[1].decode()]))
    if count is None:
        raise ValueError('PLY contains no vertices')
    if format_name == 'ascii':
        names = [item[0] for item in properties]
        result = np.loadtxt(io.BytesIO(payload[handle.tell():]), max_rows=count,
                            usecols=[names.index(axis) for axis in 'xyz'], ndmin=2)
        return result.astype(np.float32)
    if format_name not in ('binary_little_endian', 'binary_big_endian'):
        raise ValueError(f'unsupported PLY format: {format_name}')
    vertices = np.frombuffer(payload, dtype=np.dtype(properties), count=count, offset=handle.tell())
    return np.column_stack([vertices[axis] for axis in 'xyz']).astype(np.float32)


def initialize(archive, destination, voxel_size, voxel_method):
    global _archive, _destination, _voxel_size, _voxel_method
    _archive, _destination, _voxel_size = ZipFile(archive), Path(destination), voxel_size
    _voxel_method = voxel_method


def convert(task):
    relative, member = task
    target = (_destination / relative).with_suffix('.npy')
    points = read_vertices(_archive.read(member))
    reduced = voxel_downsample(points, _voxel_size, method=_voxel_method)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.npy.partial')
    with temporary.open('wb') as handle:
        np.save(handle, reduced)
    temporary.replace(target)
    return dict(path=relative, raw_points=len(points), voxel_points=len(reduced))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--voxel-size', type=float, default=0.02)
    parser.add_argument('--voxel-method', choices=('barycenter', 'representative'), default='representative')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('use a new output directory to preserve existing caches')
    required = set()
    for split in ('train_info', 'val_info', '3DMatch', '3DLoMatch'):
        with open(f'configs/indoor/{split}.pkl', 'rb') as handle:
            info = pickle.load(handle)
        required.update(info['src'])
        required.update(info['tgt'])
    with ZipFile(args.archive) as archive:
        members = {entry.filename: entry for entry in archive.infolist()}
        tasks = []
        for relative in sorted(required):
            path = Path(relative)
            member = str(Path('3dmatch') / path.parent / 'fragments' / path.with_suffix('.ply').name)
            if member not in members:
                raise FileNotFoundError(member)
            tasks.append((relative, member))
        tasks.sort(key=lambda task: members[task[1]].header_offset)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(args.archive), str(args.output), args.voxel_size, args.voxel_method)) as executor:
        for row in executor.map(convert, tasks, chunksize=4):
            rows.append(row)
            if len(rows) % 128 == 0:
                print(f'Cached {len(rows)}/{len(tasks)} clouds in {time.perf_counter() - started:.1f}s', flush=True)
    manifest = dict(source_archive=str(args.archive.resolve()), voxel_size=args.voxel_size, voxel_method=args.voxel_method,
                    point_count_cap=None, cloud_count=len(rows), duration_seconds=time.perf_counter() - started,
                    raw_points=sum(row['raw_points'] for row in rows),
                    voxel_points=sum(row['voxel_points'] for row in rows))
    (args.output / 'cloud_counts.json').write_text(json.dumps(rows, indent=2) + '\n')
    (args.output / 'preprocessing.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()
