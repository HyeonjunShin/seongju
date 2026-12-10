"""Convert a static occupancy-map NPZ into a binary STL."""
import argparse
from pathlib import Path
import time
import numpy as np
from stl_export import export_stl


def convert(source, destination):
    with np.load(source, allow_pickle=False) as data:
        required = {'log_odds', 'origin_xyz_m', 'voxel_size_m', 'coordinate_frame', 'array_order', 'format_version'}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f'Missing NPZ fields: {", ".join(sorted(missing))}')
        if str(data['coordinate_frame'].item()) != 'robot_base' or str(data['array_order'].item()) != 'ZYX' or data['format_version'].item() != 1:
            raise ValueError('Expected format version 1, robot_base coordinates and ZYX array order')
        log_odds = data['log_odds']
        if log_odds.ndim != 3 or not np.isfinite(log_odds).all():
            raise ValueError('log_odds must be a finite 3D array')
        origin = data['origin_xyz_m']
        voxel_size = float(data['voxel_size_m'].item())
        return export_stl(destination, log_odds >= np.log(.7 / .3), origin, voxel_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='saved static-map NPZ file')
    args = parser.parse_args()
    output_dir = Path(__file__).resolve().parent / 'output'
    output_dir.mkdir(exist_ok=True)
    output = output_dir / f'{args.source.stem}_{time.time_ns()}.stl'
    try:
        count = convert(args.source, output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Conversion failed: {error}\n')
    print(f'STL saved: {output} ({count} triangles; robot_base coordinates in metres)')


if __name__ == '__main__':
    main()
