"""Independent static mapping consumer with a local web viewer."""
import argparse
from pathlib import Path
import queue
import sys
import threading
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python/module_detection'))
from object_pose import RGB_K, RGB_DISTORTION, base_from_flange
from mapping import OccupancyMap

ORIGIN = (0., -1.5, -.6)
MAXIMUM = (1.5, 1.5, .4)
VOXEL = .01
T_FLANGE_CAMERA = np.array([
    [2.22044604925e-16, -0.939692620786, 0.342020143326, 0.07215],
    [1, 2.22044604925e-16, -8.32667268469e-17, -0.0379],
    [2.77555756156e-17, 0.342020143326, 0.939692620786, 0.04505],
    [0, 0, 0, 1],
], dtype=np.float64)

def run(shm, stop, snapshots, commands, args):
    camera, track, pose = shm.camera(), shm.track(), shm.pose()
    def new_grid():
        if args.backend == "cuda":
            from gpu_mapping import GPUOccupancyMap
            return GPUOccupancyMap(ORIGIN, MAXIMUM, VOXEL)
        return OccupancyMap(ORIGIN, MAXIMUM, VOXEL)
    grid = new_grid()
    last_seen = 0
    missing = processed = 0
    report = time.monotonic()
    while not stop.is_set():
        try:
            command = commands.get_nowait()
        except queue.Empty:
            command = None
        if command == 'reset':
            grid = new_grid()
        elif command == 'save':
            path = Path(__file__).parent / 'output'
            path.mkdir(exist_ok=True)
            filename = path / f'map_{time.time_ns()}.npz'
            arrays = grid.save_arrays() if args.backend == "cuda" else dict(
                log_odds=grid.log_odds, observation_count=grid.count, rgb=grid.rgb, color_weight=grid.weight)
            np.savez_compressed(filename, **arrays, origin_xyz_m=grid.origin,
                                roi_max=grid.maximum, voxel_size_m=grid.voxel, coordinate_frame='robot_base',
                                color_format='RGB', array_order='ZYX', format_version=1)
            print('saved', filename, flush=True)
        elif command == 'export-stl':
            from stl_export import export_stl
            path = Path(__file__).parent / 'output'
            path.mkdir(exist_ok=True)
            filename = path / f'map_{time.time_ns()}.stl'
            try:
                occupied = grid.log_odds >= np.log(.7 / .3)
                if args.backend == 'cuda':
                    occupied = occupied.cpu().numpy()
                triangles = export_stl(filename, occupied, grid.origin, grid.voxel)
                print(f'STL saved: {filename} ({triangles} triangles; coordinates in metres)', flush=True)
            except (OSError, ValueError) as error:
                print(f'STL export failed: {error}', file=sys.stderr, flush=True)
        seg = track.read_segmentation()
        seq = seg['sequence_id']
        if not seq or seq <= last_seen:
            stop.wait(.01)
            continue
        last_seen = seq
        frame = camera.read_sequence(seq)
        if frame is None or frame.timestamp_depth != seg['timestamp_image']:
            missing += 1
            continue
        robot = pose.read_at(frame.timestamp_depth)
        if robot is None:
            missing += 1
            continue
        masks = seg['masks']
        dynamic = np.any(masks != 0, axis=0) if len(masks) else np.zeros(frame.depth.shape, bool)
        transform = base_from_flange(robot.pose) @ T_FLANGE_CAMERA
        start = time.monotonic()
        grid.update(seq, frame.depth, frame.color, dynamic, transform, RGB_K, RGB_DISTORTION,
                    min_depth=.4, max_depth=args.max_depth)
        processed += 1
        points, colors = grid.occupied()
        while not snapshots.empty():
            try: snapshots.get_nowait()
            except queue.Empty: break
        snapshots.put((points, colors, transform, seq))
        if time.monotonic() - report >= 1:
            print(f'seq={seq} mapped={processed} sync_failed={missing} occupied={len(points)} '
                  f'mapping_s={time.monotonic()-start:.3f}', flush=True)
            report = time.monotonic()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shm-name', default='system_shm')
    parser.add_argument('--binding-dir', type=Path, help='directory containing the rebuilt system_shm_py extension')
    parser.add_argument('--max-depth', type=float, default=.8, help='maximum depth in metres')
    parser.add_argument('--port', type=int, default=8765, help='local web server port')
    parser.add_argument('--backend', choices=('cuda', 'cpu'), default='cuda', help='mapping device')
    args = parser.parse_args()
    if args.binding_dir:
        sys.path.insert(0, str(args.binding_dir.resolve()))
    try:
        import system_shm_py
    except ImportError as e:
        parser.exit(1, f'Missing dependency: {e}. See README.md.\n')
    if args.backend == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                parser.exit(1, "CUDA is unavailable; use --backend cpu.\n")
        except ImportError:
            parser.exit(1, "CUDA backend needs PyTorch; use --backend cpu or see README.md.\n")
    shm = system_shm_py.SystemShm(args.shm_name, False, 'StaticMapping', 5000)
    if not hasattr(shm.camera(), 'read_sequence'):
        parser.exit(1, 'Binding lacks read_sequence; rebuild it and pass --binding-dir.\n')
    from web_viewer import MapServer
    stop, snapshots = threading.Event(), queue.Queue(maxsize=1)
    server = MapServer(('127.0.0.1', args.port))
    server.timeout = .2
    def worker():
        try: run(shm, stop, snapshots, server.commands, args)
        except Exception as e:
            print(f'Mapping worker failed: {e}', file=sys.stderr, flush=True)
            stop.set()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    print(f'Web viewer: http://127.0.0.1:{server.server_port}', flush=True)
    try:
        while not stop.is_set():
            server.handle_request()
            try:
                points, colors, transform, seq = snapshots.get_nowait()
                server.set_snapshot(points, colors)
                server.set_pose(transform, seq)
            except queue.Empty:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join()
        server.server_close()

if __name__ == '__main__': main()
