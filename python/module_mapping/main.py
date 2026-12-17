"""Static and dynamic mapping consumer."""
import argparse
from collections import OrderedDict
import json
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
    [0, -0.939692620786, 0.342020143326, 0.08018],
    [1, 0, 0, -0.0449],
    [0, 0.342020143326, 0.939692620786, 0.06722],
    [0, 0, 0, 1],
], dtype=np.float64)

def publish_static_map(buffer, log_odds, sequence, timestamp):
    import system_shm_py
    log_odds = log_odds.cpu().numpy() if hasattr(log_odds, 'cpu') else log_odds
    voxels = np.zeros(log_odds.shape, dtype=np.uint8)
    voxels[log_odds <= np.log(.3 / .7)] = 1
    voxels[log_odds >= np.log(.7 / .3)] = 2
    data = system_shm_py.MapData()
    data.sequence_id, data.timestamp_image, data.voxels = sequence, timestamp, voxels
    buffer.write(data)


def publish_objects(buffer, sequence, timestamp, objects):
    values = []
    for obj in objects:
        pose = np.eye(4)
        pose[:3, 3] = obj['center']
        if obj['rotation'] is not None:
            pose[:3, :3] = obj['rotation']
        values.append({'object_id': obj['id'], 'picking_cell_id': obj['picking_cell_id'], 'pose': pose,
                       'rotation_valid': obj['rotation'] is not None,
                       'confidence': obj['confidence'], 'observed': obj['observed'],
                       'in_view': obj.get('in_view', False), 'pose_updated': obj.get('pose_updated', False),
                       'last_seen_timestamp_image': obj['last_seen_image'],
                       'voxel_coordinates': obj['voxels'].tolist(),
                       'voxel_colors_rgb': np.rint(obj.get('colors', np.zeros_like(obj['voxels'])) * 255).astype(np.uint8).tolist()})
    buffer.write(sequence, timestamp, values)


def run(shm, stop, snapshots, commands, args, state=None):
    state = {} if state is None else state
    camera, pose, map_buffer = shm.camera(), shm.pose(), shm.map()
    def new_grid():
        if args.backend == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; use --backend cpu")
            from gpu_mapping import GPUOccupancyMap
            return GPUOccupancyMap(ORIGIN, MAXIMUM, VOXEL)
        return OccupancyMap(ORIGIN, MAXIMUM, VOXEL)
    grid = state.get('grid')
    if grid is None:
        grid = new_grid()
        if 'loaded_grid' in state:
            arrays = state['loaded_grid']
            for name, key in [('log_odds', 'log_odds'), ('count', 'observation_count'), ('rgb', 'rgb'), ('weight', 'color_weight')]:
                target = getattr(grid, name)
                if hasattr(target, 'copy_'):
                    import torch
                    target.copy_(torch.as_tensor(arrays[key], device=target.device, dtype=target.dtype))
                else:
                    target[...] = arrays[key]
        elif 'shared_voxels' in state:
            voxels = state['shared_voxels']
            values = np.where(voxels == 2, 4., np.where(voxels == 1, -4., 0.))
            if hasattr(grid.log_odds, 'copy_'):
                import torch
                grid.log_odds.copy_(torch.as_tensor(values, device=grid.log_odds.device, dtype=grid.log_odds.dtype))
                grid.rgb.copy_(torch.as_tensor((voxels == 2)[..., None] * np.full(3, 153), device=grid.rgb.device, dtype=grid.rgb.dtype))
            else:
                grid.log_odds[...] = values
                grid.rgb[...] = (voxels == 2)[..., None] * 153
        state['grid'] = grid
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
            state['grid'] = grid
            publish_static_map(map_buffer, grid.log_odds, 0, 0)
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
        frame = camera.wait_next(last_seen, timeout_ms=30)
        if frame is None:
            continue
        seq = frame.sequence_id
        last_seen = seq
        robot = pose.read_at(frame.timestamp_depth)
        if robot is None:
            missing += 1
            continue
        transform = base_from_flange(robot.pose) @ T_FLANGE_CAMERA
        start = time.monotonic()
        grid.update(seq, frame.depth, frame.color, transform, RGB_K, RGB_DISTORTION,
                    max_depth=args.max_depth, decay=args.decay)
        publish_static_map(map_buffer, grid.log_odds, seq, frame.timestamp_depth)
        processed += 1
        points, colors = grid.occupied()
        while not snapshots.empty():
            try: snapshots.get_nowait()
            except queue.Empty: break
        snapshots.put((points, colors, transform, seq, []))
        if time.monotonic() - report >= 1:
            print(f'seq={seq} mapped={processed} sync_failed={missing} occupied={len(points)} '
                  f'mapping_s={time.monotonic()-start:.3f}', flush=True)
            report = time.monotonic()

class FrameCache:
    """Keep a short camera history while the detector processes older frames."""
    def __init__(self, camera, stop, capacity=120):
        self.camera, self.stop, self.capacity = camera, stop, capacity
        self.frames = OrderedDict()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        sequence = 0
        while not self.stop.is_set():
            frame = self.camera.wait_next(sequence, timeout_ms=100)
            if frame is None:
                continue
            sequence = frame.sequence_id
            with self.lock:
                self.frames[sequence] = frame
                while len(self.frames) > self.capacity:
                    self.frames.popitem(last=False)

    def get(self, sequence):
        with self.lock:
            return self.frames.get(sequence)


def run_dynamic(shm, stop, snapshots, commands, args, state=None):
    state = {} if state is None else state
    from dynamic_mapping import DynamicObjects, observations_from_frame, clear_voxels, assign_cell, publishable_objects
    from object_pose import camera_rays
    from mapping_motion import CameraMotion

    cells = []
    origin, maximum = np.asarray(ORIGIN), np.asarray(MAXIMUM)
    static_points = np.empty((0, 3), np.float32)
    static_colors = np.empty((0, 3), np.float32)
    if args.static_map and not state.get('static_map_loaded') and state.get('grid') is None:
        with np.load(args.static_map, allow_pickle=False) as data:
            if (str(data['coordinate_frame'].item()) != 'robot_base'
                or str(data['array_order'].item()) != 'ZYX'
                or not np.allclose(data['origin_xyz_m'], origin)
                or not np.allclose(data['roi_max'], maximum)
                or not np.isclose(float(data['voxel_size_m']), VOXEL)):
                raise ValueError('Static map coordinate system or grid does not match')
            state['loaded_grid'] = {key: data[key].copy() for key in ('log_odds', 'observation_count', 'rgb', 'color_weight')}
            state['static_map_loaded'] = True
            occupied = data['log_odds'] >= np.log(.7 / .3)
            indices = np.argwhere(occupied)[:, ::-1]
            static_points = (indices + .5) * VOXEL + origin
            static_colors = data['rgb'][occupied] / 255.
            publish_static_map(shm.map(), data['log_odds'], 0, 0)
    if state.get('grid') is not None:
        static_points, static_colors = state['grid'].occupied()
    elif 'loaded_grid' in state and not len(static_points):
        arrays = state['loaded_grid']
        occupied = arrays['log_odds'] >= np.log(.7 / .3)
        static_points = (np.argwhere(occupied)[:, ::-1] + .5) * VOXEL + origin
        static_colors = arrays['rgb'][occupied] / 255.
    elif not len(static_points):
        state['shared_voxels'] = shm.map().read().voxels
        occupied = state['shared_voxels'] == 2
        static_points = (np.argwhere(occupied)[:, ::-1] + .5) * VOXEL + origin
        static_colors = np.full((len(static_points), 3), .6, np.float32)
    tracker = DynamicObjects(args.match_distance, origin, VOXEL,
                             getattr(args, 'min_object_voxels', 100), getattr(args, 'small_object_frames', 10))
    camera, track, pose = shm.camera(), shm.track(), shm.pose()
    picking_cell_buffer, object_buffer = shm.picking_cells(), shm.objects()
    publish_objects(object_buffer, 0, 0, [])
    cache = FrameCache(camera, stop)
    last_seen = 0
    objects = []
    tracked = []
    last_transform = None
    last_timestamp = 0
    last_published_seq = 0
    control = shm.mapping_control()
    motion = CameraMotion(getattr(args, 'max_camera_linear_speed', .01),
                          getattr(args, 'max_camera_angular_speed', .08))
    def publish(tracked, transform, sequence, timestamp):
        nonlocal objects
        publish_objects(object_buffer, sequence, timestamp, tracked)
        objects = [{'object_id': obj['id'], 'picking_cell_id': obj['picking_cell_id'],
                    'center_m': obj['center'].tolist(),
                    'rotation': obj['rotation'].tolist() if obj['rotation'] is not None else None,
                    'voxel_coordinates': obj['voxels'].tolist(),
                    'voxel_colors_rgb': np.rint(obj['colors'] * 255).astype(np.uint8).tolist(),
                    'last_seen_monotonic_s': obj['last_seen'], 'last_seen_timestamp_image': obj['last_seen_image'],
                    'observed': obj['observed'], 'in_view': obj['in_view'], 'in_camera_view': obj['in_camera_view'],
                    'pose_updated': obj['pose_updated'], 'confidence': obj['confidence']}
                   for obj in tracked]
        offset = len(static_points)
        for display, obj in zip(objects, tracked):
            display['point_start'] = offset
            display['point_count'] = len(obj['voxels'])
            offset += len(obj['voxels'])
        xyz = [static_points] + [(obj['voxels'] + .5) * VOXEL + origin for obj in tracked]
        rgb = [static_colors] + [obj['colors'] for obj in tracked]
        points, colors = np.concatenate(xyz), np.concatenate(rgb)
        while not snapshots.empty():
            try: snapshots.get_nowait()
            except queue.Empty: break
        snapshots.put((points, colors, transform, sequence, objects))
    try:
        while not stop.is_set():
            try:
                command = commands.get_nowait()
            except queue.Empty:
                command = None
            if command == 'reset':
                tracker = DynamicObjects(args.match_distance, origin, VOXEL,
                             getattr(args, 'min_object_voxels', 100), getattr(args, 'small_object_frames', 10))
                objects = []
                tracked = []
                while control.pop_picked_object():
                    pass
                publish(tracked, last_transform, 0, 0)
            elif command == 'save':
                path = Path(__file__).parent / 'output'
                path.mkdir(exist_ok=True)
                filename = path / f'objects_{time.time_ns()}.json'
                filename.write_text(json.dumps({'coordinate_frame': 'robot_base', 'voxel_origin_m': list(ORIGIN),
                                                'voxel_size_m': VOXEL, 'objects': objects}, indent=2))
                print('saved', filename, flush=True)
            elif command == 'export-stl':
                print('STL export is only available in static mode', flush=True)
            picked = control.pop_picked_object()
            while picked:
                tracker.objects.pop(picked, None)
                tracked = [obj for obj in tracked if obj['id'] != picked]
                publish(tracked, last_transform, last_published_seq, last_timestamp)
                picked = control.pop_picked_object()
            seg = track.read_segmentation()
            seq = seg['sequence_id']
            if not seq or seq <= last_seen:
                stop.wait(.01)
                continue
            last_seen = seq
            frame = cache.get(seq)
            if frame is None or frame.timestamp_depth != seg['timestamp_image']:
                continue
            robot = pose.read_at(frame.timestamp_depth)
            if robot is None:
                continue
            transform = base_from_flange(robot.pose) @ T_FLANGE_CAMERA
            allow_motion_updates = motion.update(frame.timestamp_depth, transform)
            cells = picking_cell_buffer.read()['regions']
            depth = frame.depth
            if allow_motion_updates:
                observations = observations_from_frame(frame, seg['masks'], transform, camera_rays(), cells,
                                                       origin, maximum, VOXEL, args.max_depth,
                                                       seg['occluded'], seg['tracker_ids'], depth=depth)
                mask_union = np.any(seg['masks'] != 0, axis=0)
                if not len(seg['masks']):
                    mask_union = np.zeros(depth.shape, dtype=bool)
                def clear_for_voxels(coords):
                    return clear_voxels(coords, depth, transform, RGB_K, RGB_DISTORTION,
                                        origin, VOXEL, args.max_depth, mask_union, include_visibility=True, include_camera_view=True, include_valid_depth=True)
                tracked = tracker.update(observations, time.monotonic(), clear_for_voxels=clear_for_voxels,
                                         timestamp_image=frame.timestamp_depth, immediate=True)
                tracked = publishable_objects(tracked, tracker.min_voxels)
            else:
                tracked = [dict(obj, observed=False, in_view=False, in_camera_view=False, pose_updated=False)
                           for obj in tracked]
                for obj in tracker.objects.values():
                    obj['candidate'] = None
                    obj['candidate_count'] = 0
                    obj['small_count'] = 0
                    obj['duplicate_frames'] = 0
                    obj['evidence'].unmasked_counts.clear()
            for obj in tracked:
                obj['picking_cell_id'] = assign_cell(obj['center'], cells)
            last_transform, last_timestamp, last_published_seq = transform, frame.timestamp_depth, seq
            publish(tracked, transform, seq, frame.timestamp_depth)
    finally:
        stop.set()
        cache.thread.join()
        publish_objects(object_buffer, 0, 0, [])


class ModeStop:
    def __init__(self, process_stop, control, mode):
        self.process_stop, self.control, self.mode = process_stop, control, mode
        self.local_stop = threading.Event()

    def is_set(self):
        return self.process_stop.is_set() or self.local_stop.is_set() or self.control.read() != self.mode

    def set(self):
        self.local_stop.set()

    def wait(self, timeout):
        return self.process_stop.wait(timeout) or self.is_set()


def run_modes(shm, stop, snapshots, commands, args):
    control = shm.mapping_control()
    state = {}
    while not stop.is_set():
        mode = control.read()
        if mode not in (0, 1, 2):
            raise ValueError(f'Invalid mapping mode: {mode}')
        if mode == 2:
            print('Mapping mode: idle', flush=True)
            publish_objects(shm.objects(), 0, 0, [])
            if state.get('grid') is not None:
                points, colors = state['grid'].occupied()
            else:
                occupied = shm.map().read().voxels == 2
                points = (np.argwhere(occupied)[:, ::-1] + .5) * VOXEL + np.asarray(ORIGIN)
                colors = np.full((len(points), 3), .6, np.float32)
            while not snapshots.empty():
                try: snapshots.get_nowait()
                except queue.Empty: break
            snapshots.put((points, colors, None, 0, []))
            while not stop.is_set() and control.read() == 2:
                try: commands.get_nowait()
                except queue.Empty: pass
                stop.wait(.1)
            continue
        print(f"Mapping mode: {'static' if mode == 0 else 'dynamic'}", flush=True)
        mode_stop = ModeStop(stop, control, mode)
        (run if mode == 0 else run_dynamic)(shm, mode_stop, snapshots, commands, args, state)


def load_picking_cells(buffer, explicit_path, default_path):
    path = explicit_path if explicit_path is not None else default_path
    if explicit_path is None and (buffer.read()['revision'] > 0 or not path.exists()):
        return
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('coordinate_frame') != 'robot_base' or data.get('units') != 'm':
        raise ValueError('Cell file must use robot_base coordinates in metres')
    buffer.write(data['regions'])
    print(f'Loaded picking cells: {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('static', 'dynamic', 'idle'), default=None, help='set initial shared mode; omit to keep the existing flag')
    parser.add_argument('--picking-cells', '--cells', dest='picking_cells', type=Path, help='cell_regions.json exported by the viewer')
    parser.add_argument('--static-map', type=Path, help='saved static-map NPZ displayed with dynamic objects')
    parser.add_argument('--match-distance', type=float, default=.15, help='maximum object center movement in metres')
    parser.add_argument('--min-object-voxels', type=int, default=100, help='minimum confirmed voxels for a visible object')
    parser.add_argument('--max-camera-linear-speed', type=float, default=.01, help='maximum camera linear speed for decay and TF updates (m/s)')
    parser.add_argument('--max-camera-angular-speed', type=float, default=.08, help='maximum camera angular speed for decay and TF updates (rad/s)')
    parser.add_argument('--small-object-frames', type=int, default=10, help='consecutive visible frames below the minimum before removal')
    parser.add_argument('--shm-name', default='system_shm')
    parser.add_argument('--binding-dir', type=Path, help='directory containing the rebuilt system_shm_py extension')
    parser.add_argument('--max-depth', type=float, default=1.0, help='maximum depth in metres')
    parser.add_argument('--decay', type=float, default=0.0, help='unobserved confidence decay per processed frame (0 to 1)')
    parser.add_argument('--backend', choices=('cuda', 'cpu'), default='cuda', help='mapping device')
    args = parser.parse_args()
    if not 0 <= args.decay <= 1:
        parser.error('--decay must be between 0 and 1')
    if args.match_distance <= 0 or args.min_object_voxels < 1 or args.small_object_frames < 1:
        parser.error('tracking distance, minimum voxels and frame count must be positive')
    if not np.isfinite(args.max_camera_linear_speed) or not np.isfinite(args.max_camera_angular_speed) or args.max_camera_linear_speed <= 0 or args.max_camera_angular_speed <= 0:
        parser.error('camera speed limits must be finite and positive')
    if args.binding_dir:
        sys.path.insert(0, str(args.binding_dir.resolve()))
    try:
        import system_shm_py
    except ImportError as e:
        parser.exit(1, f'Missing dependency: {e}. See README.md.\n')
    shm = system_shm_py.SystemShm(args.shm_name, False, 'Mapping', 5000)
    cells_path = Path(__file__).resolve().parents[2] / 'resources' / 'picking_cell_regions.json'
    load_picking_cells(shm.picking_cells(), args.picking_cells, cells_path)
    if args.mode is not None:
        shm.mapping_control().write({'static': 0, 'dynamic': 1, 'idle': 2}[args.mode])
    stop, snapshots = threading.Event(), queue.Queue(maxsize=1)
    class SharedCommands:
        def get_nowait(self):
            value = shm.mapping_control().pop_command()
            if not value:
                raise queue.Empty
            return {1: 'reset', 2: 'save', 3: 'export-stl'}[value]
    commands = SharedCommands()
    view_buffer = shm.map_view()
    view_buffer.write(0, 0, None, b'', b'[]')
    def worker():
        try: run_modes(shm, stop, snapshots, commands, args)
        except Exception as e:
            print(f'Mapping worker failed: {e}', file=sys.stderr, flush=True)
            stop.set()
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        while not stop.is_set():
            try:
                points, colors, transform, seq, objects = snapshots.get(timeout=.1)
                data = np.empty(len(points), dtype=[('xyz', '<f4', 3), ('rgb', 'u1', 3)])
                data['xyz'] = points
                data['rgb'] = np.clip(colors * 255, 0, 255).astype(np.uint8)
                summary = [{k: v for k, v in obj.items() if k not in ('voxel_coordinates', 'voxel_colors_rgb')} for obj in objects]
                view_buffer.write(seq, time.time_ns() // 1000, transform, data.tobytes(),
                                  json.dumps(summary, allow_nan=False).encode())
            except queue.Empty:
                pass
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        thread.join()
        view_buffer.write(0, 0, None, b'', b'[]')

if __name__ == '__main__': main()
