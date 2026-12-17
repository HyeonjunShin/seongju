"""Mapping viewer operations backed exclusively by shared memory."""
import json
import os
import struct
import tempfile
import threading
import time
from pathlib import Path


class MappingViewerBackend:
    def __init__(self, shm, cells_path=None):
        self.shm = shm
        self.cells_path = cells_path or Path(__file__).resolve().parents[1] / 'resources' / 'picking_cell_regions.json'
        self.cells_lock = threading.Lock()

    def handle(self, method, path, body=b''):
        kind = 'application/json'
        if method == 'GET':
            if path == '/frame':
                view = self.shm.map_view()
                for _ in range(3):
                    before = view.read_pose()
                    points = view.read_points()
                    summary = view.read_summary() or b'[]'
                    after = view.read_pose()
                    before_key = None if before is None else (before['sequence_id'], before['timestamp_us'])
                    after_key = None if after is None else (after['sequence_id'], after['timestamp_us'])
                    if before_key == after_key:
                        return 200, 'application/octet-stream', struct.pack('<I', len(summary)) + summary + points
                return 503, 'text/plain', b'Mapping frame is updating'
            if path == '/points':
                return 200, 'application/octet-stream', self.shm.map_view().read_points()
            if path in ('/picking-cells', '/cells'):
                return 200, kind, json.dumps(self.shm.picking_cells().read()).encode()
            if path == '/mapping-mode':
                return 200, kind, json.dumps({'mode': self.shm.mapping_control().read()}).encode()
            if path == '/objects/summary':
                return 200, kind, self.shm.map_view().read_summary() or b'[]'
            if path == '/objects':
                objects = []
                for item in self.shm.objects().read()['objects']:
                    pose = item['pose']
                    objects.append({'object_id': item['object_id'], 'picking_cell_id': item['picking_cell_id'],
                                    'center_m': pose[:3, 3].tolist(),
                                    'rotation': pose[:3, :3].tolist() if item['rotation_valid'] else None,
                                    'voxel_coordinates': item['voxel_coordinates'],
                                    'voxel_colors_rgb': item['voxel_colors_rgb'], 'observed': item['observed'],
                                    'in_view': item['in_view'], 'pose_updated': item['pose_updated'],
                                    'last_seen_timestamp_image': item['last_seen_timestamp_image'],
                                    'confidence': item['confidence']})
                return 200, kind, json.dumps(objects, allow_nan=False).encode()
            if path == '/pose':
                pose = self.shm.map_view().read_pose()
                if pose is not None:
                    if time.time_ns() // 1000 - pose['timestamp_us'] >= 2_000_000:
                        pose = None
                    else:
                        pose['transform'] = pose['transform'].tolist()
                return 200, kind, json.dumps(pose).encode()
        if method == 'POST':
            try:
                if path == '/mapping-mode':
                    mode = json.loads(body)['mode']
                    if type(mode) is not int or mode not in (0, 1, 2): raise ValueError('Invalid mode')
                    self.shm.mapping_control().write(mode)
                    return 200, kind, json.dumps({'mode': mode}).encode()
                if path in ('/picking-cells', '/cells'):
                    regions = json.loads(body)['regions']
                    with self.cells_lock:
                        self.shm.picking_cells().write(regions)
                        saved = self.shm.picking_cells().read()
                        self.cells_path.parent.mkdir(parents=True, exist_ok=True)
                        temporary = None
                        try:
                            with tempfile.NamedTemporaryFile('w', dir=self.cells_path.parent, encoding='utf-8', delete=False) as f:
                                temporary = f.name
                                json.dump({'format_version': 3, 'coordinate_frame': 'robot_base', 'units': 'm', 'regions': saved['regions']}, f, ensure_ascii=False, indent=2, allow_nan=False)
                                f.write('\n')
                            os.replace(temporary, self.cells_path)
                        finally:
                            if temporary and os.path.exists(temporary): os.unlink(temporary)
                    return 200, kind, json.dumps(saved).encode()
                if path in ('/command/reset', '/command/save', '/command/export-stl'):
                    if self.shm.mapping_control().read() == 2:
                        return 409, 'text/plain', b'Mapping is idle'
                    self.shm.mapping_control().push_command({'/command/reset': 1, '/command/save': 2, '/command/export-stl': 3}[path])
                    return 204, 'text/plain', b''
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                return 400, 'text/plain; charset=utf-8', str(error).encode()
            except (OSError, RuntimeError) as error:
                return 503, 'text/plain; charset=utf-8', str(error).encode()
        return 404, 'text/plain', b'Not found'
