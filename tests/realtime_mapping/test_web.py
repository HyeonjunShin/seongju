import json
import sys
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test'))
from mapping_viewer_backend import MappingViewerBackend


class WebTest(unittest.TestCase):
    def test_cell_save_writes_resource_file(self):
        class Cells:
            def __init__(self): self.data = {'revision': 0, 'regions': []}
            def write(self, regions): self.data = {'revision': self.data['revision'] + 1, 'regions': regions}
            def read(self): return self.data
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'cells.json'
            cells = Cells()
            backend = MappingViewerBackend(SimpleNamespace(picking_cells=lambda: cells), path)
            regions = [{'id': 1, 'polygon_xyz_m': [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}]
            status, _, body = backend.handle('POST', '/picking-cells', json.dumps({'regions': regions}).encode())
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body)['regions'], regions)
            data = json.loads(path.read_text())
            self.assertEqual((data['coordinate_frame'], data['units'], data['regions']), ('robot_base', 'm', regions))

    def test_frame_contains_matching_summary_and_packed_points(self):
        class View:
            def read_pose(self): return {'sequence_id': 5, 'timestamp_us': 10}
            def read_points(self): return bytes(30)
            def read_summary(self): return b'[{"object_id": 3, "point_start": 1, "point_count": 1}]'
        backend = MappingViewerBackend(SimpleNamespace(map_view=lambda: View()))
        status, _, frame = backend.handle('GET', '/frame')
        length = struct.unpack('<I', frame[:4])[0]
        summary = json.loads(frame[4:4 + length])
        self.assertEqual(status, 200)
        self.assertEqual(summary[0]['point_start'], 1)
        self.assertEqual(len(frame[4 + length:]), 30)

    def test_frame_does_not_mix_different_snapshots(self):
        class View:
            def __init__(self): self.count = 0
            def read_pose(self):
                self.count += 1
                return {'sequence_id': self.count, 'timestamp_us': self.count}
            def read_points(self): return bytes(15)
            def read_summary(self): return b'[]'
        view = View()
        backend = MappingViewerBackend(SimpleNamespace(map_view=lambda: view))
        self.assertEqual(backend.handle('GET', '/frame')[0], 503)

    def test_snapshot_and_commands(self):
        class View:
            def read_points(self): return bytes(15)
            def read_summary(self): return b'[{"object_id": 3}]'
            def read_pose(self): return None
        class Control:
            def __init__(self): self.commands = []
            def read(self): return 0
            def push_command(self, value): self.commands.append(value)
        control = Control()
        backend = MappingViewerBackend(SimpleNamespace(map_view=lambda: View(), mapping_control=lambda: control))
        self.assertEqual(len(backend.handle('GET', '/points')[2]), 15)
        self.assertEqual(json.loads(backend.handle('GET', '/objects/summary')[2])[0]['object_id'], 3)
        self.assertEqual(backend.handle('POST', '/command/reset')[0], 204)
        self.assertEqual(control.commands, [1])
        self.assertEqual(backend.handle('GET', '/unknown')[0], 404)


if __name__ == '__main__': unittest.main()
