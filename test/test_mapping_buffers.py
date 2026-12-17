import ctypes
import uuid
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import json
import threading
import subprocess
import unittest
import numpy as np
import system_shm_py


class MappingBuffersTest(unittest.TestCase):
    def setUp(self):
        self.name = 'mapping_test_' + uuid.uuid4().hex
        self.shm = system_shm_py.SystemShm(self.name, True, 'test')

    def tearDown(self):
        self.shm = None
        ctypes.CDLL(None).shm_unlink(('/' + self.name).encode())

    def test_cells_and_objects_round_trip_and_validation(self):
        cells = self.shm.picking_cells()
        cells.write([{'id': 7, 'polygon_xyz_m': [[0., 0., .2], [1., 0., .2], [0., 1., .2]]}])
        self.assertEqual(cells.read()['revision'], 1)
        self.assertEqual(cells.read()['regions'][0]['id'], 7)
        objects = self.shm.objects()
        pose = np.eye(4); pose[:3, 3] = [.1, -.2, .3]
        objects.write(42, 123, [{'object_id': 10, 'picking_cell_id': 7, 'pose': pose,
                                 'rotation_valid': True, 'confidence': .5, 'observed': False, 'last_seen_timestamp_image': 100,
                                 'voxel_coordinates': [[1, 2, 3], [3, 4, 5]]}])
        result = objects.read()
        self.assertEqual((result['sequence_id'], result['timestamp_image']), (42, 123))
        self.assertEqual(result['objects'][0]['picking_cell_id'], 7)
        self.assertFalse(result['objects'][0]['observed'])
        self.assertEqual(result['objects'][0]['last_seen_timestamp_image'], 100)
        np.testing.assert_allclose(result['objects'][0]['pose'], pose)
        np.testing.assert_array_equal(result['objects'][0]['voxel_coordinates'], [[1, 2, 3], [3, 4, 5]])
        with self.assertRaises(ValueError):
            cells.write([{'id': 1, 'polygon_xyz_m': [[0, 0, 0]] * 21}])
        self.assertEqual(cells.read()['revision'], 1)
        self.assertEqual(len(objects.read()['objects']), 1)
        too_many_voxels = {'object_id': 11, 'picking_cell_id': None, 'pose': pose, 'rotation_valid': False,
                           'confidence': 1., 'voxel_coordinates': [[0, 0, 0]] * 8193}
        with self.assertRaises(ValueError):
            objects.write(43, 124, [too_many_voxels])
        self.assertEqual(objects.read()['sequence_id'], 42)

    def test_mapping_mode_is_shared_and_rejects_invalid_values(self):
        control = self.shm.mapping_control()
        control.write(system_shm_py.MappingMode.Dynamic)
        self.assertEqual(control.read_enum(), system_shm_py.MappingMode.Dynamic)
        control.write(system_shm_py.MappingMode.Static)
        self.assertEqual(control.read(), 0)
        control.write(1)
        script = "import sys,system_shm_py; s=system_shm_py.SystemShm(sys.argv[1],False,'child'); assert s.mapping_control().read()==1; s.mapping_control().write(0)"
        subprocess.run([sys.executable, '-c', script, self.name], check=True)
        self.assertEqual(control.read(), 0)
        control.write(2)
        self.assertEqual(control.read(), 2)
        with self.assertRaises(ValueError):
            control.write(3)
        self.assertEqual(control.read(), 2)

    def test_picked_object_id_queue(self):
        control = self.shm.mapping_control()
        control.write(system_shm_py.MappingMode.Dynamic)
        control.push_picked_object(26)
        control.push_picked_object(29)
        self.assertEqual(control.pop_picked_object(), 26)
        self.assertEqual(control.pop_picked_object(), 29)
        self.assertEqual(control.pop_picked_object(), 0)
        with self.assertRaises(ValueError):
            control.push_picked_object(0)

    def test_cell_buffer_is_shared_across_processes(self):
        self.shm.picking_cells().write([{'id': 5, 'polygon_xyz_m': [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}])
        script = "import sys,system_shm_py; s=system_shm_py.SystemShm(sys.argv[1],False,'child'); assert s.picking_cells().read()['regions'][0]['id']==5; s.picking_cells().write([])"
        subprocess.run([sys.executable, '-c', script, self.name], check=True)
        self.assertEqual(self.shm.picking_cells().read()['revision'], 2)
        self.assertEqual(self.shm.picking_cells().read()['regions'], [])

    def test_map_and_http_cell_write(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python/module_mapping'))
        from main import publish_static_map, publish_objects
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from mapping_viewer_backend import MappingViewerBackend
        log = np.zeros((100, 300, 150), np.float32)
        log[0, 0, 0], log[0, 0, 1] = -2, 2
        publish_static_map(self.shm.map(), log, 10, 11)
        data = self.shm.map().read()
        self.assertEqual((data.sequence_id, data.timestamp_image), (10, 11))
        np.testing.assert_array_equal(data.voxels[0, 0, :3], [1, 2, 0])
        obj = {'id': 8, 'picking_cell_id': None, 'center': np.array([.1, .2, .3]),
               'rotation': None, 'confidence': .6, 'observed': False, 'last_seen_image': 9, 'voxels': np.array([[1, 2, 3]])}
        publish_objects(self.shm.objects(), 12, 13, [obj])
        result = self.shm.objects().read()['objects'][0]
        self.assertFalse(result['rotation_valid'])
        self.assertIsNone(result['picking_cell_id'])
        np.testing.assert_allclose(result['pose'][:3, 3], [.1, .2, .3])
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            backend = MappingViewerBackend(self.shm, Path(directory) / 'cells.json')
            body = json.dumps({'regions': [{'id': 3, 'polygon_xyz_m': [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}]}).encode()
            status, _, data = backend.handle('POST', '/picking-cells', body)
            self.assertEqual((status, json.loads(data)['revision']), (200, 1))
            self.assertEqual(backend.handle('POST', '/mapping-mode', b'{"mode":1}')[0], 200)
            self.assertEqual(backend.handle('POST', '/command/reset')[0], 204)
            self.assertEqual(self.shm.mapping_control().pop_command(), 1)
            self.assertEqual(backend.handle('POST', '/mapping-mode', b'{"mode":2}')[0], 200)
            self.assertEqual(backend.handle('POST', '/command/reset')[0], 409)
            view = self.shm.map_view()
            view.write(42, 100, np.eye(4), bytes(15), b'[{"object_id":3}]')
            self.assertEqual(view.read_points(), bytes(15))
            self.assertEqual(json.loads(view.read_summary())[0]['object_id'], 3)
            np.testing.assert_array_equal(view.read_pose()['transform'], np.eye(4))

if __name__ == '__main__': unittest.main()
