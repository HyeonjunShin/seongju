import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/module_mapping"))

import struct
import tempfile
import unittest
import numpy as np
from stl_export import export_stl

class STLTest(unittest.TestCase):
    def test_adjacent_voxels_have_no_internal_faces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'map.stl'
            grid = np.ones((1, 1, 2), dtype=bool)
            self.assertEqual(export_stl(path, grid, (1, 2, 3), .01), 20)
            data = path.read_bytes()
            self.assertEqual(struct.unpack_from('<I', data, 80)[0], 20)
            self.assertEqual(len(data), 84 + 20 * 50)
            triangles = np.frombuffer(data, dtype=np.dtype([('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')]), offset=84)
            vertices = triangles['v'].reshape(-1, 3)
            np.testing.assert_allclose(vertices.min(axis=0), [1, 2, 3], atol=1e-6)
            np.testing.assert_allclose(vertices.max(axis=0), [1.02, 2.01, 3.01], atol=1e-6)
            self.assertTrue(np.all(np.einsum('ij,ij->i', np.cross(triangles['v'][:,1]-triangles['v'][:,0], triangles['v'][:,2]-triangles['v'][:,0]), triangles['normal']) > 0))

    def test_empty_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'empty.stl'
            self.assertEqual(export_stl(path, np.zeros((1, 1, 1), bool), (0, 0, 0), .01), 0)
            self.assertEqual(path.stat().st_size, 84)

if __name__ == '__main__': unittest.main()
