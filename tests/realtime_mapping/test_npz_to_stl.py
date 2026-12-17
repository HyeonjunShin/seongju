import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/module_mapping"))

import struct
import tempfile
import unittest
import numpy as np
from npz_to_stl import convert

class ConvertTest(unittest.TestCase):
    def test_conversion_threshold_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'map.npz', Path(tmp) / 'map.stl'
            np.savez(src, log_odds=np.array([[[.85, 0.]]], np.float32), origin_xyz_m=[1, 2, 3], voxel_size_m=.01, coordinate_frame='robot_base', array_order='ZYX', format_version=1)
            self.assertEqual(convert(src, dst), 12)
            self.assertEqual(struct.unpack_from('<I', dst.read_bytes(), 80)[0], 12)
            with self.assertRaises(FileExistsError): convert(src, dst)
            self.assertTrue(src.exists())

    def test_reject_wrong_coordinate_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / 'map.npz', Path(tmp) / 'map.stl'
            np.savez(src, log_odds=np.ones((1, 1, 1)), origin_xyz_m=[0, 0, 0], voxel_size_m=.01, coordinate_frame='camera', array_order='ZYX', format_version=1)
            with self.assertRaises(ValueError): convert(src, dst)
            self.assertFalse(dst.exists())

if __name__ == '__main__': unittest.main()
