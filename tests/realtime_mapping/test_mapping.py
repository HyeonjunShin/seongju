import unittest
import numpy as np
from mapping import OccupancyMap

class MappingTest(unittest.TestCase):
    def test_default_grid_covers_roi(self):
        from main import ORIGIN, MAXIMUM, VOXEL
        m = OccupancyMap(ORIGIN, MAXIMUM, VOXEL)
        self.assertEqual(VOXEL, .01)
        self.assertEqual(m.shape, (100, 300, 150))
        np.testing.assert_array_less(np.asarray(MAXIMUM) - 1e-6, m.origin + np.asarray(m.shape[::-1]) * VOXEL)

    def test_surface_occlusion_color_and_duplicate(self):
        m = OccupancyMap((0, 0, .5), (1, 1, 1.5), .25, epsilon=.01)
        depth = np.array([[1000]], np.uint16)
        rgb = np.array([[[100, 50, 25]]], np.uint8)
        k = np.array([[1., 0, 0], [0, 1., 0], [0, 0, 1.]])
        # Project all voxel centers onto the single pixel.
        m.update(1, depth, rgb, np.zeros((1, 1), np.uint8), np.eye(4), k, np.zeros(5), min_depth=.4, max_depth=1.2, epsilon=.13)
        a = m.log_odds.copy()
        self.assertTrue(np.any(a < 0))
        self.assertTrue(np.any(a > 0))
        self.assertTrue(np.any(a == 0))
        self.assertTrue(np.allclose(m.rgb[a > 0][0], [100, 50, 25]))
        m.update(1, depth, rgb, np.zeros((1, 1), np.uint8), np.eye(4), k, np.zeros(5), min_depth=.4, max_depth=1.2, epsilon=.13)
        np.testing.assert_array_equal(a, m.log_odds)
        n = OccupancyMap((0, 0, .5), (1, 1, 1.5), .25, epsilon=.13)
        n.update(1, depth, rgb, np.ones((1, 1), np.uint8), np.eye(4), k, np.zeros(5), min_depth=.4, max_depth=1.2)
        self.assertFalse(np.any(n.log_odds > 0))
        self.assertTrue(np.any(n.log_odds < 0))

if __name__ == '__main__': unittest.main()
