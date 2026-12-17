import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/module_mapping"))

import unittest
import numpy as np
import torch
from mapping import OccupancyMap
from gpu_mapping import GPUOccupancyMap

class GPUMapTest(unittest.TestCase):
    def test_default_grid_covers_roi(self):
        from main import ORIGIN, MAXIMUM, VOXEL
        grid = GPUOccupancyMap(ORIGIN, MAXIMUM, VOXEL, device="cpu")
        self.assertEqual(grid.shape, (100, 300, 150))

    def test_distortion_fold_does_not_create_false_observation(self):
        k = np.array([[408.187, 0, 423.758], [0, 408.422, 267.838], [0, 0, 1.]])
        distortion = np.array([-.0338431, .0365947, -.000509794, .000362439, -.0127204])
        depth = np.full((530, 848), 800, np.uint16)
        rgb = np.full((530, 848, 3), 100, np.uint8)
        centers = np.array([[0, 0, .8], [1.84, 0, .8]], np.float32)
        grids = [OccupancyMap((0, 0, 0), (.2, .1, .1), .1),
                 GPUOccupancyMap((0, 0, 0), (.2, .1, .1), .1, device='cpu')]
        if torch.cuda.is_available():
            grids.append(GPUOccupancyMap((0, 0, 0), (.2, .1, .1), .1, device='cuda'))
        for grid in grids:
            grid.centers = torch.from_numpy(centers.copy()).to(grid.device) if isinstance(grid, GPUOccupancyMap) else centers.copy()
            grid.update(1, depth, rgb, np.eye(4), k, distortion)
            counts = grid.count.cpu().numpy() if isinstance(grid, GPUOccupancyMap) else grid.count
            self.assertEqual(counts.ravel().tolist(), [1, 0])

    def test_unobserved_voxels_fade_only_in_camera_range(self):
        centers = np.array([[0., 0., .6], [0., 0., .75], [0., 0., 1.1], [2., 0., .6]], np.float32)
        depth = np.array([[600]], np.uint16)
        rgb = np.zeros((1, 1, 3), np.uint8)
        grids = [OccupancyMap((0, 0, 0), (.4, .1, .1), .1),
                 GPUOccupancyMap((0, 0, 0), (.4, .1, .1), .1, device='cpu')]
        if torch.cuda.is_available():
            grids.append(GPUOccupancyMap((0, 0, 0), (.4, .1, .1), .1, device='cuda'))
        for grid in grids:
            tensor = isinstance(grid, GPUOccupancyMap)
            grid.centers = torch.from_numpy(centers.copy()).to(grid.device) if tensor else centers.copy()
            grid.log_odds[...] = 2.
            grid.update(1, depth, rgb, np.eye(4), np.eye(3), np.zeros(5), decay=.05)
            values = grid.log_odds.cpu().numpy().ravel() if tensor else grid.log_odds.ravel()
            self.assertGreater(values[0], 2.)  # newly observed surface
            self.assertLess(values[1], 2.)  # inside FOV, hidden by surface
            self.assertGreater(values[1], 0.)
            self.assertEqual(values[2], 2.)  # beyond depth range
            self.assertEqual(values[3], 2.)  # outside FOV
            previous = values.copy()
            grid.update(2, np.zeros_like(depth), rgb, np.eye(4), np.eye(3), np.zeros(5), decay=.05)
            values = grid.log_odds.cpu().numpy().ravel() if tensor else grid.log_odds.ravel()
            np.testing.assert_array_equal(values, previous)  # missing depth preserves confidence
            self.assertEqual(values[2], 2.)
            self.assertEqual(values[3], 2.)

    def test_cpu_and_tensor_implementation_agree(self):
        args = ((-.2, -.2, .4), (.2, .2, 1.2), .05)
        cpu = OccupancyMap(*args)
        gpu = GPUOccupancyMap(*args, device='cpu')
        k = np.array([[24., 0, 15.2], [0, 24., 14.8], [0, 0, 1.]])
        distortion = np.array([-.033, .036, -.0005, .00036, -.012])
        rng = np.random.default_rng(4)
        depth = np.full((32, 32), 800, np.uint16)
        color = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        for seq in (1, 2):
            for grid in (cpu, gpu):
                grid.update(seq, depth, color, np.eye(4), k, distortion)
        for name in ('log_odds', 'count', 'rgb', 'weight'):
            np.testing.assert_allclose(getattr(cpu, name), getattr(gpu, name).cpu().numpy(), atol=1e-4)
        self.assertFalse(gpu.update(2, depth, color, np.eye(4), k, distortion))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_matches_cpu_tensor(self):
        args = ((0, 0, .5), (.2, .2, 1.1), .05)
        cpu, cuda = GPUOccupancyMap(*args, device='cpu'), GPUOccupancyMap(*args, device='cuda')
        depth = np.full((4, 4), 800, np.uint16)
        color = np.full((4, 4, 3), 100, np.uint8)
        for grid in (cpu, cuda):
            grid.update(1, depth, color, np.eye(4), np.eye(3), np.zeros(5))
        for name in ('log_odds', 'count', 'rgb', 'weight'):
            np.testing.assert_allclose(getattr(cpu, name), getattr(cuda, name).cpu().numpy(), atol=1e-4)

if __name__ == '__main__': unittest.main()
