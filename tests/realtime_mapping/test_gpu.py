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
        dynamic = np.zeros((530, 848), np.uint8)
        centers = np.array([[0, 0, .8], [1.84, 0, .8]], np.float32)
        grids = [OccupancyMap((0, 0, 0), (.2, .1, .1), .1),
                 GPUOccupancyMap((0, 0, 0), (.2, .1, .1), .1, device='cpu')]
        if torch.cuda.is_available():
            grids.append(GPUOccupancyMap((0, 0, 0), (.2, .1, .1), .1, device='cuda'))
        for grid in grids:
            grid.centers = torch.from_numpy(centers.copy()).to(grid.device) if isinstance(grid, GPUOccupancyMap) else centers.copy()
            grid.update(1, depth, rgb, dynamic, np.eye(4), k, distortion)
            counts = grid.count.cpu().numpy() if isinstance(grid, GPUOccupancyMap) else grid.count
            self.assertEqual(counts.ravel().tolist(), [1, 0])

    def test_cpu_and_tensor_implementation_agree(self):
        args = ((-.2, -.2, .4), (.2, .2, 1.2), .05)
        cpu = OccupancyMap(*args)
        gpu = GPUOccupancyMap(*args, device='cpu')
        k = np.array([[24., 0, 15.2], [0, 24., 14.8], [0, 0, 1.]])
        distortion = np.array([-.033, .036, -.0005, .00036, -.012])
        rng = np.random.default_rng(4)
        depth = np.full((32, 32), 800, np.uint16)
        color = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), np.uint8)
        mask[12:16, 12:16] = 1
        for seq in (1, 2):
            for grid in (cpu, gpu):
                grid.update(seq, depth, color, mask, np.eye(4), k, distortion)
        for name in ('log_odds', 'count', 'rgb', 'weight'):
            np.testing.assert_allclose(getattr(cpu, name), getattr(gpu, name).cpu().numpy(), atol=1e-4)
        self.assertFalse(gpu.update(2, depth, color, mask, np.eye(4), k, distortion))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not available')
    def test_cuda_matches_cpu_tensor(self):
        args = ((0, 0, .5), (.2, .2, 1.1), .05)
        cpu, cuda = GPUOccupancyMap(*args, device='cpu'), GPUOccupancyMap(*args, device='cuda')
        depth = np.full((4, 4), 800, np.uint16)
        color = np.full((4, 4, 3), 100, np.uint8)
        mask = np.zeros((4, 4), np.uint8)
        for grid in (cpu, cuda):
            grid.update(1, depth, color, mask, np.eye(4), np.eye(3), np.zeros(5))
        for name in ('log_odds', 'count', 'rgb', 'weight'):
            np.testing.assert_allclose(getattr(cpu, name), getattr(cuda, name).cpu().numpy(), atol=1e-4)

if __name__ == '__main__': unittest.main()
