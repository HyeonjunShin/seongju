import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/module_mapping"))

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
        m.update(1, depth, rgb, np.eye(4), k, np.zeros(5), min_depth=.4, max_depth=1.2, epsilon=.13)
        a = m.log_odds.copy()
        self.assertTrue(np.any(a < 0))
        self.assertTrue(np.any(a > 0))
        self.assertTrue(np.any(a == 0))
        self.assertTrue(np.allclose(m.rgb[a > 0][0], [100, 50, 25]))
        m.update(1, depth, rgb, np.eye(4), k, np.zeros(5), min_depth=.4, max_depth=1.2, epsilon=.13)
        np.testing.assert_array_equal(a, m.log_odds)

    def test_close_depth_is_accepted_but_zero_depth_is_invalid(self):
        import torch
        from gpu_mapping import GPUOccupancyMap
        grids = [OccupancyMap((0, 0, .1), (.1, .1, .2), .1, epsilon=.01),
                 GPUOccupancyMap((0, 0, .1), (.1, .1, .2), .1, epsilon=.01, device='cpu')]
        if torch.cuda.is_available():
            grids.append(GPUOccupancyMap((0, 0, .1), (.1, .1, .2), .1, epsilon=.01, device='cuda'))
        for grid in grids:
            centers = np.array([[0., 0., .15]], np.float32)
            grid.centers = torch.from_numpy(centers).to(grid.device) if isinstance(grid, GPUOccupancyMap) else centers
            rgb = np.zeros((1, 1, 3), np.uint8)
            grid.update(1, np.array([[150]], np.uint16), rgb, np.eye(4), np.eye(3), np.zeros(5))
            before = grid.log_odds.item()
            self.assertGreater(before, 0)
            grid.update(2, np.zeros((1, 1), np.uint16), rgb, np.eye(4), np.eye(3), np.zeros(5))
            self.assertGreater(grid.log_odds.item(), 0)
            self.assertEqual(grid.log_odds.item(), before)

    def test_mapping_consumes_camera_without_segmentation(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import queue
        import threading
        import main

        stop = threading.Event()
        frame = SimpleNamespace(sequence_id=9, timestamp_depth=123, depth=np.array([[600]], np.uint16), color=np.array([[[10, 20, 30]]], np.uint8))
        pose = SimpleNamespace(x=0, y=0, z=0, a=0, b=0, c=0)
        class Camera:
            def wait_next(self, sequence, timeout_ms):
                self.sequence = sequence
                return frame
        class Grid:
            def __init__(self, *args): self.log_odds = np.zeros((1, 1, 1))
            def update(self, sequence, depth, rgb, *args, **kwargs):
                self.sequence = sequence
                np.testing.assert_array_equal(depth, frame.depth)
                stop.set()
            def occupied(self): return np.empty((0, 3)), np.empty((0, 3))
        camera = Camera()
        shm = SimpleNamespace(camera=lambda: camera, map=lambda: None, pose=lambda: SimpleNamespace(read_at=lambda timestamp: SimpleNamespace(pose=pose)))
        snapshots = queue.Queue(maxsize=1)
        with patch.object(main, 'OccupancyMap', Grid), patch.object(main, 'publish_static_map'):
            main.run(shm, stop, snapshots, queue.Queue(), SimpleNamespace(backend='cpu', max_depth=.8, decay=.05))
        self.assertEqual(camera.sequence, 0)
        self.assertEqual(snapshots.get_nowait()[3], 9)

    def test_mode_switch_preserves_static_state_and_keeps_process_running(self):
        import queue
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        import main
        stop = threading.Event()
        class Control:
            mode = 0
            def read(self): return self.mode
        control = Control()
        shm = SimpleNamespace(mapping_control=lambda: control)
        events = []
        def static(shm, mode_stop, snapshots, commands, args, state):
            events.append('static')
            state['grid'] = 'preserved'
            control.mode = 1
            self.assertTrue(mode_stop.is_set())
        def dynamic(shm, mode_stop, snapshots, commands, args, state):
            events.append('dynamic')
            self.assertEqual(state['grid'], 'preserved')
            mode_stop.set()
            self.assertFalse(stop.is_set())
            stop.set()
        with patch.object(main, 'run', static), patch.object(main, 'run_dynamic', dynamic):
            main.run_modes(shm, stop, queue.Queue(), queue.Queue(), SimpleNamespace())
        self.assertEqual(events, ['static', 'dynamic'])

    def test_idle_waits_without_scanning_and_then_resumes(self):
        import queue
        from types import SimpleNamespace
        from unittest.mock import patch
        import main
        class Control:
            mode = 2
            def read(self): return self.mode
        control = Control()
        class Stop:
            stopped = False
            def is_set(self): return self.stopped
            def wait(self, timeout): control.mode = 1; return False
        stop = Stop()
        shm = SimpleNamespace(mapping_control=lambda: control, objects=lambda: None,
                              map=lambda: SimpleNamespace(read=lambda: SimpleNamespace(voxels=np.zeros((1, 1, 1), np.uint8))))
        events = []
        def dynamic(shm, mode_stop, snapshots, commands, args, state):
            events.append('dynamic')
            stop.stopped = True
        with patch.object(main, 'run_dynamic', dynamic), patch.object(main, 'publish_objects'):
            main.run_modes(shm, stop, queue.Queue(), queue.Queue(), SimpleNamespace())
        self.assertEqual(events, ['dynamic'])

if __name__ == '__main__': unittest.main()
