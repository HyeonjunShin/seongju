import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python/module_mapping'))
from mapping_motion import CameraMotion
from dynamic_mapping import DynamicObjects


class MotionTest(unittest.TestCase):
    def test_speed_requires_valid_recent_pair_and_checks_camera_rotation(self):
        motion = CameraMotion()
        identity = np.eye(4)
        self.assertFalse(motion.update(1_000_000, identity))
        self.assertTrue(motion.update(1_100_000, identity))
        moved = identity.copy(); moved[0, 3] = .02
        self.assertFalse(motion.update(1_200_000, moved))
        turned = moved.copy(); angle = .1
        turned[:3, :3] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        self.assertFalse(motion.update(1_300_000, turned))
        self.assertFalse(motion.update(2_000_000, turned))
        self.assertTrue(motion.update(2_100_000, turned))

    def test_fast_motion_does_not_decay_or_update_pose(self):
        tracker = DynamicObjects(min_voxels=3)
        coords = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]], dtype=np.int32)
        obj = dict(center=np.zeros(3), rotation=None, voxels=coords, colors=np.ones((3, 3)), picking_cell_id=1)
        for i in range(3): tracker.update([obj], i, timestamp_image=i+1)
        old = tracker.objects[1]['last_seen_image']
        clear = lambda c: (np.ones(len(c), bool), np.zeros(len(c), bool), np.ones(len(c), bool))
        for i in range(3, 15):
            result = tracker.update([obj], i, clear_for_voxels=clear, timestamp_image=i+1, allow_motion_updates=False)
        self.assertEqual(tracker.objects[1]['last_seen_image'], old)
        self.assertFalse(result[0]['pose_updated'])
        self.assertEqual(len(result[0]['voxels']), 3)
        self.assertEqual(tracker.objects[1]['small_count'], 0)

if __name__ == '__main__': unittest.main()
