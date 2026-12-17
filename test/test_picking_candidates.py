import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python/module_mapping'))
from picking_candidates import select_picking_candidates


class PickingCandidatesTest(unittest.TestCase):
    def test_filters_stale_and_unsafe_objects_and_sorts_by_confidence(self):
        def obj(identifier, confidence, **changes):
            value = dict(object_id=identifier, confidence=confidence, picking_cell_id=1,
                         observed=True, in_view=True, pose_updated=True, rotation_valid=True,
                         last_seen_timestamp_image=1_000_000, voxel_coordinates=[(1, 2, 3)] * 100)
            value.update(changes)
            return value
        snapshot = dict(timestamp_image=1_000_000, objects=[
            obj(1, .4), obj(2, .9), obj(3, 1, observed=False),
            obj(4, 1, pose_updated=False), obj(5, 1, picking_cell_id=None),
            obj(6, 1, voxel_coordinates=[(1, 2, 3)] * 99),
            obj(7, 1, rotation_valid=False), obj(8, 1, in_view=False),
            obj(9, 1, last_seen_timestamp_image=999_999)])
        self.assertEqual([x['object_id'] for x in select_picking_candidates(snapshot, now_us=1_100_000)], [3, 4, 8, 9, 2, 1])
        self.assertEqual(select_picking_candidates(snapshot, now_us=1_600_000), [])
        self.assertEqual(select_picking_candidates(snapshot, now_us=999_999), [])
        self.assertEqual([x['object_id'] for x in select_picking_candidates(snapshot, now_us=1_100_000, object_id=1)], [1])


if __name__ == '__main__':
    unittest.main()
