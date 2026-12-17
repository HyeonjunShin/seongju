import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python/module_mapping'))
from dynamic_mapping import DynamicObjects, assign_cell, observation


class DynamicTest(unittest.TestCase):
    def test_small_tracks_are_hidden_without_deleting_internal_evidence(self):
        from dynamic_mapping import publishable_objects
        tracker = DynamicObjects(min_voxels=100)
        coords = np.array([[i, 0, 0] for i in range(99)], np.int32)
        obj = {'center': np.zeros(3), 'rotation': None, 'voxels': coords,
               'colors': np.ones((99, 3)), 'picking_cell_id': None}
        for t in range(3):
            result = tracker.update([obj], t)
        self.assertEqual(publishable_objects(result, tracker.min_voxels), [])
        self.assertIn(1, tracker.objects)
        coords = np.vstack([coords, [[99, 0, 0]]])
        obj.update(voxels=coords, colors=np.ones((100, 3)))
        for t in range(3, 6):
            result = tracker.update([obj], t)
        self.assertEqual([o['id'] for o in publishable_objects(result, tracker.min_voxels)], [1])

    def test_immediate_mode_publishes_first_observation_and_clears_visible_voxels(self):
        tracker = DynamicObjects(min_voxels=3)
        coords = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.int32)
        obj = {'center': np.zeros(3), 'rotation': None, 'voxels': coords,
               'colors': np.ones((3, 3)), 'picking_cell_id': 1}
        first = tracker.update([obj], 1., timestamp_image=10, immediate=True)
        self.assertEqual(len(first), 1)
        self.assertTrue(first[0]['pose_updated'])
        self.assertEqual(len(first[0]['voxels']), 3)
        unknown = tracker.update([], 2., clear_for_voxels=lambda c: (np.zeros(len(c), bool), np.zeros(len(c), bool), np.zeros(len(c), bool)), immediate=True)
        self.assertEqual(len(unknown), 1)
        gone = tracker.update([], 3., clear_for_voxels=lambda c: (np.ones(len(c), bool), np.zeros(len(c), bool), np.ones(len(c), bool)), immediate=True)
        self.assertEqual(gone, [])
        self.assertNotIn(1, tracker.objects)

    def test_immediate_mode_removes_xy_ghost_and_unmasked_evidence_in_one_frame(self):
        from dynamic_mapping import VoxelEvidence
        evidence = VoxelEvidence()
        coords = np.array([[0, 0, 0], [1, 0, 0]], np.int32)
        evidence.update(coords, np.ones((2, 3)), None, immediate=True)
        evidence.update(np.empty((0, 3), np.int32), np.empty((0, 3)),
                        (np.array([True, False]), np.array([False, True])), immediate=True)
        self.assertEqual(len(evidence.visible()[0]), 0)

    def test_association_and_pose_stability(self):
        tracker = DynamicObjects(max_distance=.2)
        def obj(x):
            return {'center': np.array([x, 0., 0.]), 'rotation': None,
                    'voxels': np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]]), 'colors': np.ones((3, 3)), 'picking_cell_id': 1}
        self.assertEqual(tracker.update([obj(0), obj(.3)], 0.), [])
        tracker.update([obj(.28), obj(.02)], 1.)
        stable = tracker.update([obj(.28), obj(.02)], 2., timestamp_image=2)
        np.testing.assert_allclose(stable[0]['center'], [.005, .015, .005])
        hidden = tracker.update([], 100.)
        self.assertEqual(len(hidden), 2)
        self.assertFalse(hidden[0]['observed'])
        self.assertEqual([x['id'] for x in tracker.update([obj(.02)], 101.)], [1, 2])

    def test_published_pose_uses_confirmed_voxel_centers(self):
        origin = np.array([.5, -.5, -.2])
        tracker = DynamicObjects(max_distance=1., origin=origin, voxel=.1)
        voxels = np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0], [0, 3, 0]], np.int32)
        obj = {'center': np.array([.9, -.3, -.1]), 'rotation': np.eye(3),
               'voxels': voxels, 'colors': np.ones((len(voxels), 3)), 'picking_cell_id': None}
        for t in range(3):
            result = tracker.update([obj], t)
        expected = ((voxels + .5) * .1 + origin).mean(axis=0)
        np.testing.assert_allclose(result[0]['center'], expected)
        np.testing.assert_allclose(np.abs(result[0]['rotation'][:, 1]), [0, 1, 0], atol=1e-9)
        np.testing.assert_allclose(result[0]['rotation'][:, 2], [0, 0, 1])

    def test_pose_updates_from_confirmed_voxels_seen_now_despite_old_surface(self):
        tracker = DynamicObjects(max_distance=1., voxel=.01)
        old = np.array([[i, 0, 0] for i in range(60)], np.int32)
        current = np.array([[i, 0, 0] for i in range(20)], np.int32)
        def obs(coords):
            return {'center': np.zeros(3), 'rotation': None, 'voxels': coords,
                    'colors': np.ones((len(coords), 3)), 'picking_cell_id': 1}
        for t in range(3): tracker.update([obs(old)], t, timestamp_image=t+1)
        for t in range(3, 6): result = tracker.update([obs(current)], t, timestamp_image=t+1)
        self.assertTrue(result[0]['pose_updated'])
        self.assertAlmostEqual(result[0]['center'][0], .10)
        self.assertEqual(result[0]['last_seen_image'], 6)

    def test_partial_detection_preserves_prior_pose_and_does_not_create_objects(self):
        tracker = DynamicObjects(max_distance=.2)
        full = {'center': np.array([0., 0., 0.]), 'rotation': None,
                'voxels': np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]]), 'colors': np.ones((3, 3)),
                'picking_cell_id': 1, 'tracker_id': 7, 'occluded': False}
        for t in range(3):
            tracker.update([full], t, timestamp_image=10)
        partial = dict(full, center=np.array([.1, 0., 0.]), occluded=True)
        result = tracker.update([partial], 3., clear_for_voxels=lambda c: np.ones(len(c), bool), timestamp_image=20)
        self.assertEqual(len(result), 1)
        np.testing.assert_allclose(result[0]['center'], [.005, .015, .005])
        self.assertEqual(result[0]['last_seen_image'], 10)
        self.assertEqual(len(result[0]['voxels']), 3)
        self.assertTrue(result[0]['observed'])
        self.assertFalse(result[0]['pose_updated'])
        self.assertEqual(len(DynamicObjects().update([partial], 1.)), 0)

    def test_detection_visibility_and_tf_update_are_distinct(self):
        tracker = DynamicObjects()
        coords = np.array([[i, 0, 0] for i in range(25)], np.int32)
        obj = {'center': np.zeros(3), 'rotation': None, 'voxels': coords,
               'colors': np.ones((len(coords), 3)), 'picking_cell_id': None}
        def in_view(c): return np.zeros(len(c), bool), np.zeros(len(c), bool), np.ones(len(c), bool)
        for t in range(3): result = tracker.update([obj], t, clear_for_voxels=in_view)
        self.assertTrue(result[0]['observed'])
        self.assertTrue(result[0]['in_view'])
        self.assertTrue(result[0]['pose_updated'])
        missing = tracker.update([], 4, clear_for_voxels=in_view)
        self.assertFalse(missing[0]['observed'])
        self.assertTrue(missing[0]['in_view'])
        self.assertFalse(missing[0]['pose_updated'])
        detected = tracker.update([obj], 5, clear_for_voxels=in_view)
        self.assertTrue(detected[0]['observed'])
        self.assertFalse(detected[0]['pose_updated'])
        hidden = tracker.update([], 6, clear_for_voxels=lambda c: (np.zeros(len(c), bool), np.zeros(len(c), bool), np.zeros(len(c), bool)))
        self.assertFalse(hidden[0]['in_view'])

    def test_voxel_evidence_requires_repeated_hits_and_clear_observations(self):
        from dynamic_mapping import VoxelEvidence
        evidence = VoxelEvidence()
        coords = np.array([[0, 0, 0], [1, 0, 0]], np.int32)
        colors = np.ones((2, 3))
        evidence.update(coords, colors, None)
        self.assertEqual(len(evidence.visible()[0]), 0)
        evidence.update(coords, colors, None)
        self.assertEqual(len(evidence.visible()[0]), 2)
        evidence.update(np.empty((0, 3), np.int32), np.empty((0, 3)), np.array([False, False]))
        self.assertEqual(len(evidence.visible()[0]), 2)
        evidence.update(np.empty((0, 3), np.int32), np.empty((0, 3)), np.array([True, False]))
        self.assertEqual(len(evidence.visible()[0]), 1)
        evidence.update(np.empty((0, 3), np.int32), np.empty((0, 3)), np.array([True, False]))
        self.assertEqual(len(evidence.visible()[0]), 1)
        evidence.update(coords[:1], colors[:1], np.array([False, False]))
        self.assertEqual(len(evidence.visible()[0]), 1)
        evidence.update(coords[:1], colors[:1], np.array([False, False]))
        self.assertEqual(len(evidence.visible()[0]), 2)

    def test_unmasked_depth_requires_persistent_evidence_and_preserves_unknown(self):
        from dynamic_mapping import VoxelEvidence
        evidence = VoxelEvidence()
        voxels = np.array([[0, 0, 0], [1, 0, 0]], np.int32)
        colors = np.ones((2, 3))
        empty = np.empty((0, 3), np.int32)
        for _ in range(3): evidence.update(voxels, colors, None)
        for _ in range(9): evidence.update(empty, np.empty((0, 3)), (np.zeros(2, bool), np.array([True, False])))
        self.assertEqual(evidence.entries[(0, 0, 0)][0], 3)
        evidence.update(empty, np.empty((0, 3)), (np.zeros(2, bool), np.array([True, False])))
        self.assertEqual(evidence.entries[(0, 0, 0)][0], 2)
        self.assertEqual(evidence.entries[(1, 0, 0)][0], 3)

    def test_tracker_accumulates_and_clears_voxels_only_when_visible(self):
        tracker = DynamicObjects()
        voxels = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], np.int32)
        obj = {'center': np.zeros(3), 'rotation': None, 'voxels': voxels,
               'colors': np.ones((3, 3)), 'picking_cell_id': None}
        first = tracker.update([obj], 0., clear_for_voxels=lambda coords: np.zeros(len(coords), bool))
        self.assertEqual(first, [])
        second = tracker.update([obj], 1., clear_for_voxels=lambda coords: np.zeros(len(coords), bool))
        self.assertEqual(second, [])  # TF requires three stable observations.
        third = tracker.update([obj], 2., clear_for_voxels=lambda coords: np.zeros(len(coords), bool))
        self.assertEqual(len(third[0]['voxels']), 3)
        hidden = tracker.update([], 3., clear_for_voxels=lambda coords: np.zeros(len(coords), bool))
        self.assertEqual(len(hidden[0]['voxels']), 3)
        for t in range(4, 6):
            cleared = tracker.update([], t, clear_for_voxels=lambda coords: np.ones(len(coords), bool))
        self.assertEqual(cleared, [])
        self.assertIn(1, tracker.objects)
        recovered = tracker.update([obj], 8., clear_for_voxels=lambda coords: np.zeros(len(coords), bool))
        self.assertEqual(recovered[0]['id'], 1)
        for t in range(9, 20):
            tracker.update([], t, clear_for_voxels=lambda coords: np.ones(len(coords), bool))
        self.assertNotIn(1, tracker.objects)

    def test_unmatched_duplicate_removed_only_after_repeated_overlap(self):
        tracker = DynamicObjects(max_distance=.05)
        voxels = np.array([[i, 0, 0] for i in range(10)], np.int32)
        def obj(x):
            return {'center': np.array([x, 0., 0.]), 'rotation': None,
                    'voxels': voxels, 'colors': np.ones((10, 3)), 'picking_cell_id': None}
        for t in range(3):
            tracker.update([obj(0), obj(.1)], t)
        for t in range(3, 7):
            tracker.update([obj(0)], t)
            self.assertIn(2, tracker.objects)
        tracker.update([obj(0)], 7)
        self.assertNotIn(2, tracker.objects)
        self.assertIn(1, tracker.objects)

    def test_duplicate_detected_when_current_view_covers_only_part_of_surface(self):
        tracker = DynamicObjects(max_distance=.05)
        voxels = np.array([[i, 0, 0] for i in range(10)], np.int32)
        def obj(x, n):
            return {'center': np.array([x, 0., 0.]), 'rotation': None,
                    'voxels': voxels[:n], 'colors': np.ones((n, 3)), 'picking_cell_id': None}
        for t in range(3):
            tracker.update([obj(0, 10), obj(.1, 10)], t)
        for t in range(3, 8):
            tracker.update([obj(0, 4)], t)
        self.assertNotIn(2, tracker.objects)
        self.assertIn(1, tracker.objects)

    def test_distinct_or_unseen_objects_are_not_removed_as_duplicates(self):
        tracker = DynamicObjects(max_distance=.05)
        def obj(x, offset):
            voxels = np.array([[i + offset, 0, 0] for i in range(10)], np.int32)
            return {'center': np.array([x, 0., 0.]), 'rotation': None, 'voxels': voxels,
                    'colors': np.ones((10, 3)), 'picking_cell_id': None}
        for t in range(3):
            tracker.update([obj(0, 0), obj(.1, 8)], t)
        for t in range(3, 12):
            tracker.update([obj(0, 0)], t)
        self.assertIn(2, tracker.objects)
        for t in range(12, 20):
            tracker.update([], t)
        self.assertIn(2, tracker.objects)

    def test_xy_decay_removes_visible_old_footprint_but_keeps_unknown(self):
        tracker = DynamicObjects(max_distance=1., min_voxels=1)
        old = np.array([[0, 0, 0], [3, 0, 0], [6, 0, 0]], np.int32)
        current = np.array([[0, 0, 1]], np.int32)
        def obs(coords):
            return {'center': np.zeros(3), 'rotation': None, 'voxels': coords,
                    'colors': np.ones((len(coords), 3)), 'picking_cell_id': None}
        for t in range(3): tracker.update([obs(old)], t)
        def clear(coords):
            n = len(coords)
            valid = np.array([c[0] != 6 for c in coords], bool)
            return np.zeros(n, bool), np.zeros(n, bool), valid, valid, valid
        for t in range(3, 8): tracker.update([obs(current)], t, clear_for_voxels=clear)
        evidence = tracker.objects[1]['evidence'].entries
        self.assertIn((0, 0, 0), evidence)  # same XY, different Z
        self.assertNotIn((3, 0, 0), evidence)  # valid depth, outside current XY
        self.assertIn((6, 0, 0), evidence)  # invalid depth is unchanged

    def test_small_object_removed_only_after_sufficient_visible_frames(self):
        tracker = DynamicObjects()
        coords = np.array([[i, 0, 0] for i in range(99)], np.int32)
        obj = {'center': np.zeros(3), 'rotation': None, 'voxels': coords,
               'colors': np.ones((99, 3)), 'picking_cell_id': None}
        def view(n, fraction):
            valid = np.arange(n) < int(np.ceil(n * fraction))
            return np.zeros(n, bool), np.zeros(n, bool), valid
        for t in range(3): tracker.update([obj], t, clear_for_voxels=lambda c: view(len(c), 1))
        for t in range(3, 23): tracker.update([], t, clear_for_voxels=lambda c: view(len(c), 0))
        self.assertIn(1, tracker.objects)
        for t in range(23, 29): tracker.update([], t, clear_for_voxels=lambda c: view(len(c), 1))
        tracker.update([], 29, clear_for_voxels=lambda c: view(len(c), 0))
        for t in range(30, 39): tracker.update([], t, clear_for_voxels=lambda c: view(len(c), 1))
        self.assertIn(1, tracker.objects)
        tracker.update([], 39, clear_for_voxels=lambda c: view(len(c), 1))
        self.assertNotIn(1, tracker.objects)

    def test_object_with_100_voxels_is_retained(self):
        tracker = DynamicObjects()
        coords = np.array([[i, 0, 0] for i in range(100)], np.int32)
        obj = {'center': np.zeros(3), 'rotation': None, 'voxels': coords,
               'colors': np.ones((100, 3)), 'picking_cell_id': None}
        for t in range(15):
            tracker.update([obj], t, clear_for_voxels=lambda c: (np.zeros(len(c), bool), np.zeros(len(c), bool), np.ones(len(c), bool)))
        self.assertIn(1, tracker.objects)

    def test_voxel_clear_projection_preserves_hidden_invalid_and_outside(self):
        from dynamic_mapping import clear_voxels
        coords = np.array([[0, 0, 5], [1, 0, 5], [2, 0, 5]])
        k = np.array([[10., 0, 0], [0, 10., 0], [0, 0, 1.]])
        def clear(depth, pose=np.eye(4)):
            return clear_voxels(coords, depth, pose, k, np.zeros(5), np.zeros(3), .1, 1.2)
        self.assertFalse(clear(np.zeros((10, 10), np.uint16)).any())
        self.assertFalse(clear(np.full((10, 10), 300, np.uint16)).any())
        self.assertTrue(clear(np.full((10, 10), 900, np.uint16)).all())
        pose = np.eye(4); pose[0, 3] = 100
        self.assertFalse(clear(np.full((10, 10), 900, np.uint16), pose).any())

    def test_unmasked_projection_requires_valid_visible_depth_and_no_mask(self):
        from dynamic_mapping import clear_voxels
        coords = np.array([[0, 0, 5], [1, 0, 5], [2, 0, 5]])
        k = np.array([[10., 0, 0], [0, 10., 0], [0, 0, 1.]])
        depth = np.full((10, 10), 550, np.uint16)
        mask = np.zeros(depth.shape, bool)
        def run(d, m):
            return clear_voxels(coords, d, np.eye(4), k, np.zeros(5), np.zeros(3), .1, 1.2, m)
        free, unmasked = run(depth, mask)
        self.assertFalse(free.any()); self.assertTrue(unmasked.all())
        self.assertFalse(run(depth, np.ones_like(mask))[1].any())
        self.assertFalse(run(np.zeros_like(depth), mask)[1].any())
        self.assertFalse(run(np.full_like(depth, 300), mask)[1].any())

    def test_visibility_counts_only_valid_unoccluded_depth(self):
        from dynamic_mapping import clear_voxels
        coords = np.array([[0, 0, 5], [1, 0, 5], [2, 0, 5]])
        k = np.array([[10., 0, 0], [0, 10., 0], [0, 0, 1.]])
        mask = np.zeros((10, 10), bool)
        def visible(depth, pose=np.eye(4)):
            return clear_voxels(coords, depth, pose, k, np.zeros(5), np.zeros(3), .1, 1.2, mask, include_visibility=True)[2]
        self.assertTrue(visible(np.full((10, 10), 550, np.uint16)).all())
        self.assertFalse(visible(np.zeros((10, 10), np.uint16)).any())
        self.assertFalse(visible(np.full((10, 10), 300, np.uint16)).any())
        pose = np.eye(4); pose[0, 3] = 100
        self.assertFalse(visible(np.full((10, 10), 550, np.uint16), pose).any())

    def test_camera_field_of_view_is_independent_of_depth(self):
        from dynamic_mapping import clear_voxels
        coords = np.array([[0, 0, 5], [1, 0, 5]])
        k = np.array([[10., 0, 0], [0, 10., 0], [0, 0, 1.]])
        depth = np.zeros((10, 10), np.uint16)
        result = clear_voxels(coords, depth, np.eye(4), k, np.zeros(5), np.zeros(3), .1, 1.2,
                              np.zeros_like(depth, bool), include_visibility=True, include_camera_view=True)
        self.assertFalse(result[2].any())
        self.assertTrue(result[3].all())
        moved = np.eye(4); moved[0, 3] = 100
        result = clear_voxels(coords, depth, moved, k, np.zeros(5), np.zeros(3), .1, 1.2,
                              np.zeros_like(depth, bool), include_visibility=True, include_camera_view=True)
        self.assertFalse(result[3].any())

    def test_projection_ignores_nonfinite_and_unrepresentable_pixel_coordinates(self):
        import warnings
        from unittest.mock import patch
        from dynamic_mapping import clear_voxels
        coords = np.array([[0, 0, 5], [1, 0, 5], [2, 0, 5], [3, 0, 5]])
        image = np.array([[[np.nan, 1]], [[np.inf, 1]], [[1e50, 1]], [[2, 2]]], np.float64)
        with patch('dynamic_mapping.cv2.projectPoints', return_value=(image, None)), warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            clear, unmasked, visible = clear_voxels(coords, np.full((10, 10), 900, np.uint16), np.eye(4),
                                                     np.eye(3), np.zeros(5), np.zeros(3), .1, 1.2,
                                                     np.zeros((10, 10), bool), include_visibility=True)
        np.testing.assert_array_equal(clear, [False, False, False, True])
        np.testing.assert_array_equal(visible, [False, False, False, True])
        self.assertFalse(unmasked.any())

    def test_observation_and_cell_assignment(self):
        cells = [{'id': 7, 'polygon_xyz_m': [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]}]
        self.assertEqual(assign_cell([.5, .5, .2], cells), 7)
        self.assertIsNone(assign_cell([1.5, .5, .2], cells))
        points = np.array([[.1, .1, .1], [.1, .2, .1], [.1, .3, .1]])
        obj = observation(points, np.ones((3, 3)), cells, np.zeros(3), .1)
        np.testing.assert_allclose(obj['center'], [.1, .2, .1])
        self.assertEqual(obj['picking_cell_id'], 7)
        np.testing.assert_allclose(obj['rotation'][:, 2], [0, 0, 1])
        np.testing.assert_allclose(np.cross(obj['rotation'][:, 0], obj['rotation'][:, 1]), [0, 0, 1])
        self.assertEqual(obj['voxels'].shape[1], 3)

    def test_saved_cells_load_without_overwriting_live_regions(self):
        import json
        import tempfile
        from main import load_picking_cells
        class Buffer:
            def __init__(self): self.data = {'revision': 0, 'regions': []}
            def read(self): return self.data
            def write(self, regions): self.data = {'revision': self.data['revision'] + 1, 'regions': regions}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'cells.json'
            cells = [{'id': 3, 'polygon_xyz_m': [[0, 0, 0], [1, 0, 0], [0, 1, 0]]}]
            path.write_text(json.dumps({'coordinate_frame': 'robot_base', 'units': 'm', 'regions': cells}))
            buffer = Buffer()
            load_picking_cells(buffer, None, path)
            self.assertEqual(buffer.read()['regions'], cells)
            buffer.write([])
            load_picking_cells(buffer, None, path)
            self.assertEqual(buffer.read()['regions'], [])
            load_picking_cells(buffer, path, path)
            self.assertEqual(buffer.read()['regions'], cells)

    def test_observation_voxel_colors_match_reference(self):
        rng = np.random.default_rng(19)
        points = rng.uniform(-.4, .4, (2000, 3))
        colors = rng.integers(0, 256, (2000, 3), dtype=np.uint8)
        result = observation(points, colors, [], np.zeros(3), .1)
        indices = np.floor(points / .1).astype(np.int32)
        expected, inverse = np.unique(indices, axis=0, return_inverse=True)
        rgb = np.zeros((len(expected), 3), np.float64)
        np.add.at(rgb, inverse, colors)
        rgb /= np.bincount(inverse)[:, None] * 255.
        np.testing.assert_array_equal(result['voxels'], expected)
        np.testing.assert_allclose(result['colors'], rgb)

    def test_observation_reads_frame_arrays_once_and_keeps_per_voxel_colors(self):
        from dynamic_mapping import observations_from_frame
        class Frame:
            def __init__(self): self.depth_reads = self.color_reads = 0
            @property
            def depth(self):
                self.depth_reads += 1
                return np.full((2, 3), 500, np.uint16)
            @property
            def color(self):
                self.color_reads += 1
                return np.full((2, 3, 3), [10, 20, 30], np.uint8)
        frame = Frame()
        rays = np.zeros((2, 3, 2)); rays[:, :, 0] = [[0, .1, .2], [0, .1, .2]]
        result = observations_from_frame(frame, np.ones((2, 2, 3), np.uint8), np.eye(4), rays,
                                         [], np.array([-1., -1., 0.]), np.array([1., 1., 1.]), .1, 1.)
        self.assertEqual((frame.depth_reads, frame.color_reads), (1, 1))
        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(result[0]['colors'], np.tile(np.array([10, 20, 30]) / 255., (len(result[0]['voxels']), 1)))

    def test_dynamic_freezes_while_moving_and_removes_picked_id(self):
        import queue
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        import main, object_pose, dynamic_mapping, mapping_motion
        stop = threading.Event()
        obj = dict(id=7, picking_cell_id=None, center=np.zeros(3), rotation=np.eye(3),
                   confidence=.8, observed=True, in_view=True, in_camera_view=True,
                   pose_updated=True, last_seen_image=1, last_seen=1.,
                   voxels=np.array([[0, 0, 0]], np.int32), colors=np.ones((1, 3)))
        class Tracker:
            def __init__(self, *args): self.objects = {7: {'evidence': SimpleNamespace(unmasked_counts={})}}; self.min_voxels = 1; self.calls = 0
            def update(self, *args, **kwargs): self.calls += 1; return [obj]
        tracker = Tracker()
        class Track:
            n = 0
            def read_segmentation(self):
                self.n += 1
                if self.n == 3: stop.set()
                return dict(sequence_id=self.n, timestamp_image=self.n * 100000,
                            masks=np.zeros((0, 1, 1), np.uint8), occluded=[], tracker_ids=[])
        track = Track()
        class Control:
            calls = 0
            def pop_picked_object(self):
                self.calls += 1
                return 7 if self.calls == 3 else 0
        writes = []
        shm = SimpleNamespace(map=lambda: SimpleNamespace(read=lambda: SimpleNamespace(voxels=np.zeros((1,1,1), np.uint8))),
            camera=lambda: None, track=lambda: track, picking_cells=lambda: SimpleNamespace(read=lambda: {'regions': []}),
            objects=lambda: SimpleNamespace(write=lambda *args: writes.append(args)),
            mapping_control=lambda: Control(),
            pose=lambda: SimpleNamespace(read_at=lambda t: SimpleNamespace(pose=SimpleNamespace(x=0,y=0,z=0,a=0,b=0,c=0))))
        def frame(seq): return SimpleNamespace(timestamp_depth=seq*100000, depth=np.ones((1,1), np.uint16), color=np.zeros((1,1,3), np.uint8))
        cache = SimpleNamespace(get=frame, thread=SimpleNamespace(join=lambda: None))
        args = SimpleNamespace(static_map=None, match_distance=.15, max_depth=1., min_object_voxels=1)
        motion = SimpleNamespace(update=lambda timestamp, transform: timestamp == 100000)
        with patch.object(main, 'FrameCache', return_value=cache), patch.object(object_pose, 'camera_rays', return_value=np.zeros((1,1,2))), \
             patch.object(dynamic_mapping, 'DynamicObjects', return_value=tracker), patch.object(mapping_motion, 'CameraMotion', return_value=motion), \
             patch.object(dynamic_mapping, 'observations_from_frame', return_value=[]):
            main.run_dynamic(shm, stop, queue.Queue(maxsize=1), queue.Queue(), args)
        self.assertEqual(tracker.calls, 1)
        self.assertNotIn(7, tracker.objects)
        populated = [v for v in writes if v[2]]
        self.assertTrue(populated)
        self.assertFalse(populated[-1][2][0]['observed'])
        self.assertTrue(any(seq == 2 and not objects for seq, timestamp, objects in writes))

    def test_dynamic_mode_synchronizes_camera_and_publishes_objects(self):
        import queue
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        import main
        import object_pose
        stop = threading.Event()
        frame = SimpleNamespace(sequence_id=4, timestamp_depth=123,
                                depth=np.array([[500, 500, 500]], np.uint16),
                                color=np.full((1, 3, 3), 128, np.uint8))
        robot = SimpleNamespace(x=0, y=0, z=0, a=0, b=0, c=0)
        class Track:
            def read_segmentation(self):
                stop.set()
                return {'sequence_id': 4, 'timestamp_image': 123, 'masks': np.ones((1, 1, 3), np.uint8), 'occluded': [0], 'tracker_ids': [1]}
        shm = SimpleNamespace(map=lambda: SimpleNamespace(read=lambda: SimpleNamespace(voxels=np.zeros((1, 1, 1), np.uint8))),
                              camera=lambda: SimpleNamespace(read_sequence=lambda seq: frame),
                              track=lambda: Track(), picking_cells=lambda: SimpleNamespace(read=lambda: {'regions': []}),
                              mapping_control=lambda: SimpleNamespace(pop_picked_object=lambda: 0),
                              objects=lambda: SimpleNamespace(write=lambda *args: None),
                              pose=lambda: SimpleNamespace(read_at=lambda timestamp: SimpleNamespace(pose=robot)))
        snapshots = queue.Queue(maxsize=1)
        args = SimpleNamespace(picking_cells=None, static_map=None, match_distance=.15,
                               object_clear_frames=3, max_depth=.8)
        rays = np.array([[[0., 0.], [.1, 0.], [.2, 0.]]])
        with patch.object(main, 'FrameCache', return_value=SimpleNamespace(get=lambda seq: frame, thread=SimpleNamespace(join=lambda: None))), patch.object(object_pose, 'camera_rays', return_value=rays), patch.object(main, 'T_FLANGE_CAMERA', np.eye(4)), patch.object(main, 'ORIGIN', (0., -1.5, -.6)), patch.object(main, 'MAXIMUM', (1.5, 1.5, 1.)):
            main.run_dynamic(shm, stop, snapshots, queue.Queue(), args)
        points, colors, _, seq, objects = snapshots.get_nowait()
        self.assertEqual(seq, 4)
        self.assertEqual(objects, [])  # One observation is not yet confirmed.
        self.assertEqual(points.shape[1], 3)
        self.assertEqual(colors.shape, points.shape)

if __name__ == '__main__': unittest.main()
