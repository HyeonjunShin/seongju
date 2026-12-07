import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python/module_detection'))
from object_pose import object_pose, base_from_flange


def test_unprojection_transform_and_horizontal_pca():
    depth = np.zeros((530, 848), np.uint16)
    depth[268, 420:428] = 1000
    mask = depth > 0
    pose = SimpleNamespace(x=100, y=200, z=300, a=0, b=0, c=90)
    points, transform = object_pose(depth, mask, base_from_flange(pose))
    assert points.shape == (8, 3)
    np.testing.assert_allclose(transform[:3, 3], points.mean(axis=0))
    np.testing.assert_allclose(transform[:3, 2], [0, 0, 1])
    np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
    assert np.linalg.det(transform[:3, :3]) > 0.999
    assert abs(transform[0, 1]) > 0.99


def test_invalid_or_degenerate_depth_has_no_pose():
    depth = np.zeros((530, 848), np.uint16)
    assert object_pose(depth, np.ones_like(depth, bool), np.eye(4)) is None


def test_occluded_objects_are_not_processed():
    from object_pose import object_poses
    depth = np.zeros((530, 848), np.uint16)
    depth[268, 420:428] = 1000
    objects = [SimpleNamespace(mask=depth > 0, occluded=True, tracker_id=1),
               SimpleNamespace(mask=depth > 0, occluded=False, tracker_id=2)]
    results = object_poses(depth, objects, np.eye(4))
    assert [result[0] for result in results] == [2]


def test_unprojection_matches_direct_distortion_correction():
    import cv2
    from object_pose import RGB_K, RGB_DISTORTION, T_FLANGE_CAMERA
    depth = np.zeros((530, 848), np.uint16)
    depth[150, 100:110] = 1200
    points, _ = object_pose(depth, depth > 0, np.eye(4))
    pixels = np.column_stack((np.arange(100, 110), np.full(10, 150))).astype(float)
    rays = cv2.undistortPoints(pixels[:, None, :], RGB_K, RGB_DISTORTION)[:, 0, :]
    camera_points = np.column_stack((rays * 1.2, np.full(10, 1.2)))
    expected = camera_points @ T_FLANGE_CAMERA[:3, :3].T + T_FLANGE_CAMERA[:3, 3]
    np.testing.assert_allclose(points, expected, atol=1e-10)
