"""Object point clouds and poses in the robot base frame (metres)."""
from functools import lru_cache

import cv2
import numpy as np

T_FLANGE_CAMERA = np.array([
    [0.0, -0.819152, 0.573576, 0.09445],
    [1.0, 0.0, 0.0, -0.0449],
    [0.0, 0.573576, 0.819152, 0.06003],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
RGB_K = np.array([[408.187, 0, 423.758], [0, 408.422, 267.838], [0, 0, 1]], dtype=np.float64)
RGB_DISTORTION = np.array([-0.0338431, 0.0365947, -0.000509794, 0.000362439, -0.0127204])


@lru_cache(maxsize=1)
def camera_rays():
    """Undistorted rays for this fixed camera calibration and image size."""
    rows, cols = np.indices((530, 848))
    pixels = np.column_stack((cols.ravel(), rows.ravel())).astype(np.float64)
    return cv2.undistortPoints(pixels[:, None, :], RGB_K, RGB_DISTORTION).reshape(530, 848, 2)


def base_from_flange(pose):
    """Robot TCP is assumed to coincide with the flange; mm and RPY degrees."""
    a, b, c = np.deg2rad([pose.a, pose.b, pose.c])
    ca, cb, cc = np.cos([a, b, c])
    sa, sb, sc = np.sin([a, b, c])
    transform = np.eye(4)
    transform[:3, :3] = [[cc*cb, cc*sb*sa-sc*ca, cc*sb*ca+sc*sa],
                         [sc*cb, sc*sb*sa+cc*ca, sc*sb*ca-cc*sa],
                         [-sb, cb*sa, cb*ca]]
    transform[:3, 3] = np.array([pose.x, pose.y, pose.z]) / 1000
    return transform


def object_pose(depth, mask, t_base_flange):
    """Return base-frame points and object transform, or None for insufficient data.

    Aligned RGB depth is in mm. PCA is constrained to the base XY plane;
    its sign is fixed toward +X (then +Y) for deterministic output.
    """
    if depth.shape != mask.shape or depth.shape != (530, 848):
        raise ValueError('Expected aligned 848x530 depth and mask')
    rows, cols = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(rows) < 3:
        return None
    rays = camera_rays()[rows, cols]
    z = depth[rows, cols].astype(np.float64) * 0.001
    points = np.column_stack((rays * z[:, None], z))
    t = t_base_flange @ T_FLANGE_CAMERA
    points = points @ t[:3, :3].T + t[:3, 3]
    center = points.mean(axis=0)
    xy = points[:, :2] - center[:2]
    values, vectors = np.linalg.eigh(xy.T @ xy)
    if values[-1] <= 1e-12 or values[-1] - values[-2] <= values[-1] * 0.1:
        return None
    y = vectors[:, -1]
    if y[0] < 0 or (abs(y[0]) < 1e-12 and y[1] < 0):
        y = -y
    y = np.array([*y, 0.0])
    z_axis = np.array([0.0, 0.0, 1.0])
    result = np.eye(4)
    result[:3, :3] = np.column_stack((np.cross(y, z_axis), y, z_axis))
    result[:3, 3] = center
    return points, result


def object_poses(depth, objects, t_base_flange):
    """Compute poses only for objects the detector considers fully visible."""
    results = []
    for obj in objects:
        if obj.occluded:
            continue
        result = object_pose(depth, obj.mask, t_base_flange)
        if result is not None:
            results.append((obj.tracker_id, *result))
    return results


class PoseContinuity:
    """Keep PCA axis signs continuous for each recently observed track."""
    def __init__(self, max_missing_frames):
        self.max_missing_frames = max_missing_frames
        self.frame = 0
        self.axes = {}

    def update(self, clouds):
        self.frame += 1
        self.axes = {key: item for key, item in self.axes.items()
                     if self.frame - item[1] <= self.max_missing_frames + 1}
        for tracker_id, _points, transform in clouds:
            previous = self.axes.get(tracker_id)
            if previous is not None and np.dot(transform[:3, 1], previous[0]) < 0:
                transform[:3, :2] *= -1
            self.axes[tracker_id] = (transform[:3, 1].copy(), self.frame)
        self.axes = {key: item for key, item in self.axes.items()
                     if self.frame - item[1] <= self.max_missing_frames}
        return clouds
