"""Voxel-centric projective occupancy map in robot-base metres."""

from functools import lru_cache

import cv2
import numpy as np


def camera_ray_bounds(k, distortion, height, width):
    """Conservative normalized-ray bounds derived from the calibrated image."""
    return _camera_ray_bounds(tuple(np.asarray(k).ravel()), tuple(np.asarray(distortion).ravel()), height, width)


@lru_cache(maxsize=8)
def _camera_ray_bounds(k_values, distortion_values, height, width):
    k = np.asarray(k_values, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(distortion_values, dtype=np.float64)
    y, x = np.indices((height, width), dtype=np.float32)
    pixels = np.column_stack((x.ravel(), y.ravel())).reshape(-1, 1, 2)
    rays = cv2.undistortPoints(pixels, k, distortion).reshape(-1, 2)
    if not np.isfinite(rays).all():
        raise ValueError("Camera calibration produced invalid image rays")
    # Preserve edge pixels despite pixel rounding and numerical differences.
    margin = 2.0 / min(k[0, 0], k[1, 1])
    return (float(rays[:, 0].min() - margin), float(rays[:, 0].max() + margin),
            float(rays[:, 1].min() - margin), float(rays[:, 1].max() + margin))


class OccupancyMap:
    def __init__(self, origin, maximum, voxel, epsilon=0.005):
        self.origin = np.asarray(origin, np.float32)
        self.maximum = np.asarray(maximum, np.float32)
        self.voxel = voxel
        self.epsilon = epsilon
        dims = np.ceil((np.asarray(maximum, np.float64) - np.asarray(origin, np.float64)) / voxel - 1e-9).astype(int)
        self.shape = tuple(dims[::-1])
        z, y, x = np.indices(self.shape, dtype=np.float32)
        self.centers = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
        self.centers *= voxel
        self.centers += self.origin + voxel / 2
        self.log_odds = np.zeros(self.shape, np.float32)
        self.count = np.zeros(self.shape, np.uint32)
        self.rgb = np.zeros((*self.shape, 3), np.float32)
        self.weight = np.zeros(self.shape, np.float32)
        self.last_sequence = 0

    def update(
        self,
        sequence,
        depth,
        rgb,
        base_camera,
        k,
        distortion,
        min_depth=0.0,
        max_depth=1.0,
        epsilon=None,
        decay=0.0,
    ):
        if not 0 <= decay <= 1:
            raise ValueError('decay must be between 0 and 1')
        if sequence <= self.last_sequence:
            return False
        self.last_sequence = sequence
        epsilon = self.epsilon if epsilon is None else epsilon
        inverse = np.linalg.inv(base_camera)
        rotation, translation = inverse[:3, :3], inverse[:3, 3]
        flat_l, flat_n = self.log_odds.ravel(), self.count.ravel()
        flat_c, flat_w = self.rgb.reshape(-1, 3), self.weight.ravel()
        height, width = depth.shape
        xmin, xmax, ymin, ymax = camera_ray_bounds(k, distortion, height, width)
        # Chunking bounds peak memory while preserving vectorized voxel operations.
        for start in range(0, len(self.centers), 200000):
            p = self.centers[start : start + 200000] @ rotation.T + translation
            z = p[:, 2]
            valid = ((z > 0) & (z <= max_depth + max(epsilon, 0.0)) & (p[:, 0] >= xmin*z) & (p[:, 0] <= xmax*z)
                     & (p[:, 1] >= ymin*z) & (p[:, 1] <= ymax*z))
            idx = np.flatnonzero(valid)
            if not len(idx):
                continue
            points = p[idx]
            uv, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), k, distortion)
            uv = np.rint(uv.reshape(-1, 2)).astype(np.int32)
            valid = (
                (uv[:, 0] >= 0)
                & (uv[:, 0] < width)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < height)
            )
            idx, uv, points = idx[valid], uv[valid], points[valid]
            u, v = uv[:, 0], uv[:, 1]
            measured = depth[v, u].astype(np.float32) * 0.001
            valid = (measured > 0) & (measured >= min_depth) & (measured <= max_depth)
            delta = measured - points[:, 2]
            free = valid & (delta > epsilon)
            hit = valid & (np.abs(delta) <= epsilon)
            selected = free | hit
            if decay:
                stale = ~selected & (measured > 0) & (points[:, 2] >= min_depth) & (points[:, 2] <= max_depth)
                stale_ids = start + idx[stale]
                flat_l[stale_ids] *= 1 - decay
                cleared_stale = stale_ids[flat_l[stale_ids] < np.log(0.7 / 0.3)]
                flat_c[cleared_stale] = 0
                flat_w[cleared_stale] = 0
            ids = start + idx[selected]
            if not len(ids):
                continue
            hit_selected = hit[selected]
            flat_l[ids] = np.clip(
                flat_l[ids] + np.where(hit_selected, 0.85, -0.85), -4, 4
            )
            flat_n[ids] += (flat_n[ids] < np.iinfo(np.uint32).max).astype(np.uint32)
            hits = start + idx[hit]
            if len(hits):
                w = flat_w[hits]
                colors = rgb[v[hit], u[hit]].astype(np.float32)
                flat_c[hits] += (colors - flat_c[hits]) / (w[:, None] + 1)
                flat_w[hits] = w + 1
            cleared = ids[flat_l[ids] <= np.log(0.3 / 0.7)]
            flat_c[cleared] = 0
            flat_w[cleared] = 0
        return True

    def occupied(self):
        mask = self.log_odds.ravel() >= np.log(0.7 / 0.3)
        return self.centers[mask].copy(), (self.rgb.reshape(-1, 3)[mask] / 255).copy()
