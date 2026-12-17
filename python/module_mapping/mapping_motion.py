"""Estimate camera motion from consecutive time-aligned camera transforms."""
import numpy as np


class CameraMotion:
    def __init__(self, max_linear_speed=.01, max_angular_speed=.08, max_gap=.5):
        self.max_linear_speed = max_linear_speed
        self.max_angular_speed = max_angular_speed
        self.max_gap = max_gap
        self.previous = None

    def update(self, timestamp_us, transform):
        previous = self.previous
        self.previous = (timestamp_us, transform.copy())
        if previous is None:
            return False
        dt = (timestamp_us - previous[0]) * 1e-6
        if not .001 <= dt <= self.max_gap:
            return False
        relative_rotation = previous[1][:3, :3].T @ transform[:3, :3]
        cosine = np.clip((np.trace(relative_rotation) - 1) * .5, -1., 1.)
        linear = np.linalg.norm(transform[:3, 3] - previous[1][:3, 3]) / dt
        angular = np.arccos(cosine) / dt
        return bool(np.isfinite(linear) and np.isfinite(angular) and
                    linear <= self.max_linear_speed and angular <= self.max_angular_speed)
