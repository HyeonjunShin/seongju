"""Select candidates from a fresh shared-memory dynamic-map snapshot."""
import math
import time


def select_picking_candidates(snapshot, *, object_id=None, now_us=None, max_age_us=500_000, min_voxels=100):
    """Return remembered candidates, ordered by confidence descending.

    Read a new snapshot immediately before both target selection and execution.
    Camera timestamps must use the same global clock as now_us.
    """
    if max_age_us < 0 or min_voxels < 1:
        raise ValueError('max_age_us must be nonnegative and min_voxels must be positive')
    now_us = time.time_ns() // 1000 if now_us is None else now_us
    timestamp = snapshot['timestamp_image']
    if timestamp <= 0 or not 0 <= now_us - timestamp <= max_age_us:
        return []
    candidates = [obj for obj in snapshot['objects']
                  if (object_id is None or obj['object_id'] == object_id)
                  and obj['picking_cell_id'] is not None
                  and obj['rotation_valid'] and 0 < obj['last_seen_timestamp_image'] <= timestamp
                  and len(obj['voxel_coordinates']) >= min_voxels
                  and math.isfinite(obj['confidence']) and 0 <= obj['confidence'] <= 1]
    return sorted(candidates, key=lambda obj: (-obj['confidence'], obj['object_id']))
