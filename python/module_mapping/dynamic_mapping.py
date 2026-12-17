"""Build and track observed object surfaces in robot-base coordinates."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def assign_cell(center, cells):
    matches = []
    for cell in cells:
        polygon = cell.get('polygon_xyz_m', cell.get('polygon_xy_m'))
        if polygon and len(polygon) >= 3:
            contour = np.ascontiguousarray(np.asarray(polygon, dtype=np.float32)[:, :2])
            if cv2.pointPolygonTest(contour, tuple(map(float, center[:2])), False) >= 0:
                matches.append(cell['id'])
    return matches[0] if len(matches) == 1 else None


def point_pose(points):
    center = points.mean(axis=0)
    xy = points[:, :2] - center[:2]
    values, vectors = np.linalg.eigh(xy.T @ xy)
    rotation = None
    if values[-1] > 1e-12 and values[-1] - values[-2] > values[-1] * .1:
        y = vectors[:, -1]
        if y[0] < 0 or (y[0] == 0 and y[1] < 0):
            y = -y
        y = np.array([y[0], y[1], 0.])
        z = np.array([0., 0., 1.])
        rotation = np.column_stack((np.cross(y, z), y, z))
    return center, rotation


def observation(points, colors, cells, origin, voxel):
    # The raw pose is used only for association and observation stability.
    center, rotation = point_pose(points)
    indices = np.floor((points - origin) / voxel).astype(np.int32)
    # Pack coordinates into sortable integer keys; preserve XYZ lexicographic order.
    lower = indices.min(axis=0).astype(np.int64)
    span = indices.max(axis=0).astype(np.int64) - lower + 1
    if int(span[0]) * int(span[1]) * int(span[2]) <= np.iinfo(np.int64).max:
        shifted = indices.astype(np.int64) - lower
        keys = (shifted[:, 0] * span[1] + shifted[:, 1]) * span[2] + shifted[:, 2]
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        voxels = indices[first]
    else:
        voxels, inverse = np.unique(indices, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    rgb = np.column_stack([np.bincount(inverse, weights=colors[:, i], minlength=len(voxels))
                           for i in range(3)]) / (counts[:, None] * 255.)
    return {'center': center, 'rotation': rotation, 'voxels': voxels,
            'colors': rgb, 'picking_cell_id': assign_cell(center, cells)}


class VoxelEvidence:
    """Bounded log-odds evidence; unseen and occluded voxels are unchanged."""
    def __init__(self):
        self.entries = {}
        self.unmasked_counts = {}

    def update(self, coords, colors, clear, immediate=False):
        keys = list(self.entries)
        if clear is not None:
            free, unmasked = clear[:2] if isinstance(clear, tuple) else (clear, None)
            for index, (key, empty) in enumerate(zip(keys, free)):
                if empty:
                    self.entries[key][0] = 0 if immediate else self.entries[key][0] - 1.0
                    self.unmasked_counts.pop(key, None)
                elif unmasked is not None and unmasked[index]:
                    count = self.unmasked_counts.get(key, 0) + 1
                    self.unmasked_counts[key] = count
                    if immediate or count >= 10:
                        self.entries[key][0] = 0 if immediate else self.entries[key][0] - 1.0
                else:
                    self.unmasked_counts.pop(key, None)
        for coord, color in zip(coords, colors):
            key = tuple(map(int, coord))
            self.unmasked_counts.pop(key, None)
            if key in self.entries and self.entries[key][0] > 0:
                self.entries[key][0] = min(5, self.entries[key][0] + 1)
                self.entries[key][1] = color.copy()
            else:
                self.entries[key] = [2 if immediate else 1, color.copy()]
        self.entries = {k: v for k, v in self.entries.items() if v[0] > 0}
        if len(self.entries) > 8192:
            self.entries = dict(sorted(self.entries.items(), key=lambda item: item[1][0], reverse=True)[:8192])
        self.unmasked_counts = {k: v for k, v in self.unmasked_counts.items() if k in self.entries}

    def coordinates(self):
        return np.asarray(list(self.entries), dtype=np.int32).reshape(-1, 3)

    def visible(self):
        entries = [(k, v) for k, v in self.entries.items() if v[0] >= 1.5]
        return (np.asarray([k for k, _ in entries], dtype=np.int32).reshape(-1, 3),
                np.asarray([v[1] for _, v in entries], dtype=float).reshape(-1, 3))


def clear_voxels(coords, depth, base_camera, k, distortion, origin, voxel, max_depth, mask_union=None, include_visibility=False, include_camera_view=False, include_valid_depth=False):
    """True only where valid depth demonstrates that a previous voxel is empty."""
    clear = np.zeros(len(coords), dtype=bool)
    unmasked = np.zeros(len(coords), dtype=bool)
    visible = np.zeros(len(coords), dtype=bool)
    camera_view = np.zeros(len(coords), dtype=bool)
    valid_depth = np.zeros(len(coords), dtype=bool)
    def result():
        if include_valid_depth: return clear, unmasked, visible, camera_view, valid_depth
        if include_camera_view: return clear, unmasked, visible, camera_view
        return (clear, unmasked, visible) if include_visibility else ((clear, unmasked) if mask_union is not None else clear)
    if not len(coords):
        return result()
    world = (coords.astype(np.float64) + .5) * voxel + origin
    camera_from_base = np.linalg.inv(base_camera)
    points = world @ camera_from_base[:3, :3].T + camera_from_base[:3, 3]
    selected = np.flatnonzero((points[:, 2] > 0) & ((points[:, 2] <= max_depth) | include_camera_view))
    if not len(selected):
        return result()
    image, _ = cv2.projectPoints(points[selected], np.zeros(3), np.zeros(3), k, distortion)
    image = np.rint(image.reshape(-1, 2))
    inside = (np.isfinite(image).all(axis=1) & (image[:, 0] >= 0) & (image[:, 0] < depth.shape[1]) &
              (image[:, 1] >= 0) & (image[:, 1] < depth.shape[0]))
    selected, image = selected[inside], image[inside].astype(np.int64)
    camera_view[selected] = True
    measured = depth[image[:, 1], image[:, 0]].astype(np.float64) * .001
    valid = (measured > 0) & (measured <= max_depth) & (points[selected, 2] <= max_depth)
    valid_depth[selected] = valid
    delta = measured - points[selected, 2]
    clear[selected] = valid & (delta > .03)
    visible[selected] = valid & (delta >= -.03)
    if mask_union is not None:
        # Similar depth alone does not prove occupancy when segmentation never sees the object.
        unmasked[selected] = valid & (delta >= -.03) & (delta <= .03) & ~mask_union[image[:, 1], image[:, 0]]
    return result()


def publishable_objects(objects, min_voxels):
    """Keep weak tracks internally, but do not publish their stale poses."""
    return [obj for obj in objects if len(obj['voxels']) >= min_voxels]


class DynamicObjects:
    def __init__(self, max_distance=.15, origin=(0., 0., 0.), voxel=.01, min_voxels=100, small_frames=10):
        if max_distance <= 0 or min_voxels < 1 or small_frames < 1:
            raise ValueError('tracking distance, minimum voxels and frame count must be positive')
        self.max_distance = max_distance
        self.origin = np.asarray(origin, dtype=np.float64)
        self.voxel = voxel
        self.min_voxels = min_voxels
        self.small_frames = small_frames
        self.objects = {}
        self.next_id = 1
        self.capacity_warning = False

    def update(self, observations, now, clear_for_voxels=None, timestamp_image=0, allow_motion_updates=True, immediate=False):
        ids = list(self.objects)
        matched = set()
        matches = {}
        protected = set()
        for index, obs in enumerate(observations):
            if not obs.get('occluded'):
                continue
            source_id = obs.get('tracker_id')
            candidates = [i for i in ids if i not in protected and source_id is not None
                          and self.objects[i].get('tracker_id') == source_id]
            if not candidates and obs.get('center') is not None:
                candidates = sorted((i for i in ids if i not in protected and
                                     np.linalg.norm(self.objects[i]['tracking_center'] - obs['center']) <= self.max_distance),
                                    key=lambda i: np.linalg.norm(self.objects[i]['tracking_center'] - obs['center']))
            if candidates:
                protected.add(candidates[0])
            matched.add(index)
        available = [i for i in ids if i not in protected]
        complete = [i for i in range(len(observations)) if i not in matched]
        if available and complete:
            distances = np.array([[np.linalg.norm(self.objects[i]['tracking_center'] - observations[j]['center'])
                                   for j in complete] for i in available])
            rows, cols = linear_sum_assignment(np.where(distances <= self.max_distance, distances, 1e6))
            for row, col in zip(rows, cols):
                if distances[row, col] <= self.max_distance:
                    matches[available[row]] = observations[complete[col]]
                    matched.add(complete[col])
        for index in complete:
            if index not in matched:
                if len(self.objects) >= 100:
                    if not self.capacity_warning:
                        print('Dynamic object capacity reached; reset the map to track new objects.', flush=True)
                        self.capacity_warning = True
                    continue
                obj = observations[index]
                self.objects[self.next_id] = dict(obj, id=self.next_id, last_seen=now,
                                                 last_seen_image=timestamp_image, evidence=VoxelEvidence(),
                                                 candidate=None, candidate_count=0, duplicate_frames=0,
                                                 tracking_center=obj['center'], pose_ready=False, small_count=0)
                matches[self.next_id] = obj
                self.next_id += 1
        # A previously tracked surface can be assigned to a different ID. Depth
        # cannot mark that surface empty, so compare against stable matched masks.
        claimed = set()
        currently_seen = set()
        if any(i not in matches and i not in protected for i in self.objects):
            for object_id, current in matches.items():
                if self.objects[object_id]['candidate_count'] >= 2:
                    confirmed, _ = self.objects[object_id]['evidence'].visible()
                    claimed.update(map(tuple, confirmed))
                    currently_seen.update(map(tuple, current['voxels']))
        result = []
        expired = []
        for object_id, obj in self.objects.items():
            evidence = obj['evidence']
            current = matches.get(object_id)
            pose_updated = False
            if allow_motion_updates and current is None and object_id not in protected:
                existing, _ = evidence.visible()
                overlap = sum(tuple(v) in claimed for v in existing)
                support = sum(tuple(v) in currently_seen for v in existing)
                duplicate = (len(existing) >= 5 and overlap >= .8 * len(existing)
                             and support >= .2 * len(existing))
                obj['duplicate_frames'] = obj.get('duplicate_frames', 0) + 1 if duplicate else 0
                if obj['duplicate_frames'] >= 5:
                    expired.append(object_id)
                    continue
            else:
                obj['duplicate_frames'] = 0
            clear = clear_for_voxels(evidence.coordinates()) if clear_for_voxels is not None else None
            if object_id not in protected:
                new_coords = current['voxels'] if current is not None else np.empty((0, 3), np.int32)
                new_colors = current['colors'] if current is not None else np.empty((0, 3))
                if not allow_motion_updates:
                    evidence.unmasked_counts.clear()
                elif current is not None and isinstance(clear, tuple) and len(clear) > 4:
                    # Compare the observed surface footprint in XY. Keep a one-cell
                    # margin for depth and segmentation jitter; only valid rays may decay.
                    xy = {(int(x)+dx, int(y)+dy) for x, y in new_coords[:, :2]
                          for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
                    old_coords = evidence.coordinates()
                    outside = np.fromiter(((int(x), int(y)) not in xy for x, y in old_coords[:, :2]),
                                          dtype=bool, count=len(old_coords))
                    free, unmasked, visible, camera_view, valid = clear
                    clear = (valid & outside, np.zeros_like(unmasked), visible, camera_view, valid)
                evidence.update(new_coords, new_colors, clear if allow_motion_updates else None, immediate=immediate)
            voxels, colors = evidence.visible()
            # Do not use the small-object rule when most of the stored surface
            # cannot be checked due to field of view, occlusion, or invalid depth.
            checkable = clear[2] if isinstance(clear, tuple) and len(clear) > 2 else None
            enough_visible = (checkable is not None and len(checkable) > 0 and
                              np.count_nonzero(checkable) * 2 >= len(checkable))
            if allow_motion_updates and object_id not in protected and enough_visible and len(voxels) < self.min_voxels:
                obj['small_count'] += 1
                if obj['small_count'] >= (1 if immediate else self.small_frames):
                    expired.append(object_id)
                    continue
            else:
                obj['small_count'] = 0
            if current is not None and allow_motion_updates:
                # Require repeated similar, sufficiently complete observations before
                # replacing the pose. PCA uses confirmed accumulated voxel centers.
                previous = obj['candidate']
                similar = (previous is not None and np.linalg.norm(current['center'] - previous['center']) < .03
                           and (current['rotation'] is None or previous['rotation'] is None or
                                abs(np.dot(current['rotation'][:, 1], previous['rotation'][:, 1])) > .94))
                obj['candidate_count'] = obj['candidate_count'] + 1 if similar else 1
                obj['candidate'] = current
                pose_voxels = np.empty((0, 3), np.int32)
                if immediate or obj['candidate_count'] >= 3:
                    current_keys = set(map(tuple, current['voxels']))
                    pose_voxels = np.asarray([v for v in voxels if tuple(v) in current_keys], dtype=np.int32).reshape(-1, 3)
                if (immediate or obj['candidate_count'] >= 3) and len(pose_voxels) >= 3 and len(pose_voxels) >= .5 * len(current['voxels']):
                    points = (pose_voxels.astype(np.float64) + .5) * self.voxel + self.origin
                    center, rotation = point_pose(points)
                    if obj['pose_ready'] and obj['rotation'] is not None and rotation is not None and np.dot(obj['rotation'][:, 1], rotation[:, 1]) < 0:
                        rotation[:, :2] *= -1
                    obj.update(center=center, rotation=rotation, tracking_center=current['center'], pose_ready=True,
                               picking_cell_id=current['picking_cell_id'], tracker_id=current.get('tracker_id'),
                               last_seen=now, last_seen_image=timestamp_image)
                    pose_updated = True
            else:
                obj['candidate'] = None
                obj['candidate_count'] = 0
            if not evidence.entries and current is None and object_id not in protected:
                expired.append(object_id)
                continue
            if not len(voxels) or not obj['pose_ready']:
                continue
            result.append(dict(obj, voxels=voxels, colors=colors,
                               observed=current is not None or object_id in protected,
                               in_view=bool(checkable is not None and np.any(checkable)),
                               in_camera_view=bool(isinstance(clear, tuple) and len(clear) > 3 and np.any(clear[3])),
                               pose_updated=pose_updated,
                               confidence=(sum(v[0] for v in evidence.entries.values()) / (5 * len(evidence.entries))
                                           if evidence.entries else 0.0)))
        for object_id in expired:
            del self.objects[object_id]
        if expired:
            self.capacity_warning = False
        return result


def observations_from_frame(frame, masks, transform, rays, cells, origin, maximum, voxel, max_depth,
                            occluded=None, tracker_ids=None, depth=None):
    results = []
    if not len(masks):
        return results
    depth = frame.depth if depth is None else depth
    color = frame.color
    valid_depth = (depth > 0) & (depth <= max_depth * 1000)
    for i, mask in enumerate(masks):
        partial = bool(occluded[i]) if occluded is not None else False
        tracker_id = int(tracker_ids[i]) if tracker_ids is not None else None
        rows, cols = np.nonzero((mask != 0) & valid_depth)
        if len(rows) < 3:
            if partial:
                results.append({'occluded': True, 'tracker_id': tracker_id, 'center': None})
            continue
        z = depth[rows, cols].astype(np.float64) * .001
        camera_points = np.column_stack((rays[rows, cols] * z[:, None], z))
        points = camera_points @ transform[:3, :3].T + transform[:3, 3]
        inside = np.all((points >= origin) & (points < maximum), axis=1)
        if np.count_nonzero(inside) < 3:
            if partial:
                results.append({'occluded': True, 'tracker_id': tracker_id, 'center': None})
            continue
        result = observation(points[inside], color[rows[inside], cols[inside]], cells, origin, voxel)
        result.update(occluded=partial, tracker_id=tracker_id)
        results.append(result)
    return results
