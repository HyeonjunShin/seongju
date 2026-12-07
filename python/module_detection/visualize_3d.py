"""Interactive OpenCV view of object clouds in the robot base frame."""
import cv2
import numpy as np


def render_scene(objects, yaw, pitch, camera=None, processing_ms=None, camera_view=False):
    image = np.full((720, 960, 3), 24, np.uint8)
    extents = [np.zeros((1, 3)), np.eye(3) * 0.1]
    if camera is not None:
        extents.append(np.vstack((camera[:3, 3], camera[:3, 3] + 0.1 * camera[:3, :3].T)))
    for _, points, transform in objects:
        extents.extend((points, transform[:3, 3][None, :] + 0.08 * transform[:3, :3].T))
    points = np.concatenate(extents)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    span = max(np.ptp(points, axis=0).max(), 0.2)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    if camera_view and camera is not None:
        # Optical camera axes: X right, Y down, Z forward.
        right = camera[:3, :3] @ np.array([cy, 0, -sy])
        up = camera[:3, :3] @ np.array([-sy * sp, -cp, -cy * sp])
    else:
        right = np.array([cy, -sy, 0])
        up = np.array([-sy * sp, -cy * sp, cp])

    def project(points):
        relative = np.asarray(points) - center
        return np.rint(np.column_stack((480 + relative @ right * 550 / span,
                                         360 - relative @ up * 550 / span))).astype(int)

    def frame(transform, length):
        origin = transform[:3, 3]
        ends = origin + length * transform[:3, :3].T
        pixels = project(np.vstack((origin, ends)))
        for i, color in enumerate(((0, 0, 255), (0, 220, 0), (255, 100, 0))):
            cv2.arrowedLine(image, tuple(pixels[0]), tuple(pixels[i + 1]), color, 2, tipLength=0.18)

    frame(np.eye(4), 0.1)
    cv2.putText(image, 'BASE', tuple(project(np.zeros((1, 3)))[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if camera is not None:
        frame(camera, 0.1)
        cv2.putText(image, 'CAMERA', tuple(project(camera[:3, 3][None, :])[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    palette = ((0, 220, 255), (255, 150, 50), (220, 80, 220), (180, 220, 80))
    for tracker_id, points, transform in objects:
        stride = max(1, (len(points) + 4999) // 5000)
        xy = project(points[::stride])
        valid = (xy[:, 0] >= 0) & (xy[:, 0] < 960) & (xy[:, 1] >= 0) & (xy[:, 1] < 720)
        xy = xy[valid]
        image[xy[:, 1], xy[:, 0]] = palette[(tracker_id or 0) % len(palette)]
        frame(transform, 0.08)
        origin = tuple(project(transform[:3, 3][None, :])[0])
        cv2.circle(image, origin, 4, (255, 255, 255), -1)
        cv2.putText(image, f'ID {tracker_id}', origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if not objects:
        cv2.putText(image, 'No valid object pose (check detection, depth and robot pose)', (15, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    cv2.putText(image, 'Drag: rotate | X red, Y green, Z blue | metres', (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    if processing_ms is not None:
        text = f'Processing: {processing_ms:.1f} ms ({1000 / processing_ms:.1f} FPS)'
        cv2.putText(image, text, (15, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return image


class PointCloudViewer:
    def __init__(self):
        self.window = 'Object poses in robot base'
        self.yaw, self.pitch = 0.0, 0.0
        self.last_mouse = None
        self.objects = []
        self.camera = None
        self.processing_ms = None
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self._mouse)
        self.update([])

    def _mouse(self, event, x, y, flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.last_mouse = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.last_mouse = None
        elif event == cv2.EVENT_MOUSEMOVE and self.last_mouse is not None:
            self.yaw += (x - self.last_mouse[0]) * 0.01
            self.pitch = np.clip(self.pitch + (y - self.last_mouse[1]) * 0.01, -1.55, 1.55)
            self.last_mouse = (x, y)
            self.update(self.objects, self.camera, self.processing_ms)

    def update(self, objects, camera=None, processing_ms=None):
        self.objects = objects
        self.camera = camera
        self.processing_ms = processing_ms
        cv2.imshow(self.window, render_scene(objects, self.yaw, self.pitch, camera, processing_ms, camera_view=True))

    def is_open(self):
        return cv2.getWindowProperty(self.window, cv2.WND_PROP_VISIBLE) >= 1

    def close(self):
        if self.is_open():
            cv2.destroyWindow(self.window)
