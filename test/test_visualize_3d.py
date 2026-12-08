import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/module_detection"))
from visualize_3d import render_scene


def test_render_scene_with_and_without_objects():
    empty = render_scene([], 0.5, 0.4)
    pose = np.eye(4)
    pose[:3, 3] = [0.3, 0.2, 0.4]
    points = np.array([[0.3, 0.2, 0.4], [0.35, 0.2, 0.4]])
    image = render_scene([(7, points, pose)], 0.5, 0.4)
    assert image.shape == (720, 960, 3)
    assert np.any(image != empty)


def test_camera_frame_is_drawn_even_without_objects():
    camera = np.eye(4)
    camera[:3, 3] = [0.5, 0.2, 0.3]
    assert np.any(render_scene([], 0.5, 0.4, camera) != render_scene([], 0.5, 0.4))


def test_render_scene_displays_processing_time():
    assert np.any(
        render_scene([], 0.5, 0.4, processing_ms=25.0) != render_scene([], 0.5, 0.4)
    )


def test_camera_view_matches_image_pixel_directions():
    camera = np.eye(4)
    transform = np.eye(4)
    left = np.array([[-0.3, 0.0, 1.0]])
    right = np.array([[0.3, 0.0, 1.0]])
    top = np.array([[0.0, -0.3, 1.0]])
    bottom = np.array([[0.0, 0.3, 1.0]])
    objects = [
        (1, left, transform),
        (2, right, transform),
        (3, top, transform),
        (4, bottom, transform),
    ]
    image = render_scene(objects, 0, 0, camera, camera_view=True)
    palette = [(255, 150, 50), (220, 80, 220), (180, 220, 80), (0, 220, 255)]
    pixels = [
        np.argwhere(np.all(image == color, axis=2)).mean(axis=0) for color in palette
    ]
    assert pixels[0][1] < pixels[1][1]
    assert pixels[2][0] < pixels[3][0]
