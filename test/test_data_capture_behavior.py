import json
from types import SimpleNamespace

import cv2
import numpy as np
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from test_data_capture import save_capture


def check_save_capture(tmp_path):
    frame = SimpleNamespace(sequence_id=2, timestamp_color=123, timestamp_depth=125,
                            color=np.array([[[255, 0, 0]]], dtype=np.uint8),
                            depth=np.array([[1234]], dtype=np.uint16))
    pose = SimpleNamespace(timestamp_us=123, pose=SimpleNamespace(x=1, y=2, z=3, a=4, b=5, c=6),
                           joint=SimpleNamespace(**{f"angle_{i}": i * 10 for i in range(1, 7)}))
    save_capture(tmp_path, frame, pose)
    assert cv2.imread(str(tmp_path / 'color/123.png'))[0, 0].tolist() == [0, 0, 255]
    assert cv2.imread(str(tmp_path / 'depth/123.png'), cv2.IMREAD_UNCHANGED)[0, 0] == 1234
    data = json.loads((tmp_path / 'pose/123.json').read_text())
    assert data['pose'] == dict(x=1, y=2, z=3, a=4, b=5, c=6)
    assert data['joint'] == {f'angle_{i}': i * 10 for i in range(1, 7)}
    assert data['timestamp_color_us'] == 123
    assert data['timestamp_depth_us'] == 125
    try:
        save_capture(tmp_path, frame, pose)
    except FileExistsError:
        pass
    else:
        raise AssertionError("Existing capture was overwritten")


class CaptureTest(unittest.TestCase):
    def test_save_capture(self):
        with TemporaryDirectory() as directory:
            check_save_capture(Path(directory))


if __name__ == "__main__":
    unittest.main()
