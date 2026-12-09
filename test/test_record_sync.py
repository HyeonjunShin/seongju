import cv2
import json
from types import SimpleNamespace

import numpy as np

from test_record import save_frame


def test_save_frame_records_images_pose_and_calibration(tmp_path):
    frame = SimpleNamespace(sequence_id=7, timestamp_color=1001, timestamp_depth=1000,
                            color=np.ones((2, 3, 3), dtype=np.uint8),
                            depth=np.ones((2, 3), dtype=np.uint16))
    pose = SimpleNamespace(pose=SimpleNamespace(x=100, y=0, z=0, a=0, b=0, c=0),
                           timestamp_us=1000)
    path = tmp_path / 'record.jsonl'
    with path.open('w') as file:
        save_frame(file, tmp_path, frame, pose)
    lines = path.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record['timestamp_depth_us'] == 1000
    assert record['timestamp_color_us'] == 1001
    color = cv2.imread(str(tmp_path / record['color_path']), cv2.IMREAD_UNCHANGED)
    depth = cv2.imread(str(tmp_path / record['depth_path']), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(cv2.cvtColor(color, cv2.COLOR_BGR2RGB), frame.color)
    np.testing.assert_array_equal(depth, frame.depth)
    assert depth.dtype == np.uint16
    assert record['T_base_flange'][0][3] == 0.1
    assert np.shape(record['intrinsic']) == (3, 3)
    assert np.shape(record['T_flange_camera']) == (4, 4)


def test_main_attaches_to_existing_shared_memory(tmp_path):
    from unittest.mock import patch
    from contextlib import nullcontext
    import test_record

    calls = []
    class SharedMemory:
        def __init__(self, *args):
            calls.append(args)
        def camera(self):
            return object()
        def pose(self):
            return object()

    with patch.object(test_record.system_shm_py, 'SystemShm', SharedMemory), \
         patch.object(test_record, 'record_loop'), \
         patch.object(test_record, 'terminal_input', return_value=nullcontext()), \
         patch('sys.argv', ['test_record.py', '--output', str(tmp_path)]):
        test_record.main()
    assert calls == [('system_shm', False, 'Recorder')]


def test_record_loop_captures_only_when_space_is_pressed(tmp_path):
    import io
    from unittest.mock import patch
    import test_record

    frame = SimpleNamespace(sequence_id=7, timestamp_color=1001, timestamp_depth=1000,
                            color=np.ones((2, 3, 3), dtype=np.uint8),
                            depth=np.ones((2, 3), dtype=np.uint16))
    pose = SimpleNamespace(pose=SimpleNamespace(x=100, y=0, z=0, a=0, b=0, c=0),
                           timestamp_us=1000)
    class Camera:
        def read(self):
            return frame
    class Robot:
        def read_at(self, timestamp):
            return pose
    output = io.StringIO()
    with patch.object(test_record, 'read_key', side_effect=['x', ' ', ' ', KeyboardInterrupt]):
        try:
            test_record.record_loop(Camera(), Robot(), 0, output, tmp_path)
        except KeyboardInterrupt:
            pass
    records = [json.loads(line) for line in output.getvalue().splitlines()]
    assert len(records) == 2
    assert records[0]['color_path'] != records[1]['color_path']
    assert all((tmp_path / record['depth_path']).exists() for record in records)
