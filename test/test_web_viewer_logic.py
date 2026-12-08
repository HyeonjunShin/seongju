import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np

spec = importlib.util.spec_from_file_location('viewer', Path(__file__).with_name('test_viewer.py'))
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


def test_snapshot_exposes_shared_data_and_handles_missing_robot():
    class Buffer:
        def __init__(self, value): self.value = value
        def read(self): return self.value
        def read_at(self, timestamp): return None
    frame = SimpleNamespace(sequence_id=3, timestamp_color=101, timestamp_depth=102,
                            color=np.zeros((530, 848, 3), np.uint8), depth=np.zeros((530, 848), np.uint16))
    obj = SimpleNamespace(sequence_id=3, timestamp_image=102, timestamp_detected=104,
                          tracker_id=-1, valid=False, pose=np.zeros((4, 4)))
    data = viewer.snapshot(Buffer(frame), Buffer(None), Buffer(2), Buffer(obj))
    assert data['camera']['sequence_id'] == 3
    assert data['robot'] is None and data['state'] == 2
    assert not data['object']['valid'] and data['object']['tracker_id'] == -1
    assert 'color' not in data['camera'] and 'depth' not in data['camera']
    assert viewer.encode_frame(frame, 'color').startswith(b'\xff\xd8')
    assert viewer.encode_frame(frame, 'depth').startswith(b'\xff\xd8')


def test_snapshot_builds_camera_frame_point_cloud():
    class Buffer:
        def __init__(self, value): self.value = value
        def read(self): return self.value
        def read_at(self, timestamp):
            assert timestamp == 102
            return SimpleNamespace(pose=SimpleNamespace(x=0, y=0, z=0, a=0, b=0, c=0))
    depth = np.zeros((530, 848), np.uint16)
    depth[0, 0] = 1000
    frame = SimpleNamespace(sequence_id=3, timestamp_color=101, timestamp_depth=102, depth=depth)
    obj = SimpleNamespace(sequence_id=3, timestamp_image=102, timestamp_detected=104,
                          tracker_id=-1, valid=False, pose=np.zeros((4, 4)))
    data = viewer.snapshot(Buffer(frame), Buffer(None), Buffer(2), Buffer(obj))
    assert len(data['points']) == 1
    assert np.isfinite(data['points']).all()
    np.testing.assert_allclose(data['camera_pose'], viewer.T_FLANGE_CAMERA)


def test_log_snapshots_uses_capture_time_and_skips_duplicate_frames(tmp_path):
    import json
    class Stop:
        count = 0
        def is_set(self): return False
        def wait(self, timeout):
            self.count += 1
            return self.count == 3
    path = tmp_path / 'viewer.jsonl'
    data = {'now_us': 123, 'camera': {'sequence_id': 3, 'timestamp_depth': 102},
            'state': 2, 'object': {'timestamp_image': 99}}
    viewer.log_snapshots(path, lambda: data, Stop())
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]['timestamp_image'] == 102
    assert records[0]['object']['timestamp_image'] == 99
    assert 'now_us' not in records[0]


def test_segmentation_visualizes_masks_and_labels():
    masks = np.zeros((1, 530, 848), np.uint8)
    masks[0, 100:110, 100:110] = 1
    seg = {'sequence_id': 7, 'timestamp_image': 123, 'tracker_ids': np.array([4]),
           'scores': np.array([0.9]), 'bboxes': np.array([[90, 90, 120, 120]]), 'masks': masks}
    image = viewer.segmentation_image(seg)
    assert image.shape == (530, 848, 3)
    assert image[105, 105].any()
    assert not image[200, 200].any()
    assert np.any(image[90, 90])
    assert viewer.segmentation_image({**seg, 'sequence_id': 0}) is None
