import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/module_detection"))
from main import write_track


def test_keeps_selected_id_until_it_recovers():
    class Buffer:
        def write(self, value): self.value = value

    buffer = Buffer()
    frame = SimpleNamespace(sequence_id=42, timestamp_depth=123456)
    pose = np.eye(4)
    selected = write_track(buffer, frame, [], None)
    assert selected is None and not buffer.value.valid
    selected = write_track(buffer, frame, [(8, None, pose), (3, None, pose)], 3)
    assert selected == 3 and buffer.value.valid and buffer.value.tracker_id == 3
    selected = write_track(buffer, frame, [(8, None, pose)], selected)
    assert selected == 3 and not buffer.value.valid and buffer.value.tracker_id == 3
    selected = write_track(buffer, frame, [(3, None, pose), (1, None, pose)], selected)
    assert selected == 3 and buffer.value.valid and buffer.value.tracker_id == 3
    np.testing.assert_array_equal(buffer.value.pose, pose)


def test_track_diagnostics_records_all_candidates_and_selection(tmp_path):
    import json
    from main import log_track_result
    frame = SimpleNamespace(sequence_id=42, timestamp_color=120, timestamp_depth=123456)
    detected = [SimpleNamespace(tracker_id=3, score=0.95, bbox=np.array([1, 2, 3, 4]),
                                occluded=True, occlusion_score=0.9),
                SimpleNamespace(tracker_id=8, score=0.92, bbox=np.array([5, 6, 7, 8]),
                                occluded=False, occlusion_score=0.1)]
    path = tmp_path / 'track.jsonl'
    with path.open('w') as log:
        log_track_result(log, frame, detected, detected, [(8, None, np.eye(4))], True, 40, 3, False, 0)
    record = json.loads(path.read_text())
    assert record['timestamp_image'] == 123456 and record['previous_sequence_id'] == 40
    assert record['selected_tracker_id'] == 3 and not record['selected_valid']
    assert [x['pose_status'] for x in record['detections']] == ['occluded', 'valid']


def test_reselects_only_after_consecutive_missing_tracked_frames():
    from main import TrackSelection
    selection = TrackSelection(3)
    obj = lambda i: SimpleNamespace(tracker_id=i)
    pose = np.eye(4)
    clouds = [(8, None, pose)]
    assert selection.update([obj(3)], [(3, None, pose)], 0) == 3
    assert selection.update([obj(3), obj(8)], clouds, 0) == 3
    assert selection.update([obj(8)], clouds, 0) == 3
    assert selection.update([obj(3), obj(8)], clouds, 0) == 3
    assert selection.update([obj(8)], clouds, 0) == 3
    assert selection.update([obj(8)], clouds, 0) == 3
    assert selection.update([obj(8)], clouds, 0) == 8
    assert selection.update([], [], 0) == 8


def test_robot_state_controls_selection_and_output():
    from main import TrackSelection
    pose = np.eye(4)
    obj = lambda i: SimpleNamespace(tracker_id=i)
    clouds = lambda *ids: [(i, None, pose) for i in ids]
    selection = TrackSelection(2)
    assert selection.update([obj(3)], clouds(3), 0) == 3
    assert selection.update([obj(8)], clouds(8), 2) == 3
    assert selection.update([obj(8)], clouds(8), 3) == 3
    assert selection.update([obj(8)], clouds(8), 4) == 3
    assert selection.update([obj(3), obj(8)], clouds(3, 8), 0) == 8
    assert selection.update([obj(3)], clouds(3), 5) == 8
    assert selection.update([obj(3)], clouds(3), 5) == 8
    class Buffer:
        def write(self, value): self.value = value
    buffer = Buffer()
    frame = SimpleNamespace(sequence_id=1, timestamp_depth=1)
    write_track(buffer, frame, clouds(8), 8, enabled=False)
    assert not buffer.value.valid and buffer.value.tracker_id == 8
    write_track(buffer, frame, clouds(3), None)
    assert not buffer.value.valid
