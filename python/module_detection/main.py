"""Independent shared-memory inference consumer; start Supervisor/camera first."""

import argparse
from pathlib import Path
import signal
import sys
import time

import system_shm_py
import numpy as np

from runtime_detector import Detector
from tracking import InstanceTracker
from object_pose import PoseContinuity, base_from_flange, object_poses


class TrackSelection:
    def __init__(self, max_missing_frames):
        self.max_missing_frames = max_missing_frames
        self.selected_id = None
        self.missing_frames = 0
        self.previous_state = None
        self.completed_id = None

    def update(self, objects, clouds, state):
        if state == 0:
            if self.previous_state == 4:
                self.completed_id = self.selected_id
                self.selected_id = None
                self.missing_frames = 0
            if self.selected_id is not None:
                if any(obj.tracker_id == self.selected_id for obj in objects):
                    self.missing_frames = 0
                else:
                    self.missing_frames += 1
                    if self.missing_frames >= self.max_missing_frames:
                        self.selected_id = None
                        self.missing_frames = 0
            if self.selected_id is None:
                candidates = [item[0] for item in clouds if item[0] != self.completed_id]
                if candidates:
                    self.selected_id = min(candidates)
                    self.completed_id = None
        self.previous_state = state
        return self.selected_id


def write_track(buffer, frame, clouds, selected_id, enabled=True):
    """Publish the selected track or an invalid result while its pose is missing."""
    result = system_shm_py.ObjectPose()
    result.sequence_id = frame.sequence_id
    result.timestamp_image = frame.timestamp_depth
    result.timestamp_detected = time.time_ns() // 1000
    if selected_id is not None:
        result.tracker_id = selected_id
        for tracker_id, _points, transform in clouds:
            if enabled and tracker_id == selected_id:
                result.pose = transform
                result.valid = True
                break
    buffer.write(result)
    return selected_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shm-name", default="system_shm")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/media/uon/EXT_SSD/model/onnx/pipeline_848_fp32.onnx"),
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.1,
        help="Minimum score sent to ByteTrack, including recovery detections",
    )
    parser.add_argument(
        "--track-threshold",
        type=float,
        default=0.8,
        help="High-score matching threshold; new IDs require this + 0.1",
    )
    parser.add_argument(
        "--track-buffer",
        type=int,
        default=30,
        help="Lost-track retention in processed frames",
    )
    args = parser.parse_args()

    running = True

    def stop(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    if not 0.1 <= args.confidence < args.track_threshold < 0.9:
        parser.error("Require 0.1 <= confidence < track-threshold < 0.9")
    if args.track_buffer < 1:
        parser.error("track-buffer must be positive")
    shm = system_shm_py.SystemShm(args.shm_name, False, "DetectionDaemon")
    camera = shm.camera()
    robot = shm.pose()
    track_buffer = shm.track()
    state = shm.state()
    detector = Detector(
        model_path=args.model, conf_threshold=args.confidence, device=args.device
    )
    tracker = InstanceTracker(args.track_threshold, args.track_buffer)
    continuity = PoseContinuity(args.track_buffer)
    run_detection(camera, robot, state, track_buffer, detector, tracker, continuity, lambda: running, args.track_buffer)


def run_detection(camera, robot, state, track_buffer, detector, tracker, continuity, running, max_missing_frames):
    last_sequence = 0
    selection = TrackSelection(max_missing_frames)
    while running():
        frame = camera.wait_next(last_sequence, timeout_ms=30)
        if frame is not None and running():
            last_sequence = frame.sequence_id
            detections = detector.detect(frame.color)
            objects = tracker.update(detections)
            track_buffer.write_segmentation(
                frame.sequence_id, frame.timestamp_depth,
                np.asarray([obj.tracker_id for obj in objects], dtype=np.int64),
                np.asarray([obj.score for obj in objects], dtype=np.float32),
                np.asarray([obj.bbox for obj in objects], dtype=np.float32).reshape(-1, 4),
                np.asarray([obj.mask for obj in objects], dtype=np.uint8).reshape(-1, 530, 848),
                np.asarray([obj.occluded for obj in objects], dtype=np.uint8),
            )
            clouds = []
            robot_sample = robot.read_at(frame.timestamp_depth)
            if robot_sample is not None:
                clouds = object_poses(
                    frame.depth, objects, base_from_flange(robot_sample.pose)
                )
            clouds = continuity.update(clouds)
            robot_state = state.read()
            selected_id = selection.update(objects, clouds, robot_state)
            enabled = robot_state in (0, 2, 3, 4)
            write_track(track_buffer, frame, clouds, selected_id, enabled)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"[DetectionDaemon] Error: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
