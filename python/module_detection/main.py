"""Independent shared-memory inference consumer; start Supervisor/camera first."""
import argparse
from pathlib import Path
import signal
import sys
import time

import cv2
import system_shm_py

from runtime_detector import Detector, draw_instances
from tracking import InstanceTracker
from object_pose import T_FLANGE_CAMERA, base_from_flange, object_poses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shm-name", default="system_shm")
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).with_name("melon_convnext_small_fp16_rgb.onnx"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--confidence", type=float, default=0.1,
                        help="Minimum score sent to ByteTrack, including recovery detections")
    parser.add_argument("--track-threshold", type=float, default=0.8,
                        help="High-score matching threshold; new IDs require this + 0.1")
    parser.add_argument("--track-buffer", type=int, default=30, help="Lost-track retention in processed frames")
    parser.add_argument("--display", action=argparse.BooleanOptionalAction, default=True, help="Show segmentation masks and object IDs")
    parser.add_argument("--visualize-3d", action=argparse.BooleanOptionalAction, default=True, help="Show base-frame point clouds and object axes")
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
    detector = Detector(model_path=args.model, conf_threshold=args.confidence, device=args.device)
    tracker = InstanceTracker(args.track_threshold, args.track_buffer)
    last_sequence = 0
    window = "Detection: shared memory"
    viewer = None
    if args.visualize_3d:
        from visualize_3d import PointCloudViewer
        viewer = PointCloudViewer()
    try:
        while running:
            frame = camera.wait_next(last_sequence, timeout_ms=30)
            if frame is not None and running:
                started = time.perf_counter()
                last_sequence = frame.sequence_id
                rgb = frame.color  # Already uint8 RGB; do not convert to BGR before inference.
                objects = tracker.update(detector.detect(rgb))
                # Interpolate on the depth capture timestamp; do not use a stale pose.
                clouds = []
                t_base_camera = None
                robot_sample = robot.read_at(frame.timestamp_depth)
                if robot_sample is not None:
                    depth = frame.depth
                    t_base_flange = base_from_flange(robot_sample.pose)
                    t_base_camera = t_base_flange @ T_FLANGE_CAMERA
                    clouds = object_poses(depth, objects, t_base_flange)
                processing_ms = max((time.perf_counter() - started) * 1000, 1e-9)
                if viewer:
                    viewer.update(clouds, t_base_camera, processing_ms)
                if args.display:
                    image = draw_instances(rgb, objects)
                    label = f"Processing: {processing_ms:.1f} ms ({1000 / processing_ms:.1f} FPS)"
                    cv2.putText(image, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(image, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (255, 255, 255), 1, cv2.LINE_AA)
                    cv2.imshow(window, image)
            if viewer:
                if not viewer.is_open():
                    break
            # Pump GUI events even when no frames arrive.
            if (args.display or viewer) and cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        if viewer:
            viewer.close()
        if args.display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Exception as error:
        print(f"[DetectionDaemon] Error: {error}", file=sys.stderr, flush=True)
        sys.exit(1)
