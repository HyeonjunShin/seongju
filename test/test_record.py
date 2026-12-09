"""Record synchronized frames as JSON lines in the Log directory.

Color and 16-bit depth are stored as PNG images alongside the JSONL log.
Depth is in mm, transforms in metres, and timestamps in microseconds.
"""
import argparse
from contextlib import contextmanager
import json
import sys
import termios
import tty
import uuid
import time
from datetime import datetime
from pathlib import Path

import cv2
import system_shm_py

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "python/module_detection"))
from object_pose import RGB_DISTORTION, RGB_K, T_FLANGE_CAMERA, base_from_flange

SHM_NAME = "system_shm"
def save_frame(file, output_dir, frame, robot_pose):
    name = f"{frame.sequence_id:08d}_{uuid.uuid4().hex}.png"
    color_path = Path("color") / name
    depth_path = Path("depth") / name
    (output_dir / color_path.parent).mkdir(exist_ok=True)
    (output_dir / depth_path.parent).mkdir(exist_ok=True)
    if not cv2.imwrite(str(output_dir / color_path), cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Failed to write {color_path}")
    if not cv2.imwrite(str(output_dir / depth_path), frame.depth):
        raise OSError(f"Failed to write {depth_path}")

    record = {"sequence_id": frame.sequence_id,
              "timestamp_color_us": frame.timestamp_color,
              "timestamp_depth_us": frame.timestamp_depth,
              "timestamp_robot_us": robot_pose.timestamp_us,
              "color_path": color_path.as_posix(), "depth_path": depth_path.as_posix(),
              "T_base_flange": base_from_flange(robot_pose.pose).tolist(),
              "intrinsic": RGB_K.tolist(), "distortion": RGB_DISTORTION.tolist(),
              "T_flange_camera": T_FLANGE_CAMERA.tolist()}
    file.write(json.dumps(record, separators=(",", ":")) + "\n")
    file.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shm-name", default=SHM_NAME)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "Log")
    parser.add_argument("--pose-wait", type=float, default=0.2,
                        help="Seconds to wait for a robot sample after each frame (default: 0.2)")
    args = parser.parse_args()
    if args.pose_wait < 0:
        parser.error("--pose-wait must be non-negative")
    args.output.mkdir(parents=True, exist_ok=True)
    output_dir = args.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(exist_ok=False)
    output = output_dir / "record.jsonl"
    print(f"Recording to {output}", flush=True)

    shm = system_shm_py.SystemShm(args.shm_name, False, "Recorder")
    camera, robot = shm.camera(), shm.pose()
    try:
        with terminal_input(), output.open("x", encoding="utf-8") as file:
            record_loop(camera, robot, args.pose_wait, file, output_dir)
    except KeyboardInterrupt:
        print("Recording stopped.", flush=True)


@contextmanager
def terminal_input():
    if not sys.stdin.isatty():
        raise RuntimeError("Run the recorder in a terminal to capture with the space bar.")
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)


def read_key():
    return sys.stdin.read(1)


def record_loop(camera, robot, pose_wait, file, output_dir):
    print("Press space to save a frame; Ctrl+C to stop.", flush=True)
    while True:
        if read_key() != " ":
            continue
        frame = camera.read()
        if not frame.sequence_id:
            print("No camera frame available in shared memory.", flush=True)
            continue
        deadline = time.monotonic() + pose_wait
        pose = robot.read_at(frame.timestamp_depth)
        while pose is None and time.monotonic() < deadline:
            time.sleep(0.005)
            pose = robot.read_at(frame.timestamp_depth)
        if pose is None:
            latest = robot.read()
            robot_time = latest.timestamp_us if latest is not None else "unavailable"
            print(f"Skipping frame {frame.sequence_id}: depth timestamp={frame.timestamp_depth} us, "
                  f"latest robot timestamp={robot_time} us; cannot interpolate pose.", flush=True)
            continue
        save_frame(file, output_dir, frame, pose)
        print(f"Saved frame {frame.sequence_id}.", flush=True)


if __name__ == "__main__":
    main()
