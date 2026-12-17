"""Save shared camera frames and the interpolated robot pose for each color timestamp."""

import argparse
import json
import sys
import termios
import time
import tty
from contextlib import contextmanager
from pathlib import Path

import cv2
import system_shm_py


def save_capture(output_dir, frame, pose):
    name = str(frame.timestamp_color)
    color = output_dir / 'color' / f'{name}.png'
    depth = output_dir / 'depth' / f'{name}.png'
    pose_path = output_dir / 'pose' / f'{name}.json'
    for path in (color, depth, pose_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f'Capture already exists: {path}')

    if not cv2.imwrite(str(color), cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Failed to write {color}')
    if not cv2.imwrite(str(depth), frame.depth):
        raise OSError(f'Failed to write {depth}')
    data = {
        'sequence_id': frame.sequence_id,
        'timestamp_color_us': frame.timestamp_color,
        'timestamp_depth_us': frame.timestamp_depth,
        'timestamp_robot_us': pose.timestamp_us,
        'pose': {key: getattr(pose.pose, key) for key in ('x', 'y', 'z', 'a', 'b', 'c')},
        'joint': {f'angle_{i}': getattr(pose.joint, f'angle_{i}') for i in range(1, 7)},
    }
    with pose_path.open('x', encoding='utf-8') as file:
        json.dump(data, file, indent=2)


@contextmanager
def terminal_input():
    if not sys.stdin.isatty():
        raise RuntimeError("Run in a terminal to capture with the space bar.")
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Directory to save captures')
    parser.add_argument('--shm-name', default='system_shm', help='Shared memory name')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    shm = system_shm_py.SystemShm(args.shm_name, False, 'DataCapture')
    camera, robot = shm.camera(), shm.pose()
    print(f'Saving to {args.output}. Press space to capture; Ctrl+C to stop.', flush=True)
    try:
        with terminal_input():
            capture_loop(camera, robot, args.output)
    except KeyboardInterrupt:
        print('\nCapture stopped.', flush=True)


def capture_loop(camera, robot, output):
    while True:
        if sys.stdin.read(1) != ' ':
            continue
        frame = camera.read()
        if not frame.sequence_id:
            print('No camera frame available.', flush=True)
            continue
        deadline = time.monotonic() + 0.2
        pose = robot.read_at(frame.timestamp_color)
        while pose is None and time.monotonic() < deadline:
            time.sleep(0.005)
            pose = robot.read_at(frame.timestamp_color)
        if pose is None:
            print(f'Skipping {frame.timestamp_color}: no interpolated robot pose.', flush=True)
            continue
        try:
            save_capture(output, frame, pose)
        except FileExistsError as error:
            print(error, flush=True)
            continue
        print(f'Saved {frame.timestamp_color}', flush=True)


if __name__ == '__main__':
    main()
