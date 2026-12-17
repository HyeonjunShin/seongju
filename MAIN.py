import system_shm_py
import subprocess
import atexit
import signal
import os
import sys
import time
from pathlib import Path

SHM_NAME = "system_shm"
CAMERA_BIN = "./build/cpp/module_camera/camera"
ROBOT_BIN = "./build/cpp/module_pose/robot"
DETECTION_SCRIPT = "./python/module_detection/main.py"
MAPPING_SCRIPT = "./python/module_mapping/main.py"

PRESET_PATH = "resources/gemini355_settings.json"


def launch_camera_process(shm_name: str, preset_path: str) -> subprocess.Popen:
    if not os.path.exists(CAMERA_BIN):
        raise FileNotFoundError(f"Camera binary not found: {CAMERA_BIN}")

    cmd = [CAMERA_BIN, shm_name, preset_path]
    proc = subprocess.Popen(cmd)

    def cleanup():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    atexit.register(cleanup)
    return proc


def launch_robot_process(shm_name: str) -> subprocess.Popen:
    if not os.path.exists(ROBOT_BIN):
        raise FileNotFoundError(f"Robot binary not found: {ROBOT_BIN}")

    cmd = [ROBOT_BIN, shm_name]
    proc = subprocess.Popen(cmd)

    def cleanup():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    atexit.register(cleanup)
    return proc


def launch_detection_process(shm_name: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            sys.executable,
            str(DETECTION_SCRIPT),
            "--shm-name",
            shm_name,
        ]
    )

    def cleanup():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    atexit.register(cleanup)
    return proc


def launch_mapping_process(shm_name: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [
            sys.executable,
            str(MAPPING_SCRIPT),
            "--shm-name",
            shm_name,
        ]
    )

    def cleanup():
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    atexit.register(cleanup)
    return proc


def main():
    shm = system_shm_py.SystemShm(SHM_NAME, True, "Supervisor")
    cam_proc = launch_camera_process(SHM_NAME, PRESET_PATH)
    robot_proc = launch_robot_process(SHM_NAME)
    detection_proc = launch_detection_process(SHM_NAME)
    mapping_proc = launch_mapping_process(SHM_NAME)

    try:
        while True:
            if cam_proc.poll() is not None:
                raise RuntimeError("Camera process terminated unexpectedly!")
            if robot_proc.poll() is not None:
                raise RuntimeError("Robot process terminated unexpectedly!")
            if detection_proc.poll() is not None:
                raise RuntimeError("Detection process terminated unexpectedly!")
            if mapping_proc.poll() is not None:
                raise RuntimeError("mapping process terminated unexpectedly!")

            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
