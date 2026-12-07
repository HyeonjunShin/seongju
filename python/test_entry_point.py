import system_shm_py
import subprocess
import atexit
import signal
import os
import time
import cv2
import numpy as np
from pathlib import Path

SHM_NAME = "system_shm"
# CAMERA_BIN = "build/cpp/module_camera/camera"
# ROBOT_BIN = "build/cpp/module_robot/robot"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CAMERA_BIN = str(PROJECT_ROOT / "build/cpp/module_camera/camera")
ROBOT_BIN = str(PROJECT_ROOT / "build/cpp/module_pose/robot")

PRESET_PATH = "resources/gemini355_settings.json"
ROBOT_STALE_MS = 20.0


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


def colorize_depth(depth_img: np.ndarray, max_dist_mm: int = 3000) -> np.ndarray:
    """16비트 Depth 이미지를 시각화용 컬러맵(BGR)으로 변환"""
    # 최대 거리(기본 3m) 기준으로 클리핑 후 0~255(uint8)로 스케일링
    depth_clipped = np.clip(depth_img, 0, max_dist_mm)
    depth_8u = (depth_clipped / max_dist_mm * 255).astype(np.uint8)
    depth_colored = cv2.applyColorMap(depth_8u, cv2.COLORMAP_JET)

    # 측정 불가 영역(0값)은 검은색으로 마스킹
    depth_colored[depth_img == 0] = [0, 0, 0]
    return depth_colored


def robot_panel(width: int, data, now_us: int) -> np.ndarray:
    """Latest recorded TCP state; age is PC record age, not network latency."""
    panel = np.zeros((190, width, 3), dtype=np.uint8)
    if data is None:
        lines = ["Robot TCP: WAITING FOR UDP (port 9000)", "No valid pose received yet"]
        color = (0, 200, 255)
    else:
        age_ms = (now_us - data.timestamp_us) / 1000.0
        status = (
            "CLOCK ERROR"
            if age_ms < 0
            else ("STALE" if age_ms > ROBOT_STALE_MS else "LIVE")
        )
        color = (0, 220, 0) if status == "LIVE" else (0, 100, 255)
        p = data.pose
        lines = [
            f"Robot TCP: {status} | Seq: {data.sequence_id} | Record age: {age_ms:.1f} ms",
            f"Position [mm]    X: {p.x:+.3f}    Y: {p.y:+.3f}    Z: {p.z:+.3f}",
            f"RPY [deg]    Roll: {p.a:+.3f}    Pitch: {p.b:+.3f}    Yaw: {p.c:+.3f}",
            f"PC timestamp: {data.timestamp_us} us | Stale threshold: {ROBOT_STALE_MS:g} ms",
        ]
        # Tool axes in the robot base frame, orthographically projected for display.
        roll, pitch, yaw = np.deg2rad([p.a, p.b, p.c])
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rotation = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )
        projection = np.array([[0.707, -0.707, 0], [0.408, 0.408, -0.816]])
        origin = np.array([width - 120, 105])
        for axis, label, axis_color in zip(
            rotation.T, "XYZ", [(0, 0, 255), (0, 255, 0), (255, 150, 0)]
        ):
            tip = tuple(np.rint(origin + 60 * (projection @ axis)).astype(int))
            cv2.arrowedLine(panel, tuple(origin), tip, axis_color, 2, tipLength=0.15)
            cv2.putText(panel, label, tip, cv2.FONT_HERSHEY_SIMPLEX, 0.5, axis_color, 1)
    for i, line in enumerate(lines):
        cv2.putText(
            panel,
            line,
            (20, 32 + i * 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            1,
            cv2.LINE_AA,
        )
    return panel


def main():
    shm = system_shm_py.SystemShm(SHM_NAME, True, "Supervisor")
    cam_proc = launch_camera_process(SHM_NAME, PRESET_PATH)
    robot_proc = launch_robot_process(SHM_NAME)
    cam_buf = shm.camera()
    robot_buf = shm.robot()
    combined = np.zeros((530, 1696, 3), dtype=np.uint8)
    cv2.putText(
        combined,
        "Waiting for camera...",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 200, 255),
        2,
    )
    last_seq = 0
    prev_time = time.monotonic()

    print("[Visualizer] Starting stream... Press 'q' or ESC on the window to exit.")

    try:
        while True:
            if cam_proc.poll() is not None:
                raise RuntimeError("Camera process terminated unexpectedly!")

            if robot_proc.poll() is not None:
                raise RuntimeError("Robot process terminated unexpectedly!")

            # 짧게 대기해 카메라가 없어도 로봇 상태와 GUI를 갱신
            camera_data = cam_buf.wait_next(last_seq, timeout_ms=30)
            if camera_data is not None:
                last_seq = camera_data.sequence_id
                color_rgb = camera_data.color  # (H, W, 3), uint8, RGB
                depth_u16 = camera_data.depth  # (H, W), uint16

                # 1. FPS 계산
                curr_time = time.monotonic()
                fps = 1.0 / max(curr_time - prev_time, 1e-6)
                prev_time = curr_time

                # 2. Color 이미지 변환 (OpenCV 출력용 RGB -> BGR)
                color_bgr = cv2.cvtColor(color_rgb, cv2.COLOR_RGB2BGR)

                # 3. Depth 이미지 컬러맵 변환
                depth_bgr = colorize_depth(depth_u16, max_dist_mm=2000)  # 2m 이내 강조

                # 4. 이미지 나란히 합치기 및 상태 정보 텍스트 표시
                # (해상도가 크다면 보기 편하게 절반 크기로 리사이즈 가능)
                combined = np.hstack((color_bgr, depth_bgr))

                # 화면 중앙 픽셀의 실제 Depth 값(mm) 추출
                h, w = depth_u16.shape
                center_depth = depth_u16[h // 2, w // 2]

                info_text = f"Seq: {last_seq} | FPS: {fps:.1f} | Center Depth: {center_depth} mm"
                cv2.putText(
                    combined,
                    info_text,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
                # 중앙점 십자가 표시
                cv2.drawMarker(
                    combined, (w // 2, h // 2), (0, 255, 0), cv2.MARKER_CROSS, 20, 2
                )
                cv2.drawMarker(
                    combined,
                    (w + w // 2, h // 2),
                    (255, 255, 255),
                    cv2.MARKER_CROSS,
                    20,
                    2,
                )

            # Refresh robot state even while the camera is starting or has no new frames.
            panel = robot_panel(
                combined.shape[1], robot_buf.read(), time.time_ns() // 1000
            )
            cv2.imshow(
                "Shared Memory: Camera + Robot TCP", np.vstack((combined, panel))
            )

            # 'q' 또는 ESC 키를 누르면 안전하게 종료
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                print("[Visualizer] Exit requested by user.")
                break

    except KeyboardInterrupt:
        print("\n[Visualizer] Interrupted by Ctrl+C.")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
