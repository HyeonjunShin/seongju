"""StateBuffer Python 바인딩 및 실제 공유 메모리 테스트 (Linux).

저장소 루트에서 실행:
    .venv/bin/python test/test_state_buffer.py

설치본 대신 CMake 빌드 결과를 테스트하려면:
    cmake --build build --target system_shm_py
    PYTHONPATH=build/cpp/module_shared_memory .venv/bin/python -S test/test_state_buffer.py
"""

import ctypes
import errno
import gc
import subprocess
import sys
import unittest
import uuid

import system_shm_py


class StateBufferTest(unittest.TestCase):
    def setUp(self):
        # 실제 실행 중인 system_shm과 충돌하지 않는 전용 이름을 사용한다.
        self.name = f"seongju_state_test_{uuid.uuid4().hex}"
        self.addCleanup(self.remove_shared_memory)
        self.owner = system_shm_py.SystemShm(self.name, True, "StateTestOwner")

    def tearDown(self):
        self.owner = None
        gc.collect()

    def remove_shared_memory(self):
        # SystemShm 소멸자는 unlink하지 않으므로 테스트에서 직접 정리한다.
        libc = ctypes.CDLL(None, use_errno=True)
        libc.shm_unlink.argtypes = [ctypes.c_char_p]
        libc.shm_unlink.restype = ctypes.c_int
        if libc.shm_unlink(f"/{self.name}".encode()) != 0:
            error = ctypes.get_errno()
            if error != errno.ENOENT:
                raise OSError(error, "테스트 공유 메모리 정리 실패")

    def test_initial_state_is_idle(self):
        self.assertEqual(self.owner.state().read(), 0)

    def test_consumer_process_reads_latest_without_consuming_it(self):
        state = self.owner.state()
        for value in (2, 3, 4, 5):
            state.write(state=value)

        # 별도 프로세스가 동일한 확장 모듈과 공유 메모리를 연다.
        consumer = """
import importlib.util
import sys
spec = importlib.util.spec_from_file_location('system_shm_py', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
shm = module.SystemShm(sys.argv[2], False, 'StateTestConsumer', 1000)
state = shm.state()
first, second = state.read(), state.read()
if (first, second) != (5, 5):
    raise AssertionError(f'Expected latest state twice: (5, 5), got {(first, second)}')
"""
        result = subprocess.run(
            [sys.executable, "-c", consumer, system_shm_py.__file__, self.name],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(state.read(), 5)

    def test_named_robot_states_and_scanning(self):
        state = self.owner.state()
        state.write(system_shm_py.RobotState.Scanning)
        self.assertEqual(state.read(), 6)
        self.assertEqual(state.read_enum(), system_shm_py.RobotState.Scanning)
        state.write(system_shm_py.RobotState.Idle)
        self.assertEqual(state.read(), 0)
        with self.assertRaises(ValueError):
            state.write(1)
        self.assertEqual(state.read(), 0)

    def test_buffer_keeps_mapping_alive(self):
        state = self.owner.state()
        state.write(3)
        self.owner = None
        gc.collect()
        self.assertEqual(state.read(), 3)


if __name__ == "__main__":
    print(f"Testing module: {system_shm_py.__file__}", flush=True)
    unittest.main(verbosity=2)
