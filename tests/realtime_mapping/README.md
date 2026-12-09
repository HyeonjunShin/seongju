# Static RGB occupancy mapping test

독립 consumer: segmentation 결과의 sequence ID로 RGB-D를 찾고 depth 시각에 보간된 robot pose를 읽는다. 조회에 실패하면 프레임을 버린다. 모든 공유 메모리 instance mask를 동적 영역으로 취급하며 dilation 경계는 갱신하지 않는다. 검출/추적되지 않은 객체는 정적 맵에 들어갈 수 있다.

Python binding에 `read_sequence`가 필요하다. 재빌드한 binding 경로를 지정한다. NumPy와 OpenCV가 필요하다. 기본 CUDA 모드는 CUDA를 지원하는 PyTorch도 필요하며 기존 환경에 자동 설치하지 않는다. CPU 모드는 `--backend cpu`를 사용한다.

```bash
python tests/realtime_mapping/main.py --binding-dir build/cpp/module_shared_memory
```

브라우저에서 `http://127.0.0.1:8765`를 연다. 맵 데이터 요청은 각 응답 처리 후 100 ms 간격으로 반복된다. `--port`로 포트를 변경할 수 있다. 서버는 로컬에서만 접근 가능하다. 드래그로 회전하고 마우스 휠로 확대·축소한다. BASE는 고정 로봇 좌표계이며 CAMERA는 최근 매핑 프레임의 depth 시각에 대응하는 카메라 pose다. pose가 2초 이상 갱신되지 않으면 CAMERA 축이 사라진다. 버튼으로 시점 초기화, 맵 초기화, `output/` NPZ 저장을 할 수 있다. 터미널에서 Ctrl+C로 종료한다.

실행 시 카메라, robot, segmentation producer가 실행 중이어야 한다. 카메라 깊이 범위는 0.4~0.8 m이며 `--max-depth`로 상한을 변경한다. RGB와 camera calibration 및 flange 변환은 기존 `object_pose.py`를 사용한다. 848×530 영상이 해당 왜곡 보정 모델과 calibration에 일치한다는 가정은 실제 장비에서 확인해야 한다.

복셀 크기는 10 mm, Z 범위는 -0.300~0.100 m, 배열 크기는 (40, 201, 120)이다. 표면 허용 오차는 5 mm이다. 기본 CUDA 모드는 PyTorch로 계산하며 segmentation GPU와 자원을 공유한다. 성능과 segmentation 지연을 함께 확인해야 한다. 현재 버전에는 불러오기, PLY 내보내기, 동적 렌더링, pause가 없다. 브라우저는 간단한 투영을 사용하므로 깊이에 따른 가림을 표현하지 않는다. 장시간 60 FPS 처리나 로봇 안전 용도로 검증되지 않았다.

```bash
PYTHONDONTWRITEBYTECODE=1 python tests/realtime_mapping/test_mapping.py
PYTHONDONTWRITEBYTECODE=1 python tests/realtime_mapping/test_web.py
PYTHONDONTWRITEBYTECODE=1 python tests/realtime_mapping/test_gpu.py
```
