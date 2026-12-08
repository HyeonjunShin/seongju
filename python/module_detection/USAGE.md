# 전처리 포함 ONNX 사용 예제

입력: 848×530 uint8 RGB. 실행 환경에는 requirements-cuda.txt의 패키지가 필요합니다.

생산자를 먼저 실행한 뒤, 이 폴더에서 아래 명령을 실행합니다.

```bash
python detector.py --backend onnxruntime --device cuda \
  --model melon_convnext_small_fp16_rgb.onnx \
  --shm-module-dir /home/uon/code/melon_segmentation/shared_memory \
  --shm-name system_shm
```

q 또는 Esc로 종료합니다. 기존 SystemShm의 읽기 전용 소비자로 동작합니다.

저장된 이미지 한 장을 실행하려면:

```bash
python detector.py --device cuda \
  --model melon_convnext_small_fp16_rgb.onnx \
  --image /absolute/path/image.png --output result.jpg
```

직접 호출하는 예제는 example_inference.py를 참고하세요. 모델에는 전처리가 포함되어 있으며 원본 크기 마스크 복원은 runtime_detector.py가 수행합니다.

## 독립 추론 + ByteTrack 프로세스

Supervisor와 카메라 생산자가 실행 중인 상태에서:

```bash
.venv/bin/python detection_module/main.py --shm-name system_shm
# 화면 없이 추론/추적만 실행
.venv/bin/python detection_module/main.py --shm-name system_shm --no-display
```

`main.py`는 설치된 `system_shm_py`로 기존 공유 메모리에 소비자로 접속합니다.
다른 생산자를 실행하지 않으며 새 카메라 프레임만 추론합니다.
프레임별 JSON과 정상 시작/종료 로그는 출력하지 않습니다. 시작 중의
네이티브 라이브러리 로그도 숨기고, 실패 시 예외 메시지는 stderr로 출력합니다.
화면에는 마스크/박스, `ID`, 검출 점수, 가림 판정과 처리 시간이 표시됩니다.
Ctrl+C/SIGTERM 또는 화면의 q/Esc로 종료합니다.

기본 모델은 `melon_convnext_small_fp16_rgb.onnx`, 장치는 CUDA입니다.
`requirements-cuda.txt`의 GPU 의존성 및 `supervision==0.30.9`가 필요합니다.
이 버전의 ByteTrack API를 고정해 사용합니다.

추적용 검출 하한은 0.1, 높은 점수 매칭 경계는 0.8이며 새 트랙에는
ByteTrack 내부 규칙에 따라 약 0.9 이상이 필요합니다. 낮은 점수 검출은
기존 ID 복구에 활용하며 그 자체로 새 ID를 만들지 않습니다.
`--confidence`, `--track-threshold`, `--track-buffer`로 조정할 수 있습니다.
기본 `--track-buffer 30`은 처리 프레임 30개 기준이며 벽시계 1초 보장은 아닙니다.
최신 공유 프레임만 읽으므로 느린 추론 중 건너뛴 카메라 프레임은 포함하지 않습니다.
긴 가림/교차/프레임 간 큰 이동 후에는 ID가 바뀔 수 있으며 실행 재시작 시 초기화됩니다.
결과를 공유 메모리에 쓰지는 않습니다.

## 추적 진단 로그

검출 프로세스는 프로젝트의 `Log/track_YYYYMMDD_HHMMSS.jsonl`을 생성하며,
`--track-log 경로`로 파일을 지정할 수 있습니다. 처리한 프레임마다 촬영 시각,
검출된 모든 후보의 ID·점수·박스·가림 여부·pose 계산 상태와 선택된 ID를 기록합니다.
`sequence_id`와 `previous_sequence_id`의 차이로 추론 전에 건너뛴 카메라 프레임을
확인할 수 있습니다. 공유 메모리는 최신 프레임만 제공하므로 이 프레임들의 검출 결과는
기록할 수 없습니다. 로봇 pose가 없는 프레임과 pose 계산 실패도 각각 표시됩니다.

## 공유 메모리 segmentation 결과

`shm.track().read_segmentation()`은 최신 처리 프레임의 `sequence_id`,
`timestamp_image`(depth 촬영 시각, µs), `tracker_ids`, `scores`, `bboxes`,
`masks`를 반환합니다. 추적 ID가 부여된 객체만 최대 20개 포함합니다.
`bboxes`는 원본 이미지의 xyxy 픽셀 좌표이고, `masks`는 객체별
`uint8[N, 530, 848]` 이진 배열입니다. 객체가 없으면 N은 0입니다.
TrackBuffer의 pose와 segmentation은 각각 별도로 갱신하므로, 함께 사용할 때는
`sequence_id`를 확인해야 합니다. 공유 메모리 구조가 변경되므로 Supervisor와
모든 클라이언트를 종료하고 다시 시작해야 합니다.
