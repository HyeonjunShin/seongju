# 공유 메모리 연동 가이드

UI 및 로봇 제어 개발자가 Python에서 현재 코드의 공유 데이터를 읽고 쓰기 위한 안내입니다. 기준 구현은 `cpp/module_shared_memory/`와 `python/module_mapping/`입니다. 공유 메모리 이름은 실행 중인 supervisor의 설정을 따르며, 현재 `MAIN.py`의 기본값은 **`system_shm`**입니다.

## 1. 시작과 연결

`MAIN.py`가 owner로 공유 메모리를 생성하고 카메라, 로봇 pose, 검출, 매핑 프로세스를 실행합니다. UI와 제어 프로그램은 **owner가 아닌 클라이언트**로 접속해야 합니다.

```python
import system_shm_py

shm = system_shm_py.SystemShm('system_shm', False, 'MyUI', 5000)
```

마지막 인자는 연결 대기 시간(ms)입니다. owner로 새로 열면 기존 공유 메모리 이름이 제거되고 새 영역이 생성됩니다. 기존 프로세스는 이전 영역을 계속 참조할 수 있으므로 일반 클라이언트는 `True`를 사용하지 마세요. 버퍼 객체와 NumPy 데이터를 사용하는 동안 `shm`을 살아 있게 유지하세요.

### 빌드와 ABI

모든 프로세스가 **동일한 버전의 구조체와 바인딩**을 사용해야 합니다. 구조체가 변경되면 관련 실행 파일과 Python 모듈을 모두 다시 빌드하고, 기존 공유 메모리 사용자 전원을 종료한 다음 supervisor부터 다시 시작하세요. 크기가 다르면 `Shared memory size mismatch`가 발생할 수 있습니다. 크기가 같더라도 구조가 다르면 호환을 보장하지 않습니다.

```bash
.venv/bin/python -m pip install --no-build-isolation .
```

위 명령은 해당 가상환경의 Python 바인딩을 빌드·설치합니다. 관련 프로그램의 재빌드는 시스템 관리자와 조율하세요. 생성된 바이너리와 사용하는 가상환경이 실제 실행 환경과 같은지 확인하세요. 공유 메모리는 영구 저장소가 아닙니다.

## 2. 버퍼 목록

| Python 접근 | 데이터 | 일반적인 작성자 | 일반적인 독자 |
|---|---|---|---|
| `shm.camera()` | RGB, depth, 프레임 시각 | 카메라 | 검출, 매핑, UI |
| `shm.pose()` | 로봇 TCP pose 및 관절각 이력 | 로봇 수신 프로세스 | 검출, 매핑, UI |
| `shm.state()` | 로봇 동작 상태 | 로봇 제어 측 | UI, 검출 |
| `shm.track()` | 프레임별 segmentation과 선택된 detection pose | 검출 | 매핑, UI, 기존 제어 경로 |
| `shm.map()` | 정적 점유 복셀 | 매핑 | UI, 제어 |
| `shm.picking_cells()` | 사용자가 설정한 피킹 구역 | UI | 매핑, 제어 |
| `shm.objects()` | 동적 객체 목록, TF, 복셀 | 매핑 | UI, 제어 |
| `shm.mapping_control()` | 매핑 모드, 명령, picking 완료 ID 큐 | UI·제어 / 매핑 | 매핑 / UI |
| `shm.map_view()` | 뷰어용 포인트·요약·카메라 TF | 매핑 | UI |
| `shm.test()` | 테스트용 정수 타임스탬프 | 테스트 | 테스트 |

각 버퍼는 내부 mutex로 보호되며 각 `read`는 해당 버퍼의 스냅샷입니다. **서로 다른 버퍼를 연속해서 읽는 것은 원자적이지 않습니다.** `sequence_id`, 이미지 시각과 유효성을 확인해 데이터를 맞추세요. 여러 프로세스가 같은 버퍼에 쓰면 마지막 쓰기가 이전 내용을 덮을 수 있습니다. 쓰기 역할은 통합 전에 개발자 간 합의해야 합니다.

## 3. 시간과 좌표

| 값 | 단위·기준 |
|---|---|
| 이미지와 매핑 `timestamp_image`, camera 시각 | 마이크로초(us), 카메라 global timestamp. 이미지의 depth 시각이 주로 사용됨 |
| 로봇 `PoseData.timestamp_us` | PC 수신 시각, us |
| 로봇 `source_timestamp_ns` | 로봇 패킷의 원본 시각, ns. PC 시각과 동일하다고 가정하지 않음 |
| `ObjectPose.timestamp_detected` | 검출 결과 기록 시 PC 시각, us |
| `map_view.timestamp_us` | 뷰 데이터 발행 시 PC 시각, us. 이미지 촬영 시각과 다름 |
| TCP `x`, `y`, `z` | mm |
| TCP `a`, `b`, `c` | 도(degree), roll·pitch·yaw. 회전 순서 `Rz(c) Ry(b) Rx(a)` |
| 관절 `angle_1`~`angle_6` | 도, 연속 각도 |
| 맵·피킹 셀·동적 객체 TF 평행이동 | robot base 기준 m |
| 카메라 depth | `uint16`, 현재 매핑은 raw 값을 mm로 취급하여 `× 0.001`로 m 변환. 0은 무효 |

현재 로봇 TCP가 flange와 일치한다고 가정합니다. 실제 장비 설정 및 카메라 timestamp와 PC 시계 동기화 상태를 확인해야 합니다. `pose().read_at(depth_timestamp_us)`는 전후 샘플로 pose를 보간하며 범위 밖은 `None`입니다. `read_nearest()`는 보간하지 않고 가장 가까운 원본 샘플을 반환하며 범위 밖에서도 끝 샘플을 반환할 수 있습니다. 따라서 근접 샘플의 시간 차이를 직접 확인해야 합니다.

**주의:** `cpp/common/constant.hpp` 안의 `ShmConfigs::FrameData`, `ShmConfigs::PoseData`, `ShmConfigs::TrackedObject` 선언은 현재 `SystemData`가 사용하는 버퍼 구조체가 아닙니다. 이 선언의 depth 형식, 회전 표현, velocity를 현재 공유 버퍼 API로 가정하면 안 됩니다. 현재 `shm.pose()`에는 속도 필드가 없습니다.

## 4. 카메라와 로봇 상태

```python
frame = shm.camera().read()  # 아직 프레임이 없으면 sequence_id == 0
if frame.sequence_id:
    rgb = frame.color          # uint8 [530, 848, 3], RGB
    depth_mm = frame.depth     # uint16 [530, 848]
    pose = shm.pose().read_at(frame.timestamp_depth)
    if pose is not None:
        print(frame.sequence_id, pose.pose.x, pose.joint.angle_1)

next_frame = shm.camera().wait_next(frame.sequence_id, timeout_ms=1000)
# 새 프레임이 없으면 None
```

`read_sequence(id)`는 카메라의 4개 슬롯에 해당 프레임이 남아 있을 때만 반환합니다. `read_history()`는 최대 100개 pose 샘플을 수신 순서로 반환하며 시각 순서가 보장되지는 않습니다. 서로 다른 시각의 최신 camera와 최신 pose를 무조건 결합하지 마세요.

`shm.state().read()`는 정수, `read_enum()`은 `system_shm_py.RobotState`를 반환합니다. `write(enum)` 또는 `write(int)`를 사용할 수 있습니다.

| RobotState | 값 | 의미 |
|---|---:|---|
| `Idle` | 0 | 대기 |
| `Servoing` | 2 | 서보 동작 |
| `Picking` | 3 | 피킹 |
| `Placing` | 4 | 플레이싱 |
| `Error` | 5 | 오류 |
| `Scanning` | 6 | 스캔 |

상태 값은 실제 동작의 성공 여부나 속도를 보증하지 않습니다. 제어 프로세스가 상태를 기록해야 합니다.

## 5. 검출 버퍼: `shm.track()`

`read_segmentation()`은 다음 키를 가진 dict입니다. 최대 객체 수는 한 프레임당 100개입니다.

| 키 | 형식 | 의미 |
|---|---|---|
| `sequence_id`, `timestamp_image` | int | 원본 camera sequence와 depth 시각(us) |
| `tracker_ids` | int64 `[N]` | detection tracker ID |
| `scores` | float32 `[N]` | 모델 점수 |
| `bboxes` | float32 `[N,4]` | 원본 RGB 이미지 픽셀의 `[x1,y1,x2,y2]` |
| `masks` | uint8 `[N,530,848]` | 객체 마스크. 0이 아닌 값이 객체 |
| `occluded` | uint8 `[N]` | 검출 파이프라인의 가림·화면 경계 잘림 판정 |

`shm.track().read()`는 `ObjectPose` 하나를 반환합니다. `valid`, `sequence_id`, `timestamp_image`, `timestamp_detected`, `tracker_id`, `pose`(4×4)를 포함하며, 선택된 detection 객체의 base 기준 변환입니다. `valid == False`이면 TF를 사용하지 마세요. 이 결과와 동적 맵 객체는 별도 경로입니다. **`tracker_id`와 `shm.objects()`의 `object_id`를 같은 ID로 취급하면 안 됩니다.**

검출의 flange-to-camera 행렬은 `python/module_detection/object_pose.py`, 매핑의 행렬은 `python/module_mapping/main.py`에 별도로 정의되어 있고 현재 값도 다릅니다. 두 경로의 TF를 서로 교환하기 전에 캘리브레이션을 확인하세요.

## 6. 정적 맵: `shm.map()`

```python
map_data = shm.map().read()
voxels = map_data.voxels  # uint8 [Z, Y, X] = [100, 300, 150]
occupied = voxels == 2
```

`MapData`는 `sequence_id`, `timestamp_image`, `voxels`를 가집니다. 셀 값은 `0=Unknown`, `1=Free`, `2=Occupied`입니다. 맵의 범위와 원점은 **robot base 기준 XYZ 미터 좌표**입니다.

- 최소 `(0.0, -1.5, -0.6)`, 최대 `(1.5, 1.5, 0.4)` m, 해상도 `0.01` m
- 배열 접근 순서는 `[z, y, x]`; 객체 복셀 인덱스는 `(x, y, z)` 순서
- 복셀 중심: `origin + (index + 0.5) × 0.01` m. 최대값은 상한 경계입니다.
- 정적 맵과 동적 객체는 별도 버퍼입니다. `shm.map()`에 동적 객체가 자동으로 합쳐지지 않습니다.

## 7. 피킹 셀: `shm.picking_cells()`

```python
cells = shm.picking_cells().read()
# {'revision': int, 'regions': [{'id': int, 'polygon_xyz_m': [(x, y, z), ...]}]}
shm.picking_cells().write([
    {'id': 1, 'polygon_xyz_m': [[0.4, 0.0, -0.3], [0.6, 0.0, -0.3], [0.5, 0.2, -0.3]]}
])
```

최대 3개 셀, 셀당 꼭짓점 3~20개, 양의 고유 ID와 유한한 XYZ 좌표를 사용합니다. `write()`는 **전체 목록을 교체**하며 성공 시 `revision`이 증가합니다. 다른 작성자의 변경을 덮어쓰지 않도록 UI 간 쓰기 조정이 필요합니다. 현재 매핑의 셀 할당은 **중심의 XY 다각형 포함 여부**만 사용하며 Z 높이나 층은 구분하지 않습니다. 여러 셀에 동시에 속하거나 어느 셀에도 속하지 않으면 미지정입니다.

공유 메모리에만 쓴 셀은 재시작 후 보존되지 않습니다. 현재 테스트 뷰어의 저장 동작은 `resources/picking_cell_regions.json`도 기록하며, 매핑은 공유 메모리가 비어 있으면 해당 파일을 읽습니다. UI가 버퍼에 직접 쓰는 것만으로 파일이 자동 저장되지는 않습니다.

## 8. 동적 객체: `shm.objects()`

```python
snapshot = shm.objects().read()
print(snapshot['sequence_id'], snapshot['timestamp_image'])
for obj in snapshot['objects']:
    print(obj['object_id'], obj['picking_cell_id'], obj['pose'][:3, 3],
          obj['observed'], obj['pose_updated'], obj['confidence'],
          len(obj['voxel_coordinates']))
```

스냅샷은 `sequence_id`, `timestamp_image`, `objects`를 포함합니다. 객체는 최대 100개, 객체당 최대 8192복셀입니다.

| 객체 필드 | 의미 |
|---|---|
| `object_id` | 동적 매핑 ID. 0은 사용하지 않음. 재시작·리셋 또는 모드 전환 후 재사용될 수 있음 |
| `picking_cell_id` | 구역 ID 또는 `None` |
| `pose` | robot base에서 객체로의 4×4 행렬. 평행이동은 m |
| `rotation_valid` | 회전 사용 가능 여부. False인 pose의 회전은 임시 단위행렬 |
| `observed` | 현재 처리 결과에 객체가 연결됨. 부분 검출도 포함; 이동 중 맵을 유지하면 False |
| `in_view` | 저장 복셀 중 하나 이상이 유효 depth로 확인 가능한지. 화면에 투영된다는 뜻과 다름 |
| `pose_updated` | 해당 처리 결과에서 TF를 실제 갱신했는지 |
| `last_seen_timestamp_image` | 마지막 TF 갱신에 사용된 이미지 시각(us). 단순 검출 시각이 아님 |
| `confidence` | 내부 복셀 증거 점수에서 계산한 0~1 값. 보정된 존재 확률이나 TF 정확도 확률이 아님 |
| `voxel_coordinates` | `(x,y,z)` 정수 인덱스 목록. static map과 원점·해상도 동일 |
| `voxel_colors_rgb` | 각 복셀의 `(R,G,B)` uint8 목록. 좌표 목록과 순서 동일 |

객체의 Z축은 robot base Z축과 같고 Y축은 XY 평면에서 계산한 PCA 장축, X축은 `Y × Z`입니다. 장축은 180도 방향 모호성이 있고 형태가 비슷한 양방향일 수 있습니다. 검출·depth 품질 및 부분 관측에 따라 TF가 흔들리거나 부정확할 수 있습니다.

매핑은 카메라 이동 중 마지막 객체 정보를 유지하고, 정지 판정 시 현재 관측을 반영합니다. 기본적으로 확인 복셀이 100개 미만인 객체는 공개 목록에 표시되지 않지만 내부 추적이 남을 수 있습니다. 시야 밖·depth 무효 영역은 삭제 증거가 아닙니다. 결과 시각이 오래됐거나 매핑이 멈춘 경우 이전 값이 계속 보일 수 있으므로 `timestamp_image`의 최신성과 프로세스 상태를 확인하세요.

### Picking 후보와 완료 통지

`python/module_mapping/picking_candidates.py`의 `select_picking_candidates(snapshot)`는 셀·회전·최소 복셀 수 및 스냅샷 최신성을 확인한 뒤 기억 중인 객체도 포함하여 신뢰도 내림차순으로 반환합니다. 기본 스냅샷 허용 지연은 500ms입니다. 이 조건은 **마지막 TF가 현재 정확하다거나 물체가 여전히 그곳에 있다는 보증이 아닙니다.** 카메라가 보지 않는 동안 물체가 이동했을 수 있으므로 로봇 시스템에서 집기 전 재확인 절차를 마련하세요.

```python
from picking_candidates import select_picking_candidates  # python/module_mapping을 import 경로에 추가

candidates = select_picking_candidates(shm.objects().read())
if candidates:
    object_id = candidates[0]['object_id']
    target_tf = candidates[0]['pose']
    # 로봇이 실제로 집는 동작을 수행하고 성공을 확인한 다음에만:
    shm.mapping_control().push_picked_object(object_id)
```

완료 큐는 최대 100개이며 Dynamic 모드에서만 양의 ID를 받을 수 있습니다. 큐가 가득 차거나 모드가 맞지 않으면 예외가 발생합니다. 매핑은 큐를 소비해 해당 추적 객체를 삭제합니다. 모드가 바뀌면 대기 중인 완료 ID가 삭제되며, 맵 초기화 시에도 대기 ID를 비웁니다. ID는 세션 간 재사용되므로 이전 세션의 지연된 완료 신호를 보내면 다른 객체가 삭제될 수 있습니다. **현재 로봇 제어 코드에는 완료 통지 호출이 연결되어 있지 않습니다.** 성공 판정과 연결은 제어 개발자가 구현해야 합니다.

## 9. 매핑 모드와 명령

```python
control = shm.mapping_control()
control.write(system_shm_py.MappingMode.Dynamic)
print(control.read())       # 1
print(control.read_enum())  # MappingMode.Dynamic
control.push_command(1)     # 맵 초기화 요청
```

| `MappingMode` | 값 | 동작 |
|---|---:|---|
| `Static` | 0 | 정적 맵 스캔 |
| `Dynamic` | 1 | 동적 객체 매핑 |
| `Idle` | 2 | 매핑 중지 |

`push_command()`는 `1=초기화`, `2=저장`, `3=STL 내보내기`이며 큐 용량은 16개입니다. Idle에서는 명령 추가가 거부됩니다. STL은 정적 모드에서만 처리됩니다. `pop_command()`와 `pop_picked_object()`는 **소비 연산**이므로 매핑 외 프로세스가 상태 확인 용도로 호출하면 명령이 사라집니다. 명령은 큐 접수만 나타내며 처리 완료·저장 성공에 대한 별도 확인 응답은 없습니다.

## 10. UI 렌더링용 데이터: `shm.map_view()`

`read_points()`는 15바이트씩 반복하는 바이너리 데이터입니다. 각 점은 little-endian `float32 x,y,z`(base 기준 m)와 `uint8 r,g,b`입니다.

```python
import json
import numpy as np

view = shm.map_view()
raw = view.read_points()
points = np.frombuffer(raw, dtype=np.dtype([
    ('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
    ('r', 'u1'), ('g', 'u1'), ('b', 'u1')
]))
summary = json.loads(view.read_summary() or b'[]')
camera = view.read_pose()  # None 또는 {'transform': 4x4, 'sequence_id': int, 'timestamp_us': int}
```

요약은 객체별 `object_id`, `picking_cell_id`, `center_m`, `rotation`, `observed`, `in_view`, `in_camera_view`, `pose_updated`, `confidence`, `point_start`, `point_count` 등을 담은 UTF-8 JSON 배열입니다. `point_start`와 `point_count`는 해당 객체의 점 범위입니다. `in_camera_view`는 단순 영상 범위 투영이며 유효 depth나 가림 여부를 뜻하지 않습니다.

**Python의 `read_points()`, `read_summary()`, `read_pose()`는 각각 별도로 잠그므로, 따로 호출하는 사이 발행이 일어나면 서로 다른 시점의 데이터가 섞일 수 있습니다.** 원자적인 포인트·요약 스냅샷이 필요한 Python UI에는 별도 원자적 읽기 API가 필요합니다. 현재 뷰어 백엔드의 `/mapping/frame`은 이 두 값을 각각 읽어 결합하므로 원자성을 제공하지 않습니다.

## 11. 확인할 파일

- 공유 구조 및 바인딩: `cpp/module_shared_memory/system_shm.hpp`, `buffer_*.hpp`, `bindings.cpp`
- 크기 및 맵 설정: `cpp/common/constant.hpp`
- 생성 및 실행: `MAIN.py`
- 동적 맵 및 모드 처리: `python/module_mapping/main.py`, `dynamic_mapping.py`
- Python 후보 선택: `python/module_mapping/picking_candidates.py`
- UI 예시: `test/test_viewer.py`, `test/mapping_viewer_backend.py`, `test/mapping_viewer.html`
