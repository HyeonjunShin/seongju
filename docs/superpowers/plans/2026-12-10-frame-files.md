# Frame Files Implementation Plan

**Goal:** 모델별 좌표계를 JSON으로 저장하고 폴더에서 자동 복원한다.
**Architecture:** 기존 frames.js에 파일 형식 검증, viewer.js에 파일 목록과 저장·복원 동작을 추가한다.
**Tech Stack:** 기존 HTML/CSS/JavaScript, File API, Blob 다운로드.
**Spec:** docs/superpowers/specs/2026-12-10-frame-files-design.md

## Constraints
새 의존성 없음. 파일은 브라우저에서 처리. STL과 JSON 전체 검증 전 기존 작업 유지.

## Review Focus
동일 파일명의 다른 하위 폴더, 손상 JSON, 빈 좌표계 저장, 미저장 전환 취소, 비동기 로딩 순서.

## Tasks
- [x] 기존 test.html에 저장·복원·다중 STL·미저장 확인·손상 파일 회귀 시나리오를 추가하고 실패 확인.
- [x] JSON 형식 검증 및 저장·폴더 열기 UI와 모델별 교체를 구현.
- [x] 전체 브라우저 테스트와 화면·diff 확인 후 사용법 문서 갱신.

## Verification
Headless Chrome test.html: PASS. 구현 전 모델별 좌표계 교체 테스트의 실패를 먼저 확인했다.
JSON 형식·수치 검증, 파일 저장 내용, 다중 STL, 하위 폴더 구분, 잘못된 JSON의 원자적 거부, 미저장 전환 취소, 겹치는 로딩 순서를 검증했다.
별도 코드 검토에서 로딩 중 새 편집이 사라지는 문제를 발견했다. 지연 로딩 재현 테스트 RED 확인 후 편집 revision을 이용해 교체 직전에 다시 확인하도록 수정했고 전체 테스트 GREEN.
데스크톱·모바일 화면 렌더링 확인. git diff --check 통과.

## Direct save follow-up
사용자 요청: 다운로드 대신 STL 옆에 직접 저장.
- [x] 폴더 열기를 native directory picker로 연결하고 하위 STL의 실제 부모 디렉터리 핸들을 보관.
- [x] getFileHandle/createWritable/write/close로 JSON 생성 및 덮어쓰기. close 완료 전 미저장 유지.
- [x] 단독 파일은 첫 저장 시 폴더 선택 및 STL 바이트 대조. 다른 동명 모델이면 거부.
- [x] 파일 쓰기 중 모델 교체를 막고 재선택 시 최신 JSON 읽기.
검증: Chrome 실제 시간 브라우저 테스트 PASS. mock directory의 쓰기 오류·동명 다른 STL·지연 close와 OPFS 실제 FileSystemDirectoryHandle의 파일 생성·내용 읽기 확인. 코드 검토가 지적한 잘못된 폴더와 미완료 저장 중 전환 문제를 회귀 테스트로 보완했다. OS의 폴더 권한 선택창 자체는 자동 조작하지 않았다.

## Save error diagnosis follow-up
사용자 환경은 localhost를 VS Code 내장 브라우저에서 열었으며, 폴더 선택 후에도 취소 안내가 표시된다. 내장 브라우저의 OS 권한 전달 문제는 이 실행 환경에서 직접 재현하지 못했다.
확인된 코드 오류: 모든 AbortError를 사용자 취소로 표시했다. MDN상 폴더 권한 거부 및 createWritable 검증 실패도 AbortError일 수 있다.
- [x] 폴더 선택 취소·거부를 구분할 수 없음을 정확히 안내하고 외부 Chrome/Edge 사용 안내.
- [x] 저장 파일 열기·쓰기·close 단계별 오류 이름 및 메시지 표시, 콘솔에 실제 오류 보존.
- [x] AbortError 회귀 테스트 RED 확인 후 수정, 전체 localhost 브라우저 테스트 PASS 및 diff 검사.

## Restore diagnosis follow-up
실제 resources/plastic_box_gripper2.stl과 해당 frames.json을 브라우저의 실제 폴더 핸들로 열어 두 좌표계와 첫 프레임 x=-1 복원을 확인했다. 사용자 환경의 폴더 열기 실패 자체는 재현되지 않았다.
확인된 별도 문제: 재드래그한 File 객체는 기존 WeakMap 키와 달라 이전에 허용한 폴더 정보를 잃는다.
- [x] 알려진 모델과 이름·전체 내용이 같고 폴더 후보가 하나면 확인 후 JSON을 복원한다. 서로 다른 폴더 후보는 추측하지 않는다.
- [x] 추정 읽기 위치와 명시적인 쓰기 위치를 분리해 복사한 동명 STL의 다른 JSON을 덮어쓰지 않도록 보호한다.
- [x] STL·JSON 동시 드래그 및 파일 선택, 읽은 좌표계 개수와 미발견 상태 표시.
- [x] 회귀 테스트 RED→GREEN. 별도 검토에서 확인한 복사본 쓰기 위치 혼동 회귀 테스트 포함. 원래의 폴더 경로가 주어진 파일은 추정 매칭하지 않는다.

## Explicit JSON recovery
사용자 스크린샷의 좌표계 목록이 비어 있으며 자동 복원이 계속 실패한다고 보고했다. 127.0.0.1:8000의 HTML과 viewer.js가 workspace 파일과 일치하는 것을 확인했다. 자동 탐색 실패의 사용자 환경 원인은 아직 확정되지 않았다.
- [x] JSON 직접 불러오기 버튼과 JSON-only 드래그 추가. STL 재열기와 카메라 이동 없이 복원한다.
- [x] 모델명·전체 데이터 검증 후 교체하며 손상·다른 모델·로딩 중 편집·늦은 응답을 보호한다.
- [x] 명시적 복원 회귀 테스트 RED→GREEN 및 별도 코드 검토 통과.
실제 사용자 JSON의 최신 저장 내용으로 8000번 서버를 통한 직접 불러오기와 좌표값 검증 수행.
