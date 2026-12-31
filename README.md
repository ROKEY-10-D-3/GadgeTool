# 가제툴 (GadgeTool)

> 필요한 공구를, 필요한 순간에.

음성 명령과 RGB-D 비전으로 공구를 정리·전달하고 작업자를 보조하는 협동로봇입니다.
두산 ROKEY 10기 D-3조의 협동2 프로젝트입니다.

## 목표 기능

- 타공보드에 걸린 공구의 인식과 위치 기억
- 임의로 걸어둔 공구 자동 정리
- 겹쳐 걸린 공구를 차례로 옮겨 목표 공구 인출
- 음성 명령으로 공구 탐색·전달, 작업 도중 명령 변경 대응
- 손전등 조명과 물체 고정 보조

개발 우선순위는 [개요](docs/overview.md#범위)에, 실제 로봇으로 확인한 결과는 [실기 기록](docs/field_test.md)에 있습니다.

## 환경

- 로봇: 두산 M0609, 2지 그리퍼
- 센서: RealSense D435i(Eye-in-Hand), 마이크
- 소프트웨어: Ubuntu 24.04, ROS 2 Jazzy, Python

[작업 환경](docs/overview.md#작업-환경)과 [설치·통신 설정](docs/setup.md)을 참고하세요.

## 빌드

저장소 루트가 ROS 2 워크스페이스이고, 패키지는 `src/`에 기능별로 둡니다. 패키지 간 연결은 [개요](docs/overview.md#구조)에 있습니다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## 문서

| 문서 | 내용 |
|---|---|
| [개요](docs/overview.md) | 범위, 작업 환경, 구조, BRD, 위험, 팀에서 정할 것 |
| [기능](docs/features.md) | 시나리오 8가지, 시연 흐름, 사용 기술, 평가 |
| [공구](docs/tools.md) | 공구 정보를 두는 곳, 목록과 배치, 잡는 방법, 보관 방식, 준비물 |
| [실기 확인 목록](docs/field_test.md) | 실제 로봇으로 해 본 것과 남은 것, 시뮬레이션 기록 |
| [개발 환경](docs/setup.md) | 설치, 음성, DB 접속, 로봇 PC에 코드 반영 |
| [통신](docs/network.md) | 노트북 한 대, 두 대로 쓰는 법, 토픽 |
| [화면](docs/ui.md) | 사용자 화면과 관리자(티치펜던트) 화면 |
| [“망치 줘” 단계별 안내](docs/voice-flow.html) | 로컬 브라우저에서 열어 정상 전달, 측정 실패, 취소, DB 변경을 비교하는 설명 화면 |
| [음성 명령](docs/commands.md) | 명령, 작업 상태, 못 알아들었을 때 |
| [공구 자리와 관계 DB](docs/places.md) | 후크 번호, 정한 자리, 걸린 공구, 작업과 공구 |
| [공구 값 DB](docs/tool_db.md) | 공구 등록, 고치기, 지우기(공구함 화면, `bin/gt-tool`), MongoDB |
| [걸기와 빼기](docs/hang.md) | `board_return`, `board_take`, `board_look`, `board_cycle`, 팔 자세 |
| [바닥 공구 집기](docs/tool_pick.md) | `tool_pick`, `tool_tilt`, `tool_balance`, 잡을 점 |
| [그리퍼](docs/gripper.md) | `gripopen`, `gripclose`, `grip 50` |
| [자 고정](docs/ruler_hold.md) | `ruler_task` |
| [허공에 든 자 잡기](docs/ruler_catch.md) | `ruler_catch`(작업 중) |
| [작업장 스캔](docs/scene_scan.md) | `scene_scan`, `overview`, 실시간 3D, 걸이 자리 확인 |
| [공구 인식 모델](docs/tool_model.md) | YOLO 모델, 성능, 공구 자동 촬영 |
| [작업장 맵](docs/scene/README.md) | 책상과 걸이판의 위치, 구멍 400개와 후크의 로봇 좌표 |

## 협업

- `main`에 직접 push하지 않고 브랜치에서 PR로 합칩니다.
- 브랜치를 불필요하게 만들지 않습니다. 한 사람이 한 브랜치에서 이어서 작업하고, 작은 기능이나 수정마다 새로 만들지 않습니다. 합친 브랜치는 지웁니다.
- 패키지 이름은 `gt_`로 시작합니다. (예: `gt_vision`)
- 커밋 형식: `feat(vision): 공구 인식 추가`
- 패키지 간 인터페이스(msg·srv·action, 좌표계, 단위)는 팀에 알리고 바꿉니다.
- API 키, 모델 가중치, rosbag은 커밋하지 않습니다.
- 개발 과정과 트러블슈팅은 `docs/devlog/이니셜-YYYY-MM-DD.md`에 남깁니다. ([양식](docs/devlog/TEMPLATE.md))
