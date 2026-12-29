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

개발 우선순위는 [계획](docs/plan.md)에, 실제 로봇으로 확인한 결과는 [실기 기록](docs/field_test.md)에 있습니다.

## 환경

- 로봇: 두산 M0609, 2지 그리퍼
- 센서: RealSense D435i(Eye-in-Hand), 마이크
- 소프트웨어: Ubuntu 24.04, ROS 2 Jazzy, Python

[작업 환경](docs/overview.md#작업-환경)과 [설치·통신 설정](docs/setup.md)을 참고하세요.

## 빌드

저장소 루트가 ROS 2 워크스페이스이고, 패키지는 `src/`에 기능별로 둡니다. 패키지 간 연결은 [구조 문서](docs/architecture.md)에 있습니다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

터미널에서 그리퍼를 여닫는 명령(`gripopen`, `gripclose`, `grip 50`)은 [그리퍼 문서](docs/gripper.md)에, 바닥에 누운 공구를 집는 `tool_pick`은 [집기 문서](docs/tool_pick.md)에 있습니다.

사용자 화면과 관리자(티치펜던트) 화면은 [화면 문서](docs/ui.md)에 있습니다.

책상과 걸이판의 위치, 걸이판 구멍 400개의 로봇 좌표는 [작업장 맵](docs/scene/README.md)에 있습니다.

## 기획 문서

| 문서 | 내용 |
|---|---|
| [기능](docs/features.md) | 시나리오 8가지, 시연 흐름, 사용 기술, 평가 |
| [공구](docs/tools.md) | 공구 목록과 배치, 잡는 방법, 저장할 정보, 준비물 |
| [진행 계획](docs/schedule.md) | 시나리오 묶음별 역할, 구현 순서 |
| [개요와 공통 정보](docs/overview.md) | 작업 환경, BRD, 위험, 팀에서 정할 것 |

## 협업

- `main`에 직접 push하지 않고 브랜치에서 PR로 합칩니다.
- 브랜치를 불필요하게 만들지 않습니다. 한 사람이 한 브랜치에서 이어서 작업하고, 작은 기능이나 수정마다 새로 만들지 않습니다. 합친 브랜치는 지웁니다.
- 패키지 이름은 `gt_`로 시작합니다. (예: `gt_vision`)
- 커밋 형식: `feat(vision): 공구 인식 추가`
- 패키지 간 인터페이스(msg·srv·action, 좌표계, 단위)는 팀에 알리고 바꿉니다.
- API 키, 모델 가중치, rosbag은 커밋하지 않습니다.
- 개발 과정과 트러블슈팅은 `docs/devlog/이니셜-YYYY-MM-DD.md`에 남깁니다. ([양식](docs/devlog/TEMPLATE.md))
