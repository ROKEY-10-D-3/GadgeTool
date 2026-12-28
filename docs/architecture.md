# 구조 (초안)

첫 목표인 "공구 하나를 집어서 전달하기" 기준이며, 팀 논의에 따라 바꾼다.

## 흐름

```mermaid
flowchart LR
    voice[gt_voice] -- VoiceCommand --> task[gt_task]
    task -- GetToolPosition --> vision[gt_vision]
    task -- DeliverTool --> control[gt_control]
```

`gt_task`가 명령을 받아 공구 위치를 조회하고, 그 위치를 담아 전달을 요청한다. 명령이 바뀌면 진행 중인 action을 취소한다. 명령별 행동은 [명령 문서](commands.md)에 있다.

## 인터페이스

정의는 `src/gt_interfaces`에 있다.

| 이름 | 종류 | 제공 | 사용 |
|---|---|---|---|
| `VoiceCommand` | msg | `gt_voice` | `gt_task` |
| `GetToolPosition` | srv | `gt_vision` | `gt_task` |
| `DeliverTool` | action | `gt_control` | `gt_task` |

`GetToolPosition`의 이름은 `get_tool_position`, `DeliverTool`은 `deliver_tool`이다.

- **위치와 방향:** `gt_vision`은 카메라 좌표계로 답하고 `gt_control`이 로봇 좌표계로 바꾼다. 찍은 뒤 집으러 가기 전까지 로봇은 움직이지 않는다. z축은 책상으로 내려가는 방향, x축은 손가락이 오므라드는 방향이다.
- **잡았는지:** `holding`은 그리퍼 폭으로 확인한 결과다. `gt_task`는 이 값으로 지금 잡은 공구를 안다.
- **취소:** `gt_control`은 잡은 공구를 내려놓은 뒤에 취소 결과를 보낸다. `gt_task`는 그 결과를 받은 뒤에 다음 일을 시킨다.
- **한 번에 하나:** 하는 일이 있을 때 온 요청은 거절한다.

다른 담당의 노드가 없을 때는 가짜 노드를 켠다. 로봇과 카메라를 쓰지 않는다.

```bash
ros2 run gt_bringup fake_vision
ros2 run gt_bringup fake_control
ros2 param set /fake_control fail grasp    # 집기 실패 흉내. 되돌리려면 fail ""
```

다른 노트북과 주고받는 방법은 [통신 문서](network.md)에 있다. `VoiceCommand`의 토픽 이름은 `voice_command`이다. 명령 하나에 한 번만 발행하며, 나중에 켜진 노드에는 지난 명령을 다시 보내지 않는다.

## 단위와 좌표계

- ROS 인터페이스는 m, rad를 쓴다. 두산 API는 mm, deg를 쓰므로 `gt_control` 안에서 변환한다.
- 위치는 `header.frame_id`로 기준 좌표계를 표시한다.

## 정할 것

- 로봇 기준 좌표계 이름
- 공구 목록과 이름
