# 구조 (초안)

## 흐름

```mermaid
flowchart LR
    voice[gt_voice] -- voice_command --> task[gt_task]
    ui[gt_ui] -- voice_command --> task
    task -- task_state --> ui
    task --> control[gt_control]
    task <--> db[Neo4j]
    vision[gt_vision] -- tools_seen --> ui
```

`tool_task`는 [공구 자리](places.md)를 읽고 [빼기](board_take.md)와 [걸기](hang.md)를 직접 호출한다. [자 고정](ruler_hold.md)은 `ruler_task`가 맡는다. **두 노드를 함께 켜지 않는다.**

## 인터페이스

[VoiceCommand](../src/gt_interfaces/msg/VoiceCommand.msg)는 명령마다 한 번 보내며 뒤늦게 켠 노드에는 다시 보내지 않는다. [명령과 작업 상태](commands.md), [노트북 간 통신](network.md) 참고.

[GetToolPosition](../src/gt_interfaces/srv/GetToolPosition.srv)(`get_tool_position`)과 [DeliverTool](../src/gt_interfaces/action/DeliverTool.action)(`deliver_tool`)은 가짜 노드로 시험하는 인터페이스다. `tool_task`는 이 action으로 취소하지 않는다.

- 설계상 촬영 뒤 집으러 가기 전까지 팔을 움직이지 않는다. 카메라 좌표의 파지 자세에서 z축은 책상 쪽, x축은 손가락이 오므라드는 쪽이다.
- 가짜 제어 노드는 한 번에 한 요청만 받고, 쥐었는지(`holding`)와 취소 때 내려놓는 동작을 흉내 낸다.

다음 가짜 노드는 로봇과 카메라를 쓰지 않는다. **`tool_task`의 실제 동작을 막아 주지는 않는다.**

```bash
ros2 run gt_bringup fake_vision
ros2 run gt_bringup fake_control
ros2 param set /fake_control fail grasp    # 집기 실패 흉내. 되돌리려면 fail ""
```

## 단위와 좌표계

- 파지 인터페이스는 m, rad, 두산 API는 mm, deg를 쓴다.
- 위치는 `header.frame_id`로 기준 좌표계를 표시한다.

## 정할 것

- 로봇 기준 좌표계 이름
- [공구 목록과 이름](commands.md#정할-것)
