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

`VoiceCommand`의 토픽 이름은 `voice_command`이다. 명령 하나에 한 번만 발행하며, 나중에 켜진 노드에는 지난 명령을 다시 보내지 않는다.

## 단위와 좌표계

- ROS 인터페이스는 m, rad를 쓴다. 두산 API는 mm, deg를 쓰므로 `gt_control` 안에서 변환한다.
- 위치는 `header.frame_id`로 기준 좌표계를 표시한다.

## 정할 것

- 파지 자세를 어느 패키지에서 계산할지
- 로봇 기준 좌표계 이름
- 공구 목록과 이름
