# 구조 (초안)

첫 목표인 "공구 하나를 집어서 전달하기" 기준이며, 팀 논의에 따라 바꾼다.

## 흐름

```mermaid
flowchart LR
    voice[gt_voice] -- VoiceCommand --> task[gt_task]
    task -- GetToolPosition --> vision[gt_vision]
    task -- DeliverTool --> control[gt_control]
```

`gt_task`가 명령을 받아 공구 위치를 조회하고 전달을 요청한다. 명령이 바뀌면 진행 중인 action을 취소한다.

## 인터페이스

정의는 `src/gt_interfaces`에 있다.

| 이름 | 종류 | 제공 | 사용 |
|---|---|---|---|
| `VoiceCommand` | msg | `gt_voice` | `gt_task` |
| `GetToolPosition` | srv | `gt_vision` | `gt_task` |
| `DeliverTool` | action | `gt_control` | `gt_task` |

## 단위와 좌표계

- ROS 인터페이스는 m, rad를 쓴다. 두산 API는 mm, deg를 쓰므로 `gt_control` 안에서 변환한다.
- 위치는 `header.frame_id`로 기준 좌표계를 표시한다.

## 정할 것

- `DeliverTool`에 공구 위치를 넣어 보낼지, `gt_control`이 직접 조회할지
- 파지 자세를 어느 패키지에서 계산할지
- 로봇 기준 좌표계 이름
- 공구 목록과 이름
