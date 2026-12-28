# 걸린 공구 빼기

[걸기](hang.md)의 반대 순서로 공구를 빼서 책상에 눕혀 놓는다. **단위 시험만 했다. 실기와 두산 가상 로봇에서는 확인하지 않았다.**

```bash
ros2 run gt_control board_take check hammer 2 3 --hung wrench 1
ros2 run gt_control board_take check wrench 1 --hung hammer 2 3 --spot 420 60 -90
ros2 run gt_control board_take run hammer 2 3 --hung wrench 1   # 실제 로봇이 움직인다
```

- `check`는 로봇에 연결하지 않고 홈포즈에서 출발해 돌아오는 길을 계산한다. `run`은 현재 자세에서 홈포즈까지도 검사한다. 한 구간이라도 안 되면 시작하지 않는다.
- 번호는 판을 마주 보고 왼쪽부터 센다. **목표를 뺀 나머지 공구를 전부** `--hung wrench 1`처럼 적는다. 같은 후크를 쓰는 공구가 있으면 멈춘다.
- 단계마다 터미널에서 Enter를 누른다. q로 그만둔다. 잡은 뒤 놓기 전에 멈추면 손가락을 벌리거나 홈으로 돌아가지 않는다. 공구를 쥐고 있을 수 있다.

## 놓을 자리

`--spot X Y YAW`는 [작업장 맵](scene/README.md)의 로봇 좌표다. x, y(mm)는 망치 머리 밑면 가운데나 렌치 구멍 가운데, yaw(도)는 자루에서 머리로 향하는 방향이다. +x가 0도, +y가 90도다.

**기본값 (600, 200, 0)은 실제 책상에서 확인 필요.** [책상 가운데](posture.md) x 250~650, y -250~250에서 50mm 간격, 네 방향으로 비교했다. 망치와 렌치가 각각 통째로 들어가면서 두 공구 중 판에 더 가까운 쪽의 여유가 가장 큰 자리다. 놓은 뒤 판까지 망치 500mm, 렌치 520mm다. 계산은 `test_board_take.py`에 있다.

`--spot 600 200 0 --spot 420 60 -90`처럼 여러 자리를 주면 앞에서부터 길이 되는 **한 자리**를 쓴다. 책상 끝과 이미 내려놓은 물건은 자동으로 찾지 않는다. 다른 공구를 치울 때는 사람이 비었다고 확인한 자리만 넘기고, 다음 호출에서 쓴 자리는 뺀다.

## 움직이는 순서

홈 → 벌리고 공구 앞으로 → 자루 감싸기 → 잡기 → 위로 들기 → 막대를 따라 빼기 → 뒤로 물러나기 → 놓을 자리 위 → 내려가기 → 벌리기 → 위로 → 홈

- 판에서 120mm 물러난 손 자세에서 정면으로 들어간다. `hang.points`의 길을 거꾸로 따라 빼고 120mm 더 물러난다. 홈의 어깨, 팔꿈치, 손목 조합을 유지한다.
- 손과 판·후크·옆 공구는 20mm, 이동 중 손가락과 든 공구는 12mm를 띄운다. 후크 바로 앞은 걸기와 같이 옆으로 6mm, 공구와 판은 5mm를 남긴다. 목표 막대와 공구가 맞는지는 `hang.fit`으로 본다.
- 예상 폭은 망치 17mm, 렌치 13mm다. 잡음 신호가 없거나 예상과 3mm 이상 다르면 멈춘다. 든 동안 처음 잡은 폭에서 3mm 이상 달라지거나 이동 시작보다 힘이 20N 넘게 늘어도 멈춘다. 빼낸 뒤 폭을 다시 본다.
- 책상 면은 `table_z - TIP`이다. 공구 두께의 절반과 잡은 깊이, 그 폭의 손끝 길이로 높이를 맞춘다. 공구 밑면이 책상에서 5mm 떠 있을 때 벌린다.

**실기 전 확인할 것** — 후크와 걸린 공구의 위치는 카메라로 보정하지 않는다. 특히 곧은 후크 길이, 자루 폭과 잡는 깊이, 책상 높이, 손목을 돌릴 때 카메라 선을 확인한다. 경로 검사는 지도와 공구 모형을 쓴다. 기울거나 겹친 공구, 사람이나 새로 놓인 물건은 반영하지 못한다.

## 다른 코드에서 쓰기

```python
from contextlib import closing
from gt_control import settings
from gt_control.board_take import Take
from gt_control.hang_run import scene_dir

with closing(Take(settings.load())) as move:
    move.setup("hammer", ["r3c16-17", "r3c18-19"], scene_dir(),
               hung=[("wrench", ["r3c10-11"])], spot=[(600, 200, 0), (420, 60, -90)])
    moves = move.check()
    # ok = move.run()   # 실기
```

`setup(name, hooks, scene, hung=(), spot=SPOT)`의 후크는 번호나 DB id 목록이다. `check()`는 이동 목록을 돌려주고 고른 자리를 `move.spot`에 둔다. `run()`은 다시 계산하며 홈까지 돌아오면 True, 사람이 그만두면 False, 이상이면 `Stop`이다. 음성 정지는 `VoiceReturn`처럼 `show`, `watch`, `fingers`, `ask`를 덮어쓴다. ROS 연결은 `run()` 안에서 시작한다. DB는 읽거나 쓰지 않는다.
