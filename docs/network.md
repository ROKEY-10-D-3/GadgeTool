# 노트북 사이의 통신

로봇, 로봇 노트북(MSI), 다른 노트북은 공유기에 유선으로 연결되어 있다. 2026-12-28에 잰 값이다.

| 길 | 로봇 노트북 주소 | 왕복 시간 |
|---|---|---|
| **유선** | `192.168.1.32` | 평균 0.6ms |
| 와이파이 | `172.24.0.4` | 평균 42ms, 최대 194ms |

**SSH도 유선 주소로 접속한다:** `ssh 계정@192.168.1.32`

## 무엇을 어디서 돌리나

| 로봇 노트북 | 다른 노트북 |
|---|---|
| 드라이버, 카메라, `gt_vision`, `gt_control`, `gt_task`, `lan_bridge`, `camera_share` | `gt_voice`(마이크), 화면, 개발 |

- **카메라 원본은 랜으로 보내지 않는다.** 1280x720, 30fps의 컬러와 깊이를 합치면 약 1,100Mbps인데 유선의 실제 속도는 738Mbps였다.
- **드라이버는 로봇 노트북 안(`lo`)에만 둔다.** 랜에 열면 아무 노트북에서나 로봇을 움직일 수 있다.
- 그래서 `lan_bridge`와 `camera_share`가 아래 토픽만 옮긴다. 늘릴 때는 팀에 알린다.

| 토픽 | 방향 |
|---|---|
| `voice_command` | 다른 노트북 → 로봇 노트북 |
| `task_state` (`std_msgs/String`) | 로봇 노트북 → 다른 노트북 |
| `camera_view/compressed` (JPEG) | 로봇 노트북 → 다른 노트북 |

## 실행

```bash
# 로봇 노트북
source env.bash
ros2 run gt_bringup lan_bridge

# 다른 노트북. env.bash 대신 lan.bash
source lan.bash
ros2 topic echo /task_state
```

로봇 노트북 안은 도메인 70, 유선랜은 71을 쓴다. 로봇 노트북의 유선 주소가 바뀌면 `GT_ROBOT_HOST`에 새 주소를 넣고 `lan.bash`를 다시 source한다.

**랜으로 온 음성 명령으로도 로봇이 움직일 수 있다.** 로봇을 쓸 때만 `lan_bridge`를 켠다. 음성 정지는 통신이 끊기면 전달되지 않으므로 비상정지를 대신하지 않는다.

## 카메라 화면 보기

`camera_share`는 컬러 화면을 JPEG로 압축해 15fps, 합계 30Mbps 이하로 보낸다. 사람이 보는 용도다. 인식과 깊이 계산은 로봇 노트북에서 원본으로 한다.

```bash
# 로봇 노트북. realsense를 켠 뒤
ros2 run gt_bringup camera_share
ros2 run gt_bringup camera_share --ros-args -p fps:=10.0 -p mbps:=15.0    # 줄일 때

# 다른 노트북. lan.bash를 source한 뒤
ros2 run rqt_image_view rqt_image_view /camera_view/compressed
```

3D 점과 로봇 모양은 `cloud_share`가 `/scan/live`, `/scan/map`, `/scan/robot`으로 보낸다. 쓰는 법은 [scene_scan.md](scene_scan.md)에 있다.

- **보는 사람이 없으면** 압축도 전송도 하지 않는다.
- **상한은 보는 사람 모두의 합이다.** 상한에 가까워지면 화질을 80에서 25까지 먼저 낮추고, 그래도 넘칠 때만 프레임을 거른다.
- 늦게 도착한 옛 화면은 쌓지 않고 버린다.

2026-12-28에 저장된 책상 사진 3장을 30fps로 흘려 두 노트북 사이에서 쟀다. **실제 카메라로는 아직 확인하지 않았다.**

| 조건 | 결과 |
|---|---|
| 1명 | 15fps, 7Mbps |
| 2명 | 각각 15fps, 합계 14Mbps, 깨진 장 없음, 왕복 시간 평균 0.3ms |
| 2명 + `rqt_image_view`, 상한을 5Mbps로 낮춤 | 합계 5.1Mbps 이하. 화질 25, 약 10~14fps |
