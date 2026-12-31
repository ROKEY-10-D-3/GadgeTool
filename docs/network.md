# 노트북 사이의 통신

로봇, 로봇 PC(MSI), 다른 노트북은 공유기에 유선으로 연결되어 있다. 2026-12-28에 잰 값이다.

| 길 | 로봇 PC 주소 | 왕복 시간 |
|---|---|---|
| **유선** | `192.168.1.32` | 평균 0.6ms |
| 와이파이 | `172.24.0.4` | 평균 42ms, 최대 194ms |

**SSH도 유선 주소로 접속한다:** `ssh 계정@192.168.1.32`

## 한 대로 쓸 때(시연 기본)

로봇 PC에서 터미널을 나눠 쓴다. 각 터미널에서 먼저 `source env.bash`를 한다. `lan_bridge`와 `camera_share`는 필요 없다.

1. 드라이버와 카메라를 켜고 [인식 노드](tool_model.md#화면에-인식한-공구-보내기)를 켠다.
2. 실시간 3D를 보려면 `GT_CLOUD_LOCAL=1 ros2 run gt_bringup cloud_share`를 켠다. 유선랜 주소를 찾지 않고 안쪽만 쓴다.
3. `bin/gt-ui --robot real`로 화면과 음성을 켠다. 화면은 카메라 원본과 직접 읽은 로봇 자세를 쓴다.
4. 작업에 맞춰 `tool_task`와 `ruler_task` 중 하나만 켠다. [화면 문서](ui.md)를 참고한다.

## 두 대로 나눌 때

음성과 화면만 다른 노트북으로 옮긴다. DB는 [로봇 PC의 것](setup.md#neo4j-접속)을 함께 쓴다. 로컬 DB를 쓰면 화면의 공구 자리와 작업 노드가 읽은 자리가 다를 수 있다.

1. 로봇 PC에서 위와 같이 드라이버, 카메라, 인식 노드를 켠다.
2. 로봇 PC에서 아래 명령을 터미널마다 하나씩 켠다. 각 터미널에서 먼저 `source env.bash`를 한다.

   ```bash
   ros2 run gt_bringup lan_bridge
   ros2 run gt_bringup camera_share
   ros2 run gt_bringup cloud_share    # 실시간 3D를 볼 때. GT_CLOUD_LOCAL은 끈다
   ```

3. 다른 노트북에서 `source lan.bash`를 하고 `bin/gt-ui --robot remote`를 켠다. 마이크는 한 곳에서만 쓴다.
4. 로봇 PC에서 작업 노드 하나를 켠다.

로봇 PC 안은 도메인 70, 유선랜은 71을 쓴다. 로봇 PC의 유선 주소가 바뀌면 `GT_ROBOT_HOST`에 새 주소를 넣고 `lan.bash`를 다시 source한다.

**랜으로 온 음성 명령으로도 로봇이 움직일 수 있다.** 로봇을 쓸 때만 `lan_bridge`를 켠다. 음성 정지는 통신이 끊기면 전달되지 않으므로 비상정지를 대신하지 않는다.

## 토픽과 전송 방식

방향은 두 대로 나눴을 때 기준이다. 드라이버와 카메라 원본은 로봇 PC 안(`lo`)에만 둔다. 1280x720, 30fps의 컬러와 깊이를 합치면 약 1,100Mbps인데 유선의 실제 속도는 738Mbps였다.

| 토픽 | 메시지 형 | 방향 | QoS |
|---|---|---|---|
| `voice_command` | `gt_interfaces/msg/VoiceCommand` | 다른 노트북 → 로봇 | RELIABLE, KEEP_LAST 10 |
| `task_state` | `std_msgs/msg/String` | 로봇 → 다른 노트북 | RELIABLE, KEEP_LAST 10 |
| `tools_seen` | `std_msgs/msg/String` (JSON) | 로봇 → 다른 노트북 | BEST_EFFORT, KEEP_LAST 1 |
| `tool_force` | `geometry_msgs/msg/Vector3Stamped` (N, 로봇 기준) | 로봇 → 다른 노트북 | BEST_EFFORT, KEEP_LAST 1 |
| `program_view/compressed` | `sensor_msgs/msg/CompressedImage` (JPEG) | 로봇 PC 안 | BEST_EFFORT, KEEP_LAST 1 |
| `camera_view/compressed` | `sensor_msgs/msg/CompressedImage` (JPEG) | 로봇 → 다른 노트북 | BEST_EFFORT, KEEP_LAST 1 |
| `webcam_view/compressed` | `sensor_msgs/msg/CompressedImage` (JPEG) | 로봇 → 다른 노트북 | BEST_EFFORT, KEEP_LAST 1 |
| `scan/live` | `sensor_msgs/msg/PointCloud2` | 로봇 → 안쪽과 유선랜 | BEST_EFFORT, KEEP_LAST 1 |
| `scan/map` | `sensor_msgs/msg/PointCloud2` | 로봇 → 안쪽과 유선랜 | RELIABLE, KEEP_LAST 1 |
| `scan/robot` | `visualization_msgs/msg/MarkerArray` | 로봇 → 안쪽과 유선랜 | BEST_EFFORT, KEEP_LAST 1 |

- 모두 VOLATILE이다. 늦게 켠 작업 노드가 옛 명령을 받아 움직이지 않도록 TRANSIENT_LOCAL을 쓰지 않는다.
- `lan_bridge`는 앞의 세 토픽을 옮기고, 랜에서 받는 화면이 있을 때만 드라이버에 0.2초마다 외력을 물어 `tool_force`로 보낸다. 랜에서 로봇으로 받는 것은 `voice_command` 하나다. `tools_seen`은 인식 쪽에서 따로 보내야 한다.
- `scan/map`은 한 번에 최대 2.4MB다. 조각 하나를 잃어도 지도 한 장을 버리게 되어 재전송하는 RELIABLE을 쓴다.
- 옛 화면과 RViz 설정(RELIABLE)은 새 `scan/live`, `scan/robot`(BEST_EFFORT)을 받지 못한다. 새 화면은 옛 RELIABLE 발행도 받는다. 옛 브리지는 `tools_seen`을 옮기지 않는다.
- 한 대로 쓰는 길은 2026-12-28에 저장한 스캔을 토픽으로 흘려 화면 쪽까지 오는 것을 확인했다. 실제 카메라, 두 도메인 동시 전송, 모두 켰을 때의 부하는 확인하지 않았다.

## 카메라 화면 보기

`camera_share`는 컬러 화면을 JPEG로 압축해 15fps, 합계 30Mbps 이하로 보낸다. 팀 쪽 `gt_ui`가 카메라 화면을 구독할 때만 `program_view/compressed`를 받아 같은 전송량 상한 안에서 원본 대신 보낸다. 인식과 깊이 계산은 로봇 PC에서 원본으로 한다.

고정 웹캠은 따로 `webcam_view/compressed`로 10fps, 10Mbps 이하로 보낸다. 받는 화면이 있을 때만 웹캠을 연다. 2026-12-31에 단위 시험으로만 확인했고 실제 웹캠과 랜에서는 아직이다.

```bash
# 로봇 PC. realsense를 켠 뒤
ros2 run gt_bringup camera_share
ros2 run gt_bringup camera_share --ros-args -p fps:=10.0 -p mbps:=15.0    # 줄일 때

# 다른 노트북. lan.bash를 source한 뒤
bin/gt-ui --robot remote
```

**주의:** 다른 프로그램이 `program_view/compressed`를 직접 구독하면 브라우저를 닫아도 보는 사람이 있는 것으로 판단한다. 음성 노드의 `camera_view/compressed` 구독은 전송량에만 넣는다.

3D 점과 로봇 모양은 `cloud_share`가 `/scan/live`, `/scan/map`, `/scan/robot`으로 보낸다. 쓰는 법은 [스캔 문서](scene_scan.md#실시간-3d-보기)에 있다.

- **보는 사람이 없으면** 압축도 전송도 하지 않는다.
- **상한은 보는 사람 모두의 합이다.** 상한에 가까워지면 화질을 80에서 25까지 먼저 낮추고, 그래도 넘칠 때만 프레임을 거른다.
- 늦게 도착한 옛 화면은 쌓지 않고 버린다.

2026-12-28에 저장된 책상 사진 3장을 30fps로 흘려 두 노트북 사이의 전송 성능을 쟀다. 실제 카메라로는 [영상 수신](ui.md)만 확인했다.

| 조건 | 결과 |
|---|---|
| 1명 | 15fps, 7Mbps |
| 2명 | 각각 15fps, 합계 14Mbps, 깨진 장 없음, 왕복 시간 평균 0.3ms |
| 2명 + `rqt_image_view`, 상한을 5Mbps로 낮춤 | 합계 5.1Mbps 이하. 화질 25, 약 10~14fps |
