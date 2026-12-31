"""카메라가 보는 3D 점과 쌓인 지도, 로봇 모양을 안쪽과 유선랜으로 보낸다. GT_CLOUD_LOCAL=1이면 안쪽만 쓴다. 로봇은 움직이지 않는다.

  ros2 run gt_bringup cloud_share         로봇 노트북에서. 다시 켜면 지도가 비워진다
  rviz2 -d src/gt_bringup/config/scan.rviz      다른 노트북에서(lan.bash를 source한 뒤)

지도는 보기 위한 것이다. 부딪힘 검사는 scene_scan이 따로 하고, 이 결과를 쓰지 않는다.
"""
import os
from collections import deque

import numpy as np

from gt_bringup.lan_bridge import connect

CELL = 8.0                    # 지도의 점 간격(mm)
MOST = 150_000                # 지도에 두는 점의 수. 넘으면 더 쌓지 않는다
LIVE, MAP = 4.0, 1.0          # 1초에 보내는 횟수
STEP = 8                      # 지금 보이는 점은 이만큼(픽셀) 건너뛰어 만든다


def joints_at(history, t):
    """시각 t의 관절각. 앞뒤 값이 모두 없으면 None. history는 (시각, 관절각)이 시간순으로 있다."""
    if len(history) < 2 or not history[0][0] <= t <= history[-1][0]:
        return None
    times = [h[0] for h in history]
    k = min(max(int(np.searchsorted(times, t)), 1), len(times) - 1)
    (t0, a), (t1, b) = history[k - 1], history[k]
    return a + (b - a) * ((t - t0) / max(t1 - t0, 1e-9))


class Map:
    """칸마다 점 하나. 같은 칸은 나중에 본 색으로 바꾼다."""

    def __init__(self):
        self.cells = {}

    def add(self, points, colors):
        keys, first = np.unique(np.floor(points / CELL).astype(int), axis=0, return_index=True)
        for key, i in zip(map(tuple, keys.tolist()), first):
            if key in self.cells or len(self.cells) < MOST:
                self.cells[key] = (points[i], colors[i])

    def arrays(self):
        if not self.cells:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        points, colors = zip(*self.cells.values())
        return np.array(points), np.array(colors)


def share(robot, team):
    from cv_bridge import CvBridge
    from geometry_msgs.msg import Point, Vector3
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField
    from std_msgs.msg import ColorRGBA, Header
    from visualization_msgs.msg import Marker, MarkerArray

    from gt_control.common import settings
    from gt_control.common.auto_calib import forward
    from gt_control.common.scene_scan import cloud
    from gt_control.common.space import ARM_BALLS, TOOL_BALLS, body
    from gt_control.common.tool_shoot import TCP_LENGTH

    X = np.load(settings.path(settings.load()["calibration"]))
    off, bridge, room = np.eye(4), CvBridge(), Map()
    off[2, 3] = TCP_LENGTH
    history, now = deque(maxlen=200), {"color": None, "depth": deque(maxlen=8), "K": None, "used": 0.0}
    newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    nodes = [robot] if team is None else [robot, team]
    live = [n.create_publisher(PointCloud2, "scan/live", newest) for n in nodes]
    whole = [n.create_publisher(PointCloud2, "scan/map", 1) for n in nodes]
    shape = [n.create_publisher(MarkerArray, "scan/robot", newest) for n in nodes]

    def viewers(publishers):
        return [p for p in publishers if p.get_subscription_count()]

    def send(targets, message):
        for publisher in targets:
            publisher.publish(message)

    def seconds(message):
        return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9

    def joints(message):
        order = [message.name.index(f"joint_{k}") for k in range(1, 7)]
        history.append((seconds(message), np.degrees(np.array(message.position)[order])))

    def pack(points, colors):
        row = np.zeros(len(points), [("p", "<f4", 3), ("c", "<u4")])
        row["p"] = points / 1000
        c = colors.astype(np.uint32)
        row["c"] = c[:, 2] << 16 | c[:, 1] << 8 | c[:, 0]          # BGR -> 0xRRGGBB
        fields = [PointField(name=n, offset=i * 4, datatype=PointField.FLOAT32, count=1) for i, n in enumerate(("x", "y", "z", "rgb"))]
        return PointCloud2(header=Header(frame_id="base_link"), height=1, width=len(row), fields=fields, point_step=16,
                           row_step=16 * len(row), is_dense=True, data=row.tobytes())

    def look():
        """가장 새 깊이 영상을 그것이 찍힌 시각의 팔 자세로 옮긴다."""
        targets, mapping = viewers(live), viewers(whole)
        if not targets and not mapping:
            return
        color = now["color"]
        depth = next((d for d in reversed(now["depth"]) if history and seconds(d) <= history[-1][0]), None)   # 관절값이 도착한 것 가운데 가장 새것
        if color is None or depth is None or now["K"] is None:
            return
        t = seconds(depth)
        q, before = joints_at(history, t), joints_at(history, t - 0.3)
        if q is None or t == now["used"] or abs(seconds(color) - t) > 0.2:
            return
        now["used"] = t
        dep = bridge.imgmsg_to_cv2(depth, "passthrough")
        bgr = bridge.imgmsg_to_cv2(color, "bgr8")
        points, pixels = cloud(dep, now["K"], forward(q)[-1] @ off @ X, q, STEP)
        colors = bgr[pixels[:, 0], pixels[:, 1]]
        if targets:
            send(targets, pack(points, colors))
        if mapping and before is not None and np.abs(q - before).max() < 0.1:   # 멈춰 있을 때 본 것만 지도에 쌓는다
            room.add(points, colors)

    def send_map():
        targets = viewers(whole)
        if targets and room.cells:
            send(targets, pack(*room.arrays()))

    def send_robot():
        targets = viewers(shape)
        if not history or not targets:
            return
        out = MarkerArray()
        for i, (which, rgb) in enumerate(((ARM_BALLS, (.85, .85, .9)), (TOOL_BALLS, (.2, .5, 1.)))):
            centers, radius = body(history[-1][1], which)
            for size in np.unique(radius):
                m = Marker(header=Header(frame_id="base_link"), ns=f"robot{i}", id=int(size), type=Marker.SPHERE_LIST,
                           scale=Vector3(x=size / 500, y=size / 500, z=size / 500), color=ColorRGBA(r=rgb[0], g=rgb[1], b=rgb[2], a=.35))
                m.pose.orientation.w = 1.0
                m.text = " ".join(f"{v:.2f}" for v in history[-1][1])      # 화면이 실제 겉모양을 그릴 관절각
                m.points = [Point(x=p[0] / 1000, y=p[1] / 1000, z=p[2] / 1000) for p in centers[radius == size].tolist()]
                out.markers.append(m)
        send(targets, out)

    def info(message):
        now["K"] = np.array(message.k).reshape(3, 3)

    robot.create_subscription(JointState, "/dsr01/joint_states", joints, 50)
    robot.create_subscription(Image, "/camera/color/image_raw", lambda m: now.update(color=m), qos_profile_sensor_data)
    robot.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw", lambda m: now["depth"].append(m), qos_profile_sensor_data)
    robot.create_subscription(CameraInfo, "/camera/color/camera_info", info, qos_profile_sensor_data)
    robot.create_timer(1 / LIVE, look)
    robot.create_timer(1 / MAP, send_map)
    robot.create_timer(0.1, send_robot)


def main():
    connect("cloud_share", share, local=os.getenv("GT_CLOUD_LOCAL") == "1")


if __name__ == "__main__":
    main()
