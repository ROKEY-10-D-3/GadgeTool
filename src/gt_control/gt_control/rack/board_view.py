#!/usr/bin/env python3
"""
타공보드, 걸이, 빼는 경로를 RViz에 그린다. 로봇에 명령을 보내지 않는다.

  ros2 run gt_control board_view
  ros2 run gt_control board_view --ros-args -p frame:=world

RViz에서 Add → By topic → /board_markers (MarkerArray). 설정을 고치면 노드를 다시 켠다.
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import Point, Quaternion
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from scipy.spatial.transform import Rotation
from visualization_msgs.msg import Marker, MarkerArray

from gt_control.rack import board as bd

MM = 0.001   # ROS는 m를 쓴다
STEP_COLORS = {"approach": (0.2, 0.6, 1.0), "grip": (1.0, 0.8, 0.1), "lift": (1.0, 0.4, 0.1), "retreat": (0.3, 0.9, 0.3)}


def quat(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return Quaternion(x=x, y=y, z=z, w=w)


def pt(p):
    return Point(x=float(p[0] * MM), y=float(p[1] * MM), z=float(p[2] * MM))


class BoardView(Node):
    def __init__(self):
        super().__init__("board_view")
        self.frame = self.declare_parameter("frame", "base_link").value
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)   # 나중에 켠 RViz도 받는다
        self.pub = self.create_publisher(MarkerArray, "board_markers", qos)
        self.board = bd.Board(bd.load())
        self.markers = self.build()
        self.pub.publish(self.markers)
        self.create_timer(2.0, lambda: self.pub.publish(self.markers))
        b = self.board
        self.get_logger().info(f"보드 {b.tilt:.1f}도 누움, 걸이 {len(b.hooks)}개, 기준 좌표계 '{self.frame}'. "
                               f"RViz에서 /board_markers를 추가하세요.")

    def marker(self, ns, kind, color, alpha=1.0):
        m = Marker()
        m.header.frame_id = self.frame
        m.ns, m.id, m.type, m.action = ns, len(self._all), kind, Marker.ADD
        m.pose.orientation.w = 1.0
        m.color.r, m.color.g, m.color.b = map(float, color)
        m.color.a = float(alpha)
        self._all.append(m)
        return m

    def build(self):
        b, self._all = self.board, []
        R = b.rotation()

        m = self.marker("board", Marker.CUBE, (0.95, 0.95, 0.95), 0.8)
        c = b.point(0, 0, -5.0)                          # 두께 10mm, 앞면이 보드 면
        m.pose.position, m.pose.orientation = pt(c), quat(R)
        m.scale.x, m.scale.y, m.scale.z = b.size[0] * MM, b.size[1] * MM, 0.01

        m = self.marker("board", Marker.LINE_LIST, (0.1, 0.1, 0.1))   # 보드 이음매와 ✕
        m.scale.x = 0.003
        w, h = b.size[0] / 2, b.size[1] / 2
        for a, z in (((-w, 0), (w, 0)), ((0, -h), (0, h)), ((-20, -20), (20, 20)), ((-20, 20), (20, -20))):
            m.points += [pt(b.point(*a, 1.0)), pt(b.point(*z, 1.0))]

        for name, hk in b.hooks.items():
            base = b.point(*hk["hook"])
            m = self.marker("hooks", Marker.ARROW, (0.9, 0.9, 0.9))
            m.points = [pt(base), pt(base + 50.0 * b.n)]
            m.scale.x, m.scale.y, m.scale.z = 0.006, 0.012, 0.01

            m = self.marker("labels", Marker.TEXT_VIEW_FACING, (0.1, 0.1, 0.1))
            m.pose.position = pt(b.point(hk["hook"][0], hk["hook"][1] + 30.0, 20.0))
            m.text, m.scale.z = f"{name} {hk['tool']}", 0.025

            steps = b.pick_steps(name)
            tips = [bd.tip_point(p, float(b.cfg.get("tip", 0.0))) for _, _, p, _ in steps]
            for (step, _, _, _), p in zip(steps, tips):
                m = self.marker(f"pick/{step}", Marker.SPHERE, STEP_COLORS[step])
                m.pose.position = pt(p)
                m.scale.x = m.scale.y = m.scale.z = 0.012
            m = self.marker("pick/path", Marker.LINE_STRIP, (1.0, 0.3, 0.3))
            m.points, m.scale.x = [pt(p) for p in tips], 0.003

            T = bd.pose_to_mat(steps[1][2])                  # 잡을 때 그리퍼 축: 빨강 x, 초록 y, 파랑 z(그리퍼가 향하는 쪽)
            for axis, color in zip(range(3), ((1, 0, 0), (0, 1, 0), (0, 0, 1))):
                m = self.marker("pick/gripper_axes", Marker.ARROW, color)
                m.points = [pt(tips[1]), pt(tips[1] + 40.0 * T[:3, axis])]
                m.scale.x, m.scale.y, m.scale.z = 0.003, 0.006, 0.006
        return MarkerArray(markers=self._all)


def main():
    rclpy.init()
    node = BoardView()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
