"""카메라, 로봇, 그리퍼 공통 부분. 두산 API에 맞춰 이 안에서는 mm, deg, N을 쓴다."""
import math
import sys
import threading
import time

import numpy as np
from rclpy.logging import get_logger
from scipy.spatial.transform import Rotation

from gt_control.common import settings

log = get_logger("robot")

PREFIX = "/dsr01/dsr_controller2/"
OK_STATES = (1, 2)
STATE_NAMES = {0: "초기화 중", 1: "대기", 2: "이동 중", 3: "서보 꺼짐", 4: "직접 교시", 5: "보호 정지",
               6: "비상정지", 7: "호밍", 8: "복구", 9: "보호 정지2", 10: "서보 꺼짐2", 15: "준비 안 됨"}


class Stop(Exception):
    """프로그램을 끝내야 하는 상황"""


def pose_to_mat(p):
    """두산 posx [x, y, z, a, b, c] (ZYZ) -> 4x4"""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYZ", p[3:6], degrees=True).as_matrix()
    T[:3, 3] = p[:3]
    return T


def tilt_deg(pose):
    """그리퍼가 수직 아래에서 몇 도 기울었는지"""
    return math.degrees(math.acos(np.clip(-pose_to_mat(pose)[2, 2], -1, 1)))


def finger_reach(width):
    """RG2 손가락은 원을 그리며 움직여서, 오므릴수록 끝이 아래로 더 나온다. 그 길이(mm).
    치수는 onrobot_rg_control 패키지의 RG2 값(L1, L3, theta1, dy)."""
    c = (width / 2 - (-14.4) - 108.505 * math.cos(1.41371)) / 55.0
    return 55.0 * math.sqrt(max(0.0, 1 - min(1.0, abs(c)) ** 2))


class Ros:
    """노드 하나를 뒤에서 계속 돌린다. 카메라는 항상 최신 것만 들고 있는다."""

    def __init__(self):
        import rclpy
        from cv_bridge import CvBridge
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        from sensor_msgs.msg import CameraInfo, Image
        self.rclpy, self.bridge = rclpy, CvBridge()
        # Ctrl+C 때 ROS가 먼저 꺼지면 정지 명령을 못 보내므로 직접 처리한다
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        try:
            self.node = rclpy.create_node("gt_control")
            self.color = self.depth = self.K = None
            q = 2
            self.node.create_subscription(Image, "/camera/color/image_raw", lambda m: self._put("color", m), q)
            self.node.create_subscription(Image, "/camera/aligned_depth_to_color/image_raw",
                                          lambda m: self._put("depth", m), q)
            self.node.create_subscription(CameraInfo, "/camera/color/camera_info", self._info, q)
            self.ex = SingleThreadedExecutor()
            self.ex.add_node(self.node)
            self.th = threading.Thread(target=self._spin, daemon=True)
            self.th.start()
        except BaseException:                         # 반쯤 켜진 채 두면 다음에 켤 수 없다
            rclpy.shutdown()
            raise

    def _spin(self):
        try:
            self.ex.spin()
        except Exception:
            pass

    def _put(self, name, msg):
        setattr(self, name, (time.monotonic(), msg))

    def _info(self, m):
        self.K = (m.k[0], m.k[4], m.k[2], m.k[5])

    def wait_camera(self):
        t0 = time.monotonic()
        while self.color is None or self.depth is None or self.K is None:
            if time.monotonic() - t0 > 10:
                raise Stop("카메라 영상이 오지 않습니다. 다른 터미널에서 realsense가 켜져 있는지 확인하세요.")
            time.sleep(0.05)

    def frame(self):
        """(받은 시각, 컬러, 거리mm). 두 영상의 촬영 시각이 0.1초 넘게 다르면 거리는 None."""
        (tc, c), (td, d) = self.color, self.depth
        if time.monotonic() - tc > 2.0:
            raise Stop("카메라 영상이 끊겼습니다. USB 선과 realsense 터미널을 확인하세요.")
        sec = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        bgr = self.bridge.imgmsg_to_cv2(c, "bgr8")
        if abs(sec(c) - sec(d)) > 0.1 or (d.height, d.width) != (c.height, c.width):
            return tc, bgr, None
        dep = self.bridge.imgmsg_to_cv2(d, "passthrough")
        if dep.dtype != np.uint16:                    # 32FC1이면 m 단위
            dep = np.nan_to_num(dep) * 1000.0
        return min(tc, td), bgr, dep

    def close(self):
        self.ex.shutdown()
        self.th.join(timeout=3.0)                     # 도는 스레드를 남기고 끝내면 종료할 때 Aborted가 난다
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


class Robot:
    wait = 3.0
    unheard = False           # 마지막 stop에 답이 없었다. 거부는 답을 받은 것이다

    def __init__(self, ros):
        from dsr_msgs2 import srv
        self.node = ros.node
        self.compliant = False
        self.clients = {}
        for name, typ in (("aux_control/get_current_posx", srv.GetCurrentPosx),
                          ("aux_control/get_current_posj", srv.GetCurrentPosj),
                          ("aux_control/get_tool_force", srv.GetToolForce),
                          ("system/get_robot_state", srv.GetRobotState),
                          ("system/set_robot_mode", srv.SetRobotMode),
                          ("aux_control/get_current_tool_flange_posx", srv.GetCurrentToolFlangePosx),
                          ("tcp/get_current_tcp", srv.GetCurrentTcp),
                          ("tcp/set_current_tcp", srv.SetCurrentTcp),
                          ("tool/set_current_tool", srv.SetCurrentTool),
                          ("motion/check_motion", srv.CheckMotion),
                          ("motion/move_joint", srv.MoveJoint),
                          ("motion/move_line", srv.MoveLine),
                          ("motion/move_spline_joint", srv.MoveSplineJoint),
                          ("motion/move_stop", srv.MoveStop)):
            c = ros.node.create_client(typ, PREFIX + name)
            if not c.wait_for_service(timeout_sec=5.0):
                raise Stop(f"{PREFIX + name} 서비스가 없습니다. roboton이 켜져 있는지, ROS_DOMAIN_ID가 70인지 확인하세요.")
            self.clients[name] = (c, typ)

    def call(self, name, /, timeout=None, check=True, **kw):
        c, typ = self.clients[name]
        done = threading.Event()
        fut = c.call_async(typ.Request(**kw))
        fut.add_done_callback(lambda _: done.set())
        if not done.wait(self.wait if timeout is None else timeout) or fut.result() is None:
            raise Stop(f"로봇 응답이 없습니다: {name}")
        if check and not fut.result().success:
            raise Stop(f"로봇이 명령을 거부했습니다: {name}")
        return fut.result()

    def posx(self):
        return [float(v) for v in self.call("aux_control/get_current_posx", ref=0).task_pos_info[0].data[:6]]

    def posj(self):
        return np.array(self.call("aux_control/get_current_posj").pos, float)

    def push(self):
        return np.array(self.call("aux_control/get_tool_force", ref=0).tool_force[:3], float)

    def state(self):
        return int(self.call("system/get_robot_state").robot_state)

    def set_mode(self, m):
        self.call("system/set_robot_mode", timeout=5.0, robot_mode=int(m))

    def tcp(self):
        return self.call("tcp/get_current_tcp").info

    def set_tcp(self, name):
        return self.call("tcp/set_current_tcp", timeout=5.0, check=False, name=name).success

    def set_tool(self, name):
        return self.call("tool/set_current_tool", timeout=5.0, check=False, name=name).success

    def tcp_offset(self):
        """플랜지에서 본 TCP(4x4). 이름이 비어 있어도 실제로 적용된 값을 알 수 있다."""
        flange = list(self.call("aux_control/get_current_tool_flange_posx", ref=0).pos)
        return np.linalg.inv(pose_to_mat(flange)) @ pose_to_mat(self.posx())

    def busy(self):
        return int(self.call("motion/check_motion", check=False).status) != 0

    def prepare_compliance(self):
        from dsr_msgs2 import srv
        for name, typ in (("force/release_compliance_ctrl", srv.ReleaseComplianceCtrl),
                          ("force/task_compliance_ctrl", srv.TaskComplianceCtrl)):
            if name not in self.clients:
                self.clients[name] = self.node.create_client(typ, PREFIX + name), typ
            if not self.clients[name][0].wait_for_service(timeout_sec=5.0):
                raise Stop(f"{PREFIX + name} 서비스가 없습니다.")

    def compliance(self, stiffness):
        if "force/task_compliance_ctrl" not in self.clients:
            self.prepare_compliance()
        if self.busy():
            raise Stop("이동 중에는 순응 제어를 켤 수 없습니다.")
        self.compliant = True             # 응답을 못 받아도 해제하기 전까지 관절 이동 금지
        self.call("force/task_compliance_ctrl", timeout=3.0, stx=list(stiffness), ref=1, time=0.0)

    def release_compliance(self):
        if self.busy():
            raise Stop("이동 중에는 순응 제어를 끌 수 없습니다.")
        self.call("force/release_compliance_ctrl", timeout=3.0)
        self.compliant = False

    def start_joint(self, q, vel):
        if self.compliant:
            raise Stop("순응 제어 중에는 관절로 이동할 수 없습니다.")
        self.call("motion/move_joint", pos=[float(v) for v in q], vel=float(vel), acc=float(vel), time=0.0,
                  radius=0.0, mode=0, blend_type=0, sync_type=1)

    def start_line(self, pose, vel, turn=20.0):
        self.call("motion/move_line", timeout=3.0, pos=[float(v) for v in pose], vel=[float(vel), float(turn)],
                  acc=[float(vel), float(turn)], time=0.0, radius=0.0, ref=0, mode=0, blend_type=0, sync_type=1)

    def start_spline(self, path, seconds):
        """관절각들을 멈추지 않고 차례로 지난다. 곧게 가는 이동과 달리 손목을 푸는 방법이 계산과 달라지지 않는다."""
        from std_msgs.msg import Float64MultiArray
        if self.compliant:
            raise Stop("순응 제어 중에는 관절로 이동할 수 없습니다.")
        if not 2 <= len(path) <= 100:
            raise Stop(f"한 번에 지날 수 있는 자세는 2~100개입니다({len(path)}개).")
        self.call("motion/move_spline_joint", pos=[Float64MultiArray(data=[float(v) for v in q]) for q in path], pos_cnt=len(path),
                  vel=[30.0] * 6, acc=[60.0] * 6, time=float(seconds), mode=0, sync_type=1)

    def halt(self):
        """멈춰 있을 때 보내도 되는 정지. 되풀이해 보낼 때 쓴다."""
        self.call("motion/move_stop", timeout=2.0, check=False, stop_mode=1)

    def stop(self):
        self.unheard = True
        try:
            answer = self.call("motion/move_stop", timeout=2.0, check=False, stop_mode=1)
            self.unheard = False
            if not answer.success:
                raise Stop("로봇이 정지 명령을 거부했습니다.")
            log.info("정지 명령을 보냈습니다.")
        except BaseException:
            log.fatal("!!! 정지 명령이 전달되지 않았습니다. 지금 비상정지 버튼을 누르세요 !!!")


class Gripper:
    def __init__(self):
        cfg = settings.load()
        sys.path.append(settings.path(cfg["onrobot_dir"]))
        try:
            from onrobot import RG
        except ImportError:
            raise Stop("그리퍼 코드 onrobot.py가 없습니다. 설정의 onrobot_dir을 확인하세요.")
        self.rg = RG("rg2", cfg["gripper_ip"], "502")
        self.width()                                  # 연결 확인

    def width(self):
        try:
            return float(self.rg.get_width_with_offset())
        except Exception as e:
            raise Stop(f"그리퍼와 통신이 되지 않습니다: {e}")

    def command(self, width, force):
        try:
            self.rg.move_gripper(int(round(np.clip(width, 0, 110) * 10)), int(force))
        except Exception as e:
            raise Stop(f"그리퍼 명령이 실패했습니다: {e}")
