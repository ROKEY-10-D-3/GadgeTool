"""화면이 쓰는 로봇. 연습용(FakeRobot)과 두산 드라이버(RosRobot)가 같은 함수를 가진다."""
import threading
import time

import numpy as np
from gt_control.common.auto_calib import forward
from gt_control.common import grip
from gt_control.common.posture import follow
from gt_control.common.robot import PREFIX, Robot, Stop, pose_to_mat
from gt_control.common.tool_shoot import HOME
from scipy.spatial.transform import Rotation, Slerp

from gt_ui.moves import Refused, mat_to_pose

SAFE_STOP, SAFE_OFF = 5, 3
# 로봇 상태마다 화면에서 할 수 있는 복구: 상태 -> (SetRobotControl 값, 버튼 이름)
RECOVER = {SAFE_STOP: (2, "보호 정지 풀기"), SAFE_OFF: (3, "서보 켜기")}


class FakeGripper:
    """그리퍼에 연결하지 않고 폭만 흉내 낸다."""

    def __init__(self):
        self.now = 110.0

    def width(self):
        return self.now

    def move(self, width, force):
        time.sleep(0.4)
        self.now = float(width)


class RealGripper:
    """grip 명령과 같은 코드. 쓸 때만 잠깐 연결해 다른 프로그램의 연결을 막지 않는다."""

    def __init__(self):
        self.lock = threading.Lock()

    def use(self, work):
        with self.lock:
            client = grip.connect()
            try:
                return work(grip.Rg2(client))
            finally:
                client.close()

    def width(self):
        return self.use(lambda rg: rg.width())

    def move(self, width, force):
        def work(rg):
            rg.check_ready()
            rg.move(width, force)
            rg.wait()
        self.use(work)


class FakeRobot:
    """ROS 없이 화면을 연습하는 로봇. 실제 치수의 관절 계산으로 움직인다."""
    TCP = 208.4

    def __init__(self):
        self.lock = threading.Lock()
        self.path, self.begin, self.end = np.array([HOME], float), 0.0, 0.0
        self.code, self.gripper = 1, FakeGripper()

    def posj(self):
        if self.end <= self.begin:
            return self.path[-1]
        at = np.clip((time.monotonic() - self.begin) / (self.end - self.begin), 0, 1) * (len(self.path) - 1)
        i = min(int(at), len(self.path) - 2)
        return self.path[i] + (self.path[i + 1] - self.path[i]) * (at - i)

    def read(self):
        with self.lock:
            q, busy = self.posj(), time.monotonic() < self.end
        T = forward(q)[-1]
        T[:3, 3] += T[:3, 2] * self.TCP
        return {"posj": q.tolist(), "posx": mat_to_pose(T), "state": 2 if busy and self.code == 1 else self.code}

    def slow(self):
        return {"tcp": "연습용", "mode_code": 1}

    def push(self):
        """그래프를 연습할 가짜 외력. 조금씩 흔들리고, 움직이면 더 흔들린다."""
        return np.random.normal([0, 0, -2], 1.5 if self.busy() else 0.3).tolist()

    def busy(self):
        return time.monotonic() < self.end

    def other_program(self):
        return ""

    def prepare(self):
        pass

    def go(self, path, seconds):
        with self.lock:
            self.path, self.begin = path, time.monotonic()
            self.end = self.begin + max(0.05, seconds)

    def start_joint(self, goal, speed):
        q = self.posj()
        self.go(np.array([q, goal]), np.abs(goal - q).max() / speed)

    def start_line(self, pose, speed, turn):
        q, now = self.posj(), self.read()["posx"]
        A, B = pose_to_mat(now), pose_to_mat(pose)
        between = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
        poses = []
        for f in np.linspace(0, 1, 26)[1:]:
            G = np.eye(4)
            G[:3, :3] = between(f).as_matrix()
            G[:3, 3] = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * f - G[:3, 2] * self.TCP
            poses.append(G)
        path = follow(q, poses)
        if path is None:
            raise Refused("팔이 닿지 않는 곳입니다.")
        angle = np.degrees(Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude())
        self.go(path, max(np.linalg.norm(B[:3, 3] - A[:3, 3]) / speed, angle / turn))

    def stop(self):
        with self.lock:
            self.path, self.begin, self.end = np.array([self.posj()]), 0.0, 0.0
        return True

    def recover(self):
        self.code = 1


class RosRobot:
    """두산 드라이버. 드라이버가 아직 없거나 꺼졌다 켜져도 다시 연결한다."""

    def __init__(self, node, gripper):
        self.node, self.gripper, self.robot, self.extra = node, gripper, None, {}
        self.lock = threading.Lock()

    @property
    def ready(self):
        return self.robot is not None

    def connect(self):
        """드라이버가 있으면 연결한다. 화면이 켜진 동안 뒤에서 되풀이해 부른다."""
        with self.lock:
            if self.ready:
                return True
            names = {name for name, _ in self.node.get_service_names_and_types()}
            if PREFIX + "motion/move_stop" not in names or PREFIX + "system/set_robot_control" not in names:
                return False
            from dsr_msgs2 import srv
            robot = Robot(self)                              # Robot은 node만 쓴다
            for name, kind in (("system/set_robot_control", srv.SetRobotControl),
                               ("system/get_robot_mode", srv.GetRobotMode)):
                robot.clients[name] = (self.node.create_client(kind, PREFIX + name), kind)
            self.robot = robot
            return True

    def need(self):
        if not self.ready:
            raise Refused("로봇 드라이버가 없습니다. 다른 터미널에서 roboton을 켜세요.")
        return self.robot

    def read(self):
        robot = self.need()
        return {"posj": robot.posj().tolist(), "posx": robot.posx(), "state": robot.state()}

    def slow(self):
        robot = self.need()
        return {"tcp": robot.tcp(), "mode_code": int(robot.call("system/get_robot_mode").robot_mode)}

    def push(self):
        """손끝에 걸린 힘 [X, Y, Z](N). 로봇 기준이고 제어기가 계산한 값이다."""
        return self.need().push().tolist()

    def busy(self):
        return self.need().busy()

    def other_program(self):
        """gt_control의 프로그램은 모두 이 이름의 노드로 로봇을 움직인다."""
        return "gt_control" if "gt_control" in self.node.get_node_names() else ""

    def prepare(self):
        robot = self.need()
        if int(robot.call("system/get_robot_mode").robot_mode) != 1:
            robot.set_mode(1)                                # 이동 명령은 자동 모드에서만 받는다

    def start_joint(self, goal, speed):
        self.need().start_joint(goal, speed)

    def start_line(self, pose, speed, turn):
        self.need().start_line(pose, speed, turn)

    def stop(self):
        try:
            self.need().call("motion/move_stop", timeout=1.0, stop_mode=1)
            return True
        except (Stop, Refused):
            return False

    def recover(self):
        robot = self.need()
        state = robot.state()
        if state not in RECOVER:
            raise Refused("지금 상태는 화면에서 풀 수 없습니다. 티치펜던트를 확인하세요.")
        robot.call("system/set_robot_control", timeout=5.0, robot_control=RECOVER[state][0])
