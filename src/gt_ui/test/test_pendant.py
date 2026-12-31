"""로봇 없이 확인한다: 목표 계산, 누르는 동안만 움직이기, 멈춤."""
import numpy as np
import pytest
from gt_ui.moves import FAR, TIP_LENGTH, TIP_MARGIN, Refused, joint_goal, joint_path, line_goal, mat_to_pose, tip
from gt_ui.pendant import SILENCE, Pendant
from gt_ui.moves import HOME, Points
from gt_ui.robots import FakeRobot
from gt_control.common.robot import pose_to_mat

TABLE = 11.6
READY = [0.0, 0, 90, 0, 90, 0]


class Robot(FakeRobot):
    """명령만 기록하는 로봇"""

    def __init__(self):
        super().__init__()
        self.calls, self.running, self.other, self.stop_ok, self.during = [], False, "", True, None

    def busy(self):
        return self.running

    def other_program(self):
        return self.other

    def start_joint(self, goal, speed):
        self.calls.append(("joint", goal, speed))
        self.running = True
        if self.during:
            self.during()

    def start_line(self, pose, speed, turn):
        self.calls.append(("line", pose, speed))
        self.running = True

    def stop(self):
        self.calls.append(("stop",))
        self.running = not self.stop_ok
        return self.stop_ok


@pytest.fixture
def desk(tmp_path):
    robot, time = Robot(), [0.0]
    pendant = Pendant(robot, Points(str(tmp_path / "p.json")), TABLE, clock=lambda: time[0])
    return robot, pendant, time


def joint(axis=0, way=1, **more):
    return {"kind": "joint", "axis": axis, "way": way, "speed": 20, **more}


def names(robot):
    return [c[0] for c in robot.calls]


def test_line_directions():
    posx = FakeRobot().read()["posx"]
    down = line_goal(posx, READY, "base", 2, -1, 10.0, TABLE)
    assert np.allclose(np.subtract(down, posx)[:3], [0, 0, -10], atol=1e-6)
    same = line_goal(posx, READY, "tool", 2, 1, 10.0, TABLE)           # 손이 아래를 보므로 손끝 기준 Z+가 아래다
    assert np.allclose(same[:3], down[:3], atol=1e-6)
    turned = pose_to_mat(line_goal(posx, READY, "base", 5, 1, 10.0, TABLE))
    want = np.radians(10)
    assert np.allclose(turned[:3, :3] @ pose_to_mat(posx)[:3, :3].T,
                       [[np.cos(want), -np.sin(want), 0], [np.sin(want), np.cos(want), 0], [0, 0, 1]], atol=1e-6)


def test_line_stops_above_table():
    table = tip(READY)[2] - 30
    posx = FakeRobot().read()["posx"]
    goal = line_goal(posx, READY, "base", 2, -1, None, table)
    left = tip(READY)[2] - (posx[2] - goal[2]) - table
    assert TIP_MARGIN <= left <= TIP_MARGIN + FAR / 50
    with pytest.raises(Refused):
        line_goal(posx, READY, "base", 2, -1, 10.0, tip(READY)[2] - 1)
    assert line_goal(posx, READY, "base", 2, 1, 10.0, tip(READY)[2] + 20)[2] > posx[2]     # 이미 낮아도 올라갈 수는 있다


def test_joint_limits_and_table():
    assert joint_goal(READY, 0, 1, 5.0, TABLE)[0] == 5
    with pytest.raises(Refused):
        joint_goal([355.0, 0, 90, 0, 90, 0], 0, 1, None, None)
    goal, whole = joint_path(READY, [0, 80, 90, 0, 90, 0], TABLE)
    assert not whole and tip(goal)[2] >= TABLE


def test_strange_step():
    with pytest.raises(Refused):
        joint_goal(READY, 0, 1, 500.0, TABLE)


def test_release_stops(desk):
    robot, pendant, _ = desk
    pendant.start("a", joint())
    pendant.release("b")                                     # 다른 화면은 멈추게 하지 못한다
    assert names(robot) == ["joint"] and robot.calls[0][2] == 4.0
    pendant.release("a")
    assert names(robot) == ["joint", "stop"] and not pendant.moving


def test_silence_stops(desk):
    robot, pendant, time = desk
    pendant.start("a", joint())
    time[0] = SILENCE * 0.9
    pendant.beat("a")
    time[0] = SILENCE * 1.8
    pendant.watch()
    assert names(robot) == ["joint"]
    time[0] = SILENCE * 2.0
    pendant.watch()
    assert names(robot) == ["joint", "stop"]


def test_step_finishes_but_leaving_stops(desk):
    robot, pendant, time = desk
    pendant.start("a", joint(step=5.0))
    pendant.release("a")
    time[0] = 5
    pendant.watch()
    assert names(robot) == ["joint"]
    pendant.leave("a")
    assert names(robot) == ["joint", "stop"]


def test_one_at_a_time(desk):
    robot, pendant, time = desk
    pendant.start("a", joint())
    with pytest.raises(Refused):
        pendant.start("b", joint(1))
    robot.running, time[0] = False, 1.0
    pendant.settle()
    pendant.start("b", joint(1))


def test_stop_during_start(desk):
    """시작 명령을 보내는 사이에 멈춤을 누르면, 시작 뒤에 정지를 한 번 더 보낸다."""
    robot, pendant, _ = desk
    robot.during = pendant.halt
    with pytest.raises(Refused):
        pendant.start("a", joint())
    assert names(robot) == ["joint", "stop", "stop"] and not robot.running and not pendant.moving


@pytest.mark.parametrize("setup", [lambda r: setattr(r, "code", 5), lambda r: setattr(r, "running", True),
                                   lambda r: setattr(r, "other", "gt_control")])
def test_refuses(desk, setup):
    robot, pendant, _ = desk
    setup(robot)
    with pytest.raises(Refused):
        pendant.start("a", joint())
    assert not robot.calls


@pytest.mark.parametrize("bad", [{"axis": 6}, {"axis": True}, {"way": 3}, {"kind": "fly"}, {"axis": None}])
def test_bad_orders(desk, bad):
    robot, pendant, _ = desk
    with pytest.raises(Refused):
        pendant.start("a", {**joint(), **bad})
    assert not robot.calls


def test_failed_stop_is_told(desk):
    robot, pendant, _ = desk
    said = []
    pendant.say = lambda level, text: said.append(level)
    robot.stop_ok = False
    assert pendant.halt() is False and said == ["error"]


def test_points(tmp_path):
    file = str(tmp_path / "p.json")
    points = Points(file)
    points.save("걸이 앞", READY, [1] * 6, "t")
    with pytest.raises(Refused):
        points.save("걸이 앞", READY, [2] * 6, "t")
    points.save("걸이 앞", READY, [2] * 6, "t", replace=True)
    assert [p["name"] for p in Points(file).all()] == [HOME, "걸이 앞"] and Points(file).get("걸이 앞")["posx"][0] == 2
    for name in ("", " ", HOME, "가" * 21):
        with pytest.raises(Refused):
            points.save(name, READY, [1] * 6, "t", replace=True)
    points.delete("걸이 앞")
    with pytest.raises(Refused):
        points.delete(HOME)


def test_fake_robot_matches_its_pose():
    robot = FakeRobot()
    start = robot.read()["posx"]
    goal = line_goal(start, robot.read()["posj"], "base", 0, 1, 10.0, TABLE)
    robot.start_line(goal, 1000, 1000)
    robot.begin, robot.end = robot.begin - 10, robot.end - 10
    assert np.allclose(pose_to_mat(robot.read()["posx"]), pose_to_mat(goal), atol=0.05)
    assert np.allclose(pose_to_mat(mat_to_pose(pose_to_mat(start))), pose_to_mat(start)) and TIP_LENGTH > 200
