"""실제 걸이판 지도와 가짜 팔, 그리퍼로 빼서 놓는 순서와 멈춤을 확인한다."""
import os
from concurrent.futures import Future
from unittest.mock import Mock, call

import numpy as np
import pytest

from gt_control.rack import board_return as br
from gt_control.rack import board_take as bt
from gt_control.common import grip, posture
from gt_control.rack import hang
from gt_control.common.robot import Robot, Stop, pose_to_mat
from gt_control.common.tool_shoot import HOME, PUSH_LIMIT

SCENE = os.path.join(os.path.dirname(__file__), "scene")
CFG = dict(table_z=42.639, table_width=1.0)


@pytest.mark.parametrize("name, hooks, hung", [
    ("hammer", [2, 3], [("wrench", [1])]),
    ("wrench", ["r2c9-10"], [("hammer", ["r2c15-16", "r2c17-18"])]),
])
def test_걸린_자리부터_책상까지(name, hooks, hung):
    t = bt.Take(CFG)
    t.setup(name, hooks, SCENE, hung)
    moves = t.check()
    assert not t.camera_up and t.spot == bt.SPOT
    assert np.abs(np.diff(np.vstack([m.path for m in moves])[:, 5])).sum() < 90      # 카메라를 위로 두면 360도 넘게 돈다
    assert np.allclose(moves[0].path[0], HOME) and np.allclose(moves[-1].path[-1], HOME)
    for a, b in zip(moves, moves[1:]):
        assert np.allclose(a.path[-1], b.path[0])
    for m in moves:
        assert (m.path[:, [2, 4]] > 0).all() and np.abs(np.diff(m.path, axis=0)).max() < 6
        if m.straight:
            assert 2 <= len(m.path) - 1 <= 100

    def at(i):
        return hang.held(moves[i].path[-1], t.tool, t.camera_up)[:3, 3]

    points = hang.points(t.tool, t.hooks, t.rack)
    assert np.allclose(at(0) - at(1), hang.AWAY * t.rack.n)
    for i, k in ((1, -1), (2, -2), (3, 0)):
        assert np.allclose(at(i), points[k][1])
    assert np.allclose(at(4) - at(3), hang.AWAY * t.rack.n)
    assert np.allclose(at(5)[:2], bt.MIDDLE[:2])
    turned = [hang.held(moves[i].path[-1], t.tool, t.camera_up)[:3, :3] for i in (5, 6, 7)]
    assert np.allclose(turned[0], turned[1]) and np.allclose(turned[0], turned[2])      # 가운데를 지나면 더 돌지 않는다
    assert np.allclose(at(7), [*bt.SPOT[:2], CFG["table_z"] - bt.TIP + t.tool["thick"] / 2 + bt.DROP])
    assert np.allclose(at(6) - at(7), [0, 0, bt.ABOVE])
    assert np.allclose(moves[7].path, moves[8].path[::-1])
    assert (t.wide, moves[7].width) == ((29, 53) if name == "hammer" else (25, 41))
    P, r = bt.lying(t.tool, t.spot, t.table)
    for q in moves[8].path:
        for width in (t.release - bt.SLIP, t.release, t.release + bt.SLIP):
            fingers = hang.fingers(q, width)
            assert bt.cdist(fingers, P).min() - hang.FINGER - r >= hang.TOOL_CLOSE
            assert fingers[:, 2].min() - hang.FINGER - t.table >= bt.CLEAR


def test_낮은_8번_후크는_손목을_뒤집어_빼고_책상_앞에서_되돌린다():
    t = bt.Take(CFG)
    t.setup("wrench", [8], os.path.join(SCENE, "../../../../docs/scene"), [("hammer", [5, 6])])
    moves = t.check()
    assert t.wrist == -1
    for m in moves:
        assert min(posture.floor_gap(hang.wrap(q), t.table) for q in m.path) >= posture.FLOOR
        if m.name in ("자루 감싸기", "위로 들기", "막대를 따라 빼기", "뒤로 물러나기"):
            assert (m.path[:, 4] < -posture.FLAT).all()
        elif m.straight:
            assert (m.path[:, 4] > posture.FLAT).all()
    for a, b in zip(moves, moves[1:]):
        assert np.allclose(a.path[-1], b.path[0])


def test_먼_자리는_건너뛰고_두번째_자리로():
    t = bt.Take(CFG)
    t.setup("hammer", [2, 3], SCENE, spot=[(1500, 0, 0), (420, 20, -90)])
    down = t.check()[7].path[-1]
    T = hang.held(down, t.tool, t.camera_up)
    assert np.allclose(T[:2, 3], [420, 20]) and np.allclose(T[:3, 1], [0, -1, 0])


@pytest.mark.parametrize("name, hooks, hung", [("hammer", [2, 3], [("wrench", [1])]), ("wrench", [1], [("hammer", [2, 3])])])
@pytest.mark.parametrize("x", [350, 550])
def test_왼쪽과_오른쪽에도_놓고_크게_도는_동안_사람_쪽으로_나가지_않음(name, hooks, hung, x):
    t = bt.Take(CFG)
    t.setup(name, hooks, SCENE, hung, (x, *bt.SPOT[1:]))
    moves = t.check()
    P, r = hang.solid(t.tool)

    def far(path):
        """손과 든 공구가 가장 멀리 나간 y"""
        out = []
        for q in path[::3]:
            T = hang.held(q, t.tool, t.camera_up)
            c, radius = bt.body(q, hang.PARTS)
            out += [((P @ T[:3, :3].T + T[:3, 3])[:, 1] + r).max(), (c[:, 1] + radius).max()]
        return max(out)
    assert max(far(m.path) for m in moves) < bt.FRONT + 5
    T = hang.held(moves[7].path[-1], t.tool, t.camera_up)
    placed = P @ T[:3, :3].T + T[:3, 3]
    assert np.allclose(T[:2, 3], [x, 0]) and placed[:, 1].max() + r < bt.DESK_END          # 손잡이가 +y를 보고, 지도에 있는 책상 안에 든다
    assert placed[:, 1].max() - T[1, 3] > 100


@pytest.mark.parametrize("first, goal", [(350, 450), (350, 550), (450, 350), (450, 550), (550, 350), (550, 450)])
@pytest.mark.parametrize("name, hooks, other", [("hammer", [2, 3], "wrench"), ("wrench", [1], "hammer")])
def test_먼저_놓은_공구_옆에_놓기(first, goal, name, hooks, other):
    t = bt.Take(CFG)
    t.setup(name, hooks, SCENE, spot=(goal, 0, -90), placed=[(other, (first, 0, -90))])
    down = t.check()[7].path[-1]
    P, r = hang.solid(t.tool)
    T = hang.held(down, t.tool, t.camera_up)
    assert np.allclose(bt.lying(t.tool, t.spot, t.table)[0], P @ T[:3, :3].T + T[:3, 3] - [0, 0, bt.DROP])


@pytest.mark.parametrize("spot, why", [(bt.SPOT, "여유"), ((0, 0, 0), "기둥")])
def test_먼저_놓은_공구가_놓을_자리나_기둥과_겹침(spot, why):
    t = bt.Take(CFG)
    t.setup("hammer", [2, 3], SCENE, placed=[("wrench", spot)])
    with pytest.raises(Stop, match=why):
        t.check()


@pytest.mark.parametrize("x", [350, 550])
def test_걸린_공구를_빼도_부탁한_자리에_이미_렌치가_있음(x):
    spot = (x, 0, -90)
    with pytest.raises(Stop, match="여유"):
        bt.blocking(CFG, "hammer", [2, 3], SCENE, [("wrench_small", [1])], spot, placed=[("wrench", spot)])


def test_앞을_막는_공구만_찾음(monkeypatch):
    hung = [("wrench", [1])]
    assert bt.blocking(CFG, "hammer", [2, 3], SCENE, hung) == []
    rack, tools = hang.load(SCENE)
    # 망치 오른쪽 아래에 후크를 하나 더 달면 막대는 피하지만 렌치에 손가락이 걸린다.
    p = rack.hooks[0][1] + 25 * rack.r - 50 * rack.u
    rack.hooks.append(("4행 18-19열", p, "straight"))
    monkeypatch.setattr(hang, "load", lambda scene: (rack, tools))
    assert bt.blocking(CFG, "hammer", [2, 3], SCENE, [*hung, ("wrench_small", [4])]) == ["wrench_small"]


def test_같은_후크나_하나를_치워도_안_되는_길은_거절(monkeypatch):
    with pytest.raises(Stop, match="이미"):
        bt.blocking(CFG, "hammer", [2, 3], SCENE, [("wrench", [2])])
    monkeypatch.setattr(bt, "FRONT", 0)
    with pytest.raises(Stop, match="사람 쪽"):
        bt.blocking(CFG, "hammer", [2, 3], SCENE, [("wrench", [1])])


class Fake(bt.Take):
    X, length = np.eye(4), 208.4                             # 진짜는 Shoot.__init__이 넣는다
    """실제 watch를 쓴다. 이동 명령을 받으면 관절각만 바꾼다."""
    refuse = cancel = force = slip = ""
    fail = ""
    drift = 0.0
    soft = False
    wait = Robot.wait
    got, stopped, opening, caught_width, change = False, False, 60.0, 17.0, bt.SLIP

    def __init__(self):
        super().__init__(CFG)
        self.setup("hammer", [2, 3], SCENE, [("wrench", [1])])
        self.robot = self.rg = self
        self.q = np.array(HOME, float)
        self.asked, self.commands, self.widths = [], [], []
        self.events = []

    def begin(self):
        return hang.between(self.q, HOME)

    def check_ready(self):
        pass

    def status(self):
        return grip.GRIPPED if self.got else 0

    def width(self):
        return self.opening

    def fingers(self, width):
        self.widths.append(width)
        self.got = width < self.tool["width"] and self.caught_width > 0
        self.opening = self.caught_width if self.got else width
        return self.opening, self.got

    def set_mode(self, mode):
        self.commands.append("시작")

    def state(self):
        return 1

    def posj(self):
        return self.q.copy()

    def busy(self):
        if self.stopped and self.soft and "감속" not in self.events:
            self.events.append("감속")
            return True
        return False

    def start_joint(self, goal, speed):
        assert not self.soft
        self.q = goal.copy()
        self.commands.append(self.stage)
        if self.slip == self.stage:
            self.opening -= self.change

    def start_spline(self, path, seconds):
        if self.stage == "위로 들고 막대를 따라 빼기":
            self.events.append("보정")
        self.start_joint(path[-1], seconds)

    def compliance(self, stiffness):
        assert stiffness[:3] == (2000, 2000, 3000)
        self.events.append("켜기")
        self.soft = True
        if self.fail == "켜기":
            raise Stop(self.fail)

    def release_compliance(self):
        assert self.wait == 3 and not self.busy()
        self.events.append("끄기")
        if self.fail == "끄기":
            raise Stop(self.fail)
        self.soft = False

    def posx(self):
        F = hang.forward(self.q)[-1]
        F[:3, 3] += bt.TCP_LENGTH * F[:3, 2]
        return bt.mat_to_pose(F, [0] * 6)

    def start_line(self, goal, speed):
        assert self.soft
        name = "위로 들기" if self.events[-1] == "켜기" else "막대를 따라 빼기"
        self.events.append(name)
        self.commands.append(name)
        F = pose_to_mat(goal)
        assert np.allclose(F[:3, 2], -self.rack.n)
        F[:3, 3] += self.drift * self.rack.r - bt.TCP_LENGTH * F[:3, 2]
        self.q = posture.follow(self.q, [F])[-1]
        if name == self.slip:
            self.opening -= self.change

    def push(self):
        assert self.wait == (0.5 if self.soft else 3)
        if self.force == "켜기 전" and self.held and not self.soft:
            return np.array([bt.PULL_LIMIT + 1, 0, 0])
        return np.array([0, 0, PUSH_LIMIT - 1.0 if self.commands[-1] == self.force else 0])

    def stop(self):
        self.events.append("정지")
        self.stopped = True

    def ready_for(self, name, q, prompt=None):
        self.stage = name
        return super().ready_for(name, q, prompt)

    def ask(self, text, note):
        self.asked.append(note)
        return "q" if note == self.refuse else ""

    def show(self, note):
        if note == self.cancel:
            raise Stop("정지 요청")


def test_터미널이_아니면_이동_중에_읽지_않음(monkeypatch):
    t = Fake()
    t.commands.append("시작")
    stdin = Mock(isatty=lambda: False)
    monkeypatch.setattr(br.sys, "stdin", stdin)
    t.watch(lambda: None, lambda: (0, 0), 1, "이동")
    stdin.readline.assert_not_called()
    assert not t.stopped


def test_이동_중_터미널에서_정지(monkeypatch):
    t = Fake()
    t.commands.append("시작")
    stdin = Mock(isatty=lambda: True, readline=lambda: "ㅂ\n")
    monkeypatch.setattr(br.sys, "stdin", stdin)
    monkeypatch.setattr(br.select, "select", lambda *args: ([stdin] if len(t.commands) > 1 else [], [], []))
    with pytest.raises(Stop, match="정지"):
        t.watch(lambda: t.commands.append("이동"), lambda: (0, 0), 1, "이동")
    assert t.stopped


@pytest.mark.parametrize("when, key", [("show", "q"), ("busy", "ㅂ")])
def test_막히거나_이동이_끝날_때도_정지_입력_확인(monkeypatch, when, key):
    t = Fake()
    t.commands.append("시작")
    stdin = Mock(isatty=lambda: True, readline=lambda: key + "\n")
    ready = []

    def interrupt(*_):
        ready.append(stdin)
        if when == "show":
            raise br.Obstacle("막힘")
        return False

    monkeypatch.setattr(br.sys, "stdin", stdin)
    monkeypatch.setattr(br.select, "select", lambda *args: (ready, [], []))
    setattr(t, when, interrupt)
    with pytest.raises(Stop, match="터미널에서 정지"):
        t.watch(lambda: None, lambda: (0, 0), 1, "이동")


def test_단계마다_묻고_끝까지_가야_성공():
    t = Fake()
    t.go = False
    t.hard = True
    assert t.run() is True
    assert not t.events
    assert t.asked == ["둘레를 비우고 홈포즈로", "손가락 벌리기", "공구 앞으로", "자루 감싸기", "잡기", "위로 들기",
                       "막대를 따라 빼기", "뒤로 물러나기", "작업 공간 가운데로", "놓을 자리 위로", "내려놓기", "책상에 놓기 전에 확인하고 벌리기", "위로 빠지기", "가운데로 돌아가기", "홈포즈로"]
    assert t.widths == [29, 7, 53] and t.held is None and np.allclose(t.q, HOME)


def test_처음_연결할_때만_순응을_끄고_실패하면_이동하지_않음(monkeypatch):
    robot = Mock()
    monkeypatch.setattr(bt.Return, "__init__", lambda self, cfg: setattr(self, "robot", robot))
    monkeypatch.setattr(bt.Return, "begin", lambda self: None)
    t = bt.Take(CFG)
    t.rg = Mock()
    t.begin()
    t.begin()
    assert robot.method_calls == [call.prepare_compliance(), call.release_compliance()]

    future = Future()
    future.set_exception(RuntimeError("응답 실패"))
    for reply in (RuntimeError("전송 실패"), future):
        robot = Robot.__new__(Robot)
        robot.node, robot.clients, robot.compliant = Mock(), {}, False
        robot.node.create_client.return_value.call_async.side_effect = [reply]
        robot.busy = lambda: False
        robot.call = Mock(wraps=robot.call)
        t = bt.Take(CFG)
        t.check, t.connect_gripper = Mock(return_value=[]), Mock()
        with pytest.raises(Stop, match="해제 실패") as error:
            t.run()
        assert isinstance(error.value.__cause__, RuntimeError) and robot.compliant
        robot.call.assert_called_once_with("force/release_compliance_ctrl", timeout=3.0)
        t.connect_gripper.assert_not_called()


def test_순응으로_빼고_꺼서_바로잡음():
    t = Fake()
    assert (bt.DRIFT, bt.ARRIVE) == (6, 4)
    t.drift = 3
    assert t.run()
    assert t.asked == ["둘레를 비우고 홈포즈로"]
    assert t.events == ["켜기", "위로 들기"] + ["막대를 따라 빼기"] * (len(t.pull) - 2) + ["끄기", "보정"]


def test_짧은_구간도_움직이기_시작한_뒤에_다음_명령을_보냄():
    """명령을 받고 잠깐 멈춰 있는 로봇. 한 구간이 4mm보다 짧아 출발 전에도 가까워 보인다."""
    class Late(Fake):
        waiting, running = None, False

        def start_line(self, goal, speed):
            assert self.waiting is None, "앞 구간이 출발하기 전에 다음 명령을 보냈습니다"
            self.waiting, self.goal = 3, (goal, speed)

        def state(self):                          # watch가 돌 때마다 시간이 흐른다
            if self.waiting is not None:
                self.waiting -= 1
                if self.waiting == 0:
                    self.waiting, self.running = None, True
                    super().start_line(*self.goal)
            return super().state()

        def busy(self):
            now, self.running = self.running, False
            return now or super().busy()

    t = Late()
    assert t.run()
    assert t.events.count("막대를 따라 빼기") == len(t.pull) - 2


def test_순응_켜기_전에_힘이_크면_정지():
    t = Fake()
    t.force = "켜기 전"
    with pytest.raises(Stop, match="큰 힘"):
        t.run()
    assert t.events == ["정지"]


def test_순응은_공구_좌표이고_관절_이동_금지(monkeypatch):
    from dsr_msgs2 import srv
    client, event = Mock(), Mock()
    client.call_async.return_value.result.return_value.status = 0
    monkeypatch.setattr("gt_control.common.robot.threading", Mock(Event=lambda: event))
    robot = Robot.__new__(Robot)
    robot.wait = 0.5
    robot.clients = {"force/task_compliance_ctrl": (client, srv.TaskComplianceCtrl),
                     "force/release_compliance_ctrl": (client, srv.ReleaseComplianceCtrl),
                     "motion/move_line": (client, srv.MoveLine), "motion/check_motion": (client, srv.CheckMotion)}
    robot.compliance(bt.STIFFNESS)
    req = client.call_async.call_args.args[0]
    assert isinstance(req, srv.TaskComplianceCtrl.Request) and req.ref == 1 and tuple(req.stx) == bt.STIFFNESS
    for move, goal in ((robot.start_joint, HOME), (robot.start_spline, [HOME, HOME])):
        with pytest.raises(Stop, match="관절"):
            move(goal, 1)
    robot.start_line([0] * 6, 20)
    robot.release_compliance()
    assert isinstance(client.call_async.call_args.args[0], srv.ReleaseComplianceCtrl.Request) and not robot.compliant
    assert event.wait.call_args_list == [call(0.5), call(3), call(3), call(0.5), call(3)]


@pytest.mark.parametrize("what, value, why", [
    ("drift", 7, "벗어났"),
    ("cancel", "이동: 막대를 따라 빼기", "정지 요청"),
    ("fail", "켜기", "켜기"),
    ("fail", "끄기", "해제 실패"),
])
def test_순응_중단(what, value, why, monkeypatch):
    t = Fake()
    fatal = []
    monkeypatch.setattr(bt.log, "fatal", fatal.append)
    setattr(t, what, value)
    with pytest.raises(Stop, match=why):
        t.run()
    assert t.stopped and t.held == 17 and "뒤로 물러나기" not in t.commands
    assert t.wait == 3
    if value == "끄기":
        assert fatal and t.soft
    else:
        assert t.events[-1] == "끄기" and not t.soft
        assert t.events.index("정지") < t.events.index("감속") < t.events.index("끄기")
    if value == "켜기":
        assert "위로 들기" not in t.events


def test_렌치는_위아래_여유_안에서_빼는_길_전체를_옮김():
    for sign in (-1, 1):
        with pytest.raises(Stop, match="후크 여유"):
            bt.Take(CFG, (0, sign * 7)).setup("wrench_small", [1], SCENE)
        t = bt.Take(CFG, (0, sign * 2))
        t.setup("wrench", [1], SCENE)
        t.check()
        points = hang.points(t.tool, t.hooks, t.rack)
        for p, (_, at) in zip(t.pull, reversed(points), strict=True):
            hand = hang.hand(at, t.tool, t.rack, 0, t.camera_up)[0]
            assert np.allclose(p, hand[:3, 3] - bt.TCP_LENGTH * t.rack.n + sign * 2 * t.rack.u)


def test_걸린_공구_자리_보정():
    for up, lifted in ((-1, 0), (1, 1)):
        t = bt.Take(CFG, shift=(2, up))
        t.setup("hammer", [2, 3], SCENE)
        moves = t.check()
        points = hang.points(t.tool, t.hooks, t.rack)
        for i, k in enumerate((-1, -1, -2, 0, 0)):
            p = hang.held(moves[i].path[-1], t.tool, t.camera_up)[:3, 3]
            delta = 2 * t.rack.r + (up if i < 2 else lifted) * t.rack.u
            away = hang.AWAY * t.rack.n if i in (0, 4) else 0
            assert np.allclose(p, points[k][1] + delta + away)
    for shift, why in (((-8.1, 0), "후크 여유"), ((12.1, 0), "보정"), ((0, 8.1), "보정")):
        with pytest.raises(Stop, match=why):
            bt.Take(CFG, shift).setup("hammer", [2, 3], SCENE)


@pytest.mark.parametrize("width", [0, 13, 21])
def test_잡은_폭이_다르면_벌리지_않음(width):
    t = Fake()
    t.caught_width = width
    with pytest.raises(Stop, match="잡은 폭"):
        t.run()
    assert t.commands[-1] == "자루 감싸기" and t.widths == [29, 7]


@pytest.mark.parametrize("what, when, why", [
    ("force", "위로 들기", "큰 힘"),
    ("force", "막대를 따라 빼기", "큰 힘"),
    ("slip", "막대를 따라 빼기", "놓쳤"),
    ("cancel", "이동: 내려놓기", "정지 요청"),
])
def test_도중에_정지하면_벌리지_않음(what, when, why):
    t = Fake()
    setattr(t, what, when)
    with pytest.raises(Stop, match=why):
        t.run()
    assert t.stopped and t.widths == [29, 7]


def test_조금씩_줄어도_빼낸_폭이_예상과_다르면_정지():
    t = Fake()
    t.caught_width, t.change, t.slip = 15, 2, "막대를 따라 빼기"
    with pytest.raises(Stop, match="폭이 달라"):
        t.run()
    assert t.commands[-1] == t.slip and t.widths == [29, 7]


def test_놓고도_홈에_안_가면_완료가_아님():
    t = Fake()
    t.go = False
    t.refuse = "홈포즈로"
    assert t.run() is False
    assert t.widths == [29, 7, 53] and t.commands[-1] == "가운데로 돌아가기"


@pytest.mark.parametrize("when", ["위로 들고 막대를 따라 빼기", "뒤로 물러나기", "책상에 놓기 전에 확인하고 벌리기"])
def test_쥔_채_그만둠(when):
    t = Fake()
    t.go = False
    t.refuse = when
    assert t.run() is False
    assert t.held == 17 and t.widths == [29, 7]


@pytest.mark.parametrize("where", ["판", "손가락", "놓을 자리", "홈"])
def test_여유가_없으면_시작하지_않음(monkeypatch, where):
    t = Fake()
    if where == "판":
        # 후크 위치는 그대로 두고 판만 공구 쪽으로 5mm 옮긴다.
        t.rack = t.rack._replace(hooks=[(n, p + 5 * t.rack.n, k) for n, p, k in t.rack.hooks])
    elif where == "손가락":
        monkeypatch.setattr(hang, "finger_gap", lambda q, w, *a: (100, 5 if w == t.wide else 100))
    elif where == "놓을 자리":
        t.others.append((np.array([[450, 0, 30]]), 15))
    else:
        monkeypatch.setattr(hang, "cramped", lambda q, w, *a: w == t.opening)
    with pytest.raises(Stop):
        t.run()
    assert not t.commands and not t.widths


@pytest.mark.parametrize("spot, why", [((450, 160, -90), "책상 끝|사람 쪽"), ((450, 200, 90), "책상 끝|사람 쪽|여유|자세|손목")])
def test_책상이나_사람_쪽_한계를_넘는_자리는_거절(spot, why):
    t = bt.Take(CFG)
    t.setup("hammer", [2, 3], SCENE, [("wrench", [1])], spot)
    with pytest.raises(Stop, match=why):
        t.check()


@pytest.mark.parametrize("width, got", [(29, False), (50, False), (53, True)])
def test_놓은_폭과_잡음_신호를_함께_확인(width, got):
    t = Fake()
    t.held, t.release = 17, 53
    t.fingers = lambda target: (width, got)
    with pytest.raises(Stop, match="53mm"):
        t.open_hand()
    assert t.held == 17


def test_최대_폭으로도_모자라면_시작하지_않음(monkeypatch):
    t = Fake()
    monkeypatch.setattr(grip, "MAX_WIDTH", 52)
    with pytest.raises(Stop, match="끝까지"):
        t.run()
    assert not t.commands and not t.widths


def test_올라가는_도중에도_놓은_공구를_검사(monkeypatch):
    t = Fake()
    gap = hang.finger_gap

    def check(q, w, rack, sticks, others):
        if w == 53 and len(others) == 2:
            z = hang.fingers(q, w)[:, 2].min() - hang.FINGER - t.table
            if 40 < z < 50:
                return 100, 11
        return gap(q, w, rack, sticks, others)

    monkeypatch.setattr(hang, "finger_gap", check)
    with pytest.raises(Stop, match="옆 11"):
        t.run()
    assert not t.commands and not t.widths


def test_더_벌릴_때만_옆_렌치에_걸림():
    t = bt.Take(CFG)
    t.setup("hammer", [2, 3], SCENE, placed=[("wrench", (385, 70, -90))])
    with pytest.raises(Stop, match="손가락 여유"):
        t.check()


@pytest.mark.parametrize("remote", [False, True])
def test_ssh로_켜면_영상_창_대신_브라우저로_보여_준다(monkeypatch, remote):
    monkeypatch.setenv("SSH_CONNECTION", "x") if remote else monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(bt.Return, "__init__", lambda self, cfg: self.__dict__.update(web=None, robot=Mock()))
    monkeypatch.setattr(bt.Return, "begin", lambda self: None)
    monkeypatch.setattr(bt, "Web", lambda node: "web")
    t = bt.Take(CFG)
    t.remote, t.rg, t.ros = bt.no_window(), None, Mock()
    t.begin()
    assert t.web == ("web" if remote else None)


def test_낮게_걸렸어도_후크를_넘는_높이는_낮추지_않는다():
    paths = []
    for shift in ((0, 0), (0, -5)):
        t = bt.Take(CFG, shift)
        t.setup("hammer", [2, 3], SCENE)
        t.check()
        paths.append(t.pull @ t.rack.u)
    assert paths[1][0] == pytest.approx(paths[0][0] - 5)
    assert np.allclose(paths[1][1:], paths[0][1:])


def test_TCP와_툴_이름을_그대로_보냄():
    from types import SimpleNamespace
    from gt_control.common.robot import Robot

    sent = []

    class Answer:
        def add_done_callback(self, done):
            done(self)

        def result(self):
            return SimpleNamespace(success=True)

    client = SimpleNamespace(call_async=lambda request: sent.append(request) or Answer())
    robot = Robot.__new__(Robot)
    robot.clients = {name: (client, SimpleNamespace(Request=lambda **kw: kw))
                     for name in ("tcp/set_current_tcp", "tool/set_current_tool")}
    assert robot.set_tcp("a") and robot.set_tool("b")
    assert sent == [{"name": "a"}, {"name": "b"}]
