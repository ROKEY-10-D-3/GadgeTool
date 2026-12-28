"""실제 걸이판 지도와 가짜 팔, 그리퍼로 빼서 놓는 순서와 멈춤을 확인한다."""
import os

import numpy as np
import pytest

from gt_control import board_take as bt
from gt_control import grip, hang
from gt_control.robot import Stop
from gt_control.tool_shoot import HOME, PUSH_LIMIT

SCENE = os.path.join(os.path.dirname(__file__), "../../../docs/scene")
CFG = dict(table_z=42.639, table_width=1.0)


@pytest.mark.parametrize("name, hooks, hung", [
    ("hammer", [2, 3], [("wrench", [1])]),
    ("wrench", ["r3c10-11"], [("hammer", ["r3c16-17", "r3c18-19"])]),
])
def test_걸린_자리부터_책상까지(name, hooks, hung):
    t = bt.Take(CFG)
    t.setup(name, hooks, SCENE, hung)
    moves = t.check()
    assert t.camera_up and t.spot == bt.SPOT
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
    assert np.allclose(at(6), [*bt.SPOT[:2], CFG["table_z"] - bt.TIP + t.tool["thick"] / 2 + bt.DROP])
    assert np.allclose(at(5) - at(6), [0, 0, bt.ABOVE])
    assert np.allclose(moves[6].path, moves[7].path[::-1])


def test_먼_자리는_건너뛰고_두번째_자리로():
    t = bt.Take(CFG)
    t.setup("hammer", [2, 3], SCENE, spot=[(1500, 0, 0), (420, 60, -90)])
    down = t.check()[6].path[-1]
    T = hang.held(down, t.tool, t.camera_up)
    assert np.allclose(T[:2, 3], [420, 60]) and np.allclose(T[:3, 1], [0, -1, 0])


def test_기본_자리는_두_공구_모두_판에서_멀리():
    """책상 가운데를 5cm 간격으로 본다. 공구 전체가 들어가는 자리만 쓴다."""
    rack, tools = hang.load(SCENE)
    sticks = hang.rods(rack)

    def room(x, y, yaw):
        a, T = np.radians(yaw), np.eye(4)
        T[:2, :2] = [[np.sin(a), np.cos(a)], [-np.cos(a), np.sin(a)]]
        gaps = []
        for tool in (tools["hammer"], tools["wrench"]):
            P, r = hang.solid(tool)
            T[:3, 3] = [x, y, CFG["table_z"] - bt.TIP + r]
            points = P @ T[:3, :3].T + T[:3, 3]
            if (np.abs(points[:, :2] - [450, 0]) + r > [200, 250]).any():
                return -1
            gaps.append(hang.tool_gap(T, tool, rack, sticks)[0])
        return min(gaps)

    grid = [(x, y, a) for x in range(250, 651, 50) for y in range(-250, 251, 50) for a in range(0, 360, 90)]
    assert max(grid, key=lambda p: room(*p)) == bt.SPOT
    assert room(*bt.SPOT) > 500


class Fake(bt.Take):
    """실제 watch를 쓴다. 이동 명령을 받으면 관절각만 바꾼다."""
    refuse = cancel = force = slip = ""
    got, stopped, opening, caught_width, change = False, False, 60.0, 17.0, bt.SLIP

    def __init__(self):
        super().__init__(CFG)
        self.setup("hammer", [2, 3], SCENE, [("wrench", [1])])
        self.robot = self.rg = self
        self.q = np.array(HOME, float)
        self.asked, self.commands, self.widths = [], [], []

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
        return False

    def start_joint(self, goal, speed):
        self.q = goal.copy()
        self.commands.append(self.asked[-1])
        if self.slip == self.asked[-1]:
            self.opening -= self.change

    def start_spline(self, path, seconds):
        self.start_joint(path[-1], seconds)

    def push(self):
        return np.array([0, 0, PUSH_LIMIT + 1.0 if self.commands[-1] == self.force else 0])

    def stop(self):
        self.stopped = True

    def ask(self, text, note):
        self.asked.append(note)
        return "q" if note == self.refuse else ""

    def show(self, note):
        if note == self.cancel:
            raise Stop("정지 요청")


def test_단계마다_묻고_끝까지_가야_성공():
    t = Fake()
    assert t.run() is True
    assert t.asked == ["둘레를 비우고 홈포즈로", "손가락 벌리기", "공구 앞으로", "자루 감싸기", "잡기", "위로 들기",
                       "막대를 따라 빼기", "뒤로 물러나기", "놓을 자리 위로", "내려놓기", "책상에 놓기 전에 확인하고 벌리기", "위로 빠지기", "홈포즈로"]
    assert t.widths == [29, 7, 29] and t.held is None and np.allclose(t.q, HOME)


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
    t.refuse = "홈포즈로"
    assert t.run() is False
    assert t.widths == [29, 7, 29] and t.commands[-1] == "위로 빠지기"


@pytest.mark.parametrize("when", ["위로 들기", "뒤로 물러나기", "책상에 놓기 전에 확인하고 벌리기"])
def test_쥔_채_그만둠(when):
    t = Fake()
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
        t.others.append((np.array([[600, 200, 30]]), 15))
    else:
        monkeypatch.setattr(hang, "cramped", lambda q, w, *a: w == t.opening)
    with pytest.raises(Stop):
        t.run()
    assert not t.commands and not t.widths
