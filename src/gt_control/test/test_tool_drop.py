"""몽키의 물방울 구멍을 찾아 후크에 거는 길까지 가상 작업장에서 계산해 본다. 진짜 로봇은 쓰지 않는다."""
import sys

import cv2
import numpy as np
import pytest
from test_board_return import LAYOUT1, FakeEyes, SimReturn
from test_scene_scan import BENCH, TABLE, K
from test_tool_hole import BODY, DROP, SHADE, WALL
from test_tool_pick import Sim, hammer

from gt_control import board_cycle, board_return, board_take, hang
from gt_control.auto_calib import forward
from gt_control.robot import Stop
from gt_control.tool_pick import look_pose
from gt_control.tool_shoot import HOME

HUNG = (("hammer", [5, 6]),)          # 몽키는 8번. 렌치는 비켜 있다
THICK = 12.5


def turned(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def monkey(end=(400.0, 60.0), deg=-90.0):
    """end는 구멍이 있는 손잡이 끝, deg는 손잡이 끝 쪽 방향"""
    R = turned(deg)
    return [(np.array([*(np.array(end) + R[:2, :2] @ [-(a + b) / 2, 0]), TABLE + THICK / 2]), R, np.array([b - a, wide, THICK]) / 2)
            for a, b, wide in ((0, 105, 26), (105, 120, 36), (120, 174, 58))]


class SimDrop(SimReturn):
    def __init__(self, parts, eyes, others=(), hole=True, hung=HUNG, **kw):
        Sim.__init__(self, [BENCH, *parts, *others], thing=26.0, **kw)
        self.track, self.opened, self.parts, self.drawn = [], None, parts, hole
        self.setup("monkey_wrench", [8], LAYOUT1, hung)
        self.eyes = eyes and FakeEyes(self, *eyes)

    def look(self, note):
        """책상은 밝은 회색, 공구는 청록색. 구멍은 윗면과 바닥의 물방울이 겹친 곳으로 책상이 비친다"""
        bgr, dep, q = super().look(note)
        T, (centre, R, half) = self.camera(self.q), self.parts[0]
        for outline in [p for _, _, p in FakeEyes(self, ("", self.parts)).see(bgr)]:
            cv2.fillPoly(bgr, [np.int32(outline)], BODY)
        if self.drawn:
            masks = []
            for z in (TABLE + THICK, TABLE):
                xy = centre[:2] + (DROP + [half[0] - 11, 0]) @ R[:2, :2].T      # 둥근 끝이 손잡이 끝에서 6.6mm
                P = (np.c_[xy, np.full(len(xy), z)] - T[:3, 3]) @ T[:3, :3]
                m = np.zeros(bgr.shape[:2], np.uint8)
                cv2.fillPoly(m, [np.int32(np.rint(P[:, :2] / P[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]))], 1)
                masks.append(m > 0)
            bgr[masks[0]], bgr[masks[0] & masks[1]] = WALL, SHADE
        self.bgr = bgr
        return bgr, dep, q


@pytest.mark.parametrize("deg", [-90.0, 90.0])
def test_물방울_구멍을_찾아_무게중심_가까이를_잡고_거는_길을_낸다(deg):
    way = turned(deg)[:2, 0]
    end = np.array([400.0, 60.0]) + 60 * way
    parts = monkey(end, deg)
    f = SimDrop(parts, [("monkey_wrench", parts)])
    f.q = look_pose()                                          # 15cm 위에서 본다. 홈포즈에서는 화면에 다 안 들어온다
    _, dep, q = f.look("")
    f.shots = [(f.bgr, dep, q)]
    f.aim(dep, q)
    assert f.path is not None and f.steps and f.high == 0 and f.lean == 30
    spot = end - way * (6.6 - 1 + 6)                           # 둥근 끝에서 6mm 안쪽. 1mm는 실제 사진에 맞춘 보정(SHORT)
    assert np.linalg.norm(np.array(f.found.hole[:2]) - spot) < 1.5
    assert abs(np.linalg.norm(np.array(f.found.hole[:2]) - f.found.grasp.point) - 76) < 2
    last = [s for s in f.steps if s.name == "밀어 넣기"][-1].tool[:3, 3] - f.hooks[0][1]
    assert abs(last @ f.rack.r) < 1


def test_믿을_수_없으면_집지_않는다():
    parts = monkey()

    def refused(eyes, **kw):
        f = SimDrop(parts, eyes, answers=[""], **kw)
        with pytest.raises(Stop):
            f.run()
        return f.found is None and f.held is None and f.opened is None

    assert refused(None)                                                      # YOLO 없음
    assert refused([("wrench", parts)])                                       # 몽키를 못 찾음
    assert refused([("monkey_wrench", parts)], hole=False)                    # 구멍이 안 보임
    assert refused([("monkey_wrench", parts), ("monkey_wrench", parts)])      # 둘이면 고르지 않는다


def test_옆의_망치를_몽키로_보지_않는다():
    parts, other = monkey((400.0, 110.0), 90.0), hammer(at=np.array([520.0, 60.0]), deg=90.0)
    f = SimDrop(parts, [("hammer", other), ("monkey_wrench", parts)], others=other, answers=[""])
    try:
        f.run()
    except Stop:
        pass
    assert f.found is None or np.linalg.norm(np.array(f.found.hole[:2]) - [400.0, 98.0]) < 3


def test_여유가_등록한_값보다_작으면_막는다():
    f, tool = SimDrop(monkey(), None), hang.load(LAYOUT1)[1]["monkey_wrench"]
    assert 1.2 < f.margin < 2 and hang.leans(tool, f.hooks) == (30.0,)       # 덜 기울이면 여유가 모자라다
    assert not hang.fit({**tool, "hole": 11.0}, f.hooks).ok
    assert not hang.fit({k: v for k, v in tool.items() if k != "error"}, f.hooks).ok


def test_매달린_머리의_폭도_본다():
    tool = hang.load(LAYOUT1)[1]["monkey_wrench"]
    P, r = hang.solid(tool)
    assert np.abs(P[:, 0]).max() + r == pytest.approx(30) and 162 <= -P[:, 1].min() + r < 170
    P, r = hang.solid({k: v for k, v in tool.items() if k != "foot"})
    assert np.abs(P[:, 0]).max() < 15


class Walk(SimDrop):
    """맞추는 동안 손이 있던 자리를 적는다"""
    def __init__(self, answers):
        parts = monkey((400.0, 0.0), -90.0)
        super().__init__(parts, [("monkey_wrench", parts)], answers=["", *answers])      # 처음 한 번만 묻고 간다
        self.nonstop = False
        self.stops = []

    def ask(self, text, note, *_):
        if note.startswith("후크"):
            self.stops.append(forward(self.q)[-1][:3, 3])
        return super().ask(text, note)


def test_후크_앞에서_1mm씩_맞추고_끼운다():
    f = Walk(["66", "8", "x", "888888", "", "4", ""])       # 오른쪽 2, 위 1, 잘못 침, 너무 멀리, 맞음 / 왼쪽 1, 맞음
    assert f.run() is True and not f.answers and np.abs(f.q - HOME).max() < 0.1
    r, u, s = f.rack.r, f.rack.u, np.array(f.stops[-7:])        # 맞추면서 물은 일곱 번
    moved = [((b - a) @ r, (b - a) @ u) for a, b in zip(s, s[1:])]
    assert np.allclose(moved[0], (2, 0), atol=0.1) and np.allclose(moved[1], (0, 1), atol=0.1)
    assert np.allclose(moved[2:4], 0, atol=0.01)                # 잘못 친 것과 5mm를 넘는 것은 움직이지 않는다
    assert np.allclose(moved[5], (-1, 0), atol=0.1)
    plan = [p.q for p in f.steps if p.name == "내려 걸기"][-1]     # 맞춘 만큼 옮긴 자리에서 놓는다
    off = forward(f.opened)[-1][:3, 3] - forward(plan)[-1][:3, 3]
    assert f.tool["nudge"] == [4, -2]                           # 전에 맞춘 만큼에 이번에 맞춘 (1, 1)을 더한다
    assert np.allclose((off @ r, off @ u, off @ f.rack.n), (5, -1, 0), atol=0.1)


def test_기본은_맞추기를_묻지_않고_맞춘_자리에_건다():
    f = Walk([])
    f.nonstop = True
    assert f.run() is True and not f.answers and np.abs(f.q - HOME).max() < 0.1
    plan = [p.q for p in f.steps if p.name == "내려 걸기"][-1]
    off = forward(f.opened)[-1][:3, 3] - forward(plan)[-1][:3, 3]
    assert np.allclose((off @ f.rack.r, off @ f.rack.u), (4, -2), atol=0.1)


def test_맞추다_q를_누르면_끼우지_않고_든_채_멈춘다():
    f = Walk(["6", "q"])
    with pytest.raises(Stop, match="든 채"):
        f.run()
    assert f.opened is None and f.held


@pytest.mark.parametrize("args, nonstop", [([], True), (["--go"], True), (["--tune"], False), (["--step"], False)])
def test_tune을_붙일_때만_후크_앞에서_묻는다(monkeypatch, args, nonstop):
    seen = []

    class Fake(board_return.Return):
        def __init__(self, cfg):
            pass

        def run(self):
            seen.append(self.nonstop)

        def close(self):
            pass

    def no_eyes():
        raise board_return.NoEyes("시험")

    monkeypatch.setattr(board_return, "Return", Fake)
    monkeypatch.setattr(board_return, "ToolEyes", no_eyes)
    monkeypatch.setattr(board_return, "Web", lambda: None)
    monkeypatch.setattr(board_return.settings, "load", lambda: None)
    monkeypatch.setattr(sys, "argv", ["board_return", "run", "monkey_wrench", "8", "--scene", "layout1", "--hung", "hammer", "5", "6", *args])
    board_return.main()
    assert seen == [nonstop]


def test_맞춘_자리는_그_후크에서만_쓴다():
    f = SimDrop(monkey(), None)
    assert f.nonstop and f.tool["nudge"] == [4, -2]
    f.setup("monkey_wrench", [6], LAYOUT1)
    assert not f.nonstop and "nudge" not in f.tool


def test_기울여_건_공구를_똑바로_빼지_않는다():
    take = board_take.Take(dict(table_z=0.0))
    with pytest.raises(Stop, match="기울여서 빼는 길"):
        take.setup("monkey_wrench", [8], LAYOUT1)


def test_board_cycle도_느린_속도로_끼운다(monkeypatch):
    seen = []
    monkeypatch.setattr(board_return.Return, "follow", lambda self, path, note, speed=board_return.LINE: seen.append(speed))
    p = object.__new__(board_cycle.PutBack)
    p.held = 26.0
    p.follow([], "이동: 막대를 따라 끼우기", board_return.SLOW)
    p.follow([], "이동: 뒤로 빠지기")
    assert seen == [board_return.SLOW, board_return.LINE]


def test_옮긴_자리에서_홈으로_가는_길이_막히면_옮기지_않는다(monkeypatch):
    parts = monkey((400.0, 0.0), -90.0)
    f = SimDrop(parts, [("monkey_wrench", parts)])
    f.q = look_pose()
    _, dep, q = f.look("")
    f.shots = [(f.bgr, dep, q)]
    f.aim(dep, q)
    todo = f.steps[[s.name for s in f.steps].index("후크 앞"):]
    assert f.shifted(todo, np.array([4.0, -2.0])) is not None
    monkeypatch.setattr(f, "way_back", lambda *_: None)
    assert f.shifted(todo, np.array([4.0, -2.0])) is None
