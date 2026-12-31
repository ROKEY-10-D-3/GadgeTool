"""holder_put: 가상 작업장에서 드라이버와 쇠줄을 찾아 집고 꽂이에 넣는 것까지 돌려 본다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import os

import numpy as np
import pytest
from test_board_return import FakeEyes
from test_scene_scan import BENCH, TABLE, render
from test_tool_pick import Sim

from gt_control.holder import holder_put
from gt_control.common.auto_calib import forward
from gt_control.common.grasp import tip_length
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import HOME, TCP_LENGTH

SCENE = os.path.join(os.path.dirname(__file__), "../../../docs/scene")
SPOT = np.array([400.0, 40.0])


def tool(name, deg, at=SPOT):
    """손잡이(+x 쪽)와 가는 날로 된 공구. at은 공구 길이의 가운데"""
    a, length = np.radians(deg), holder_put.LENGTH[name]
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    grip, out = 85.0, []
    for x, size in ((length / 2 - grip / 2, (grip, 24, 20)), (-grip / 2, (length - grip, 12, 14))):
        out.append((np.array([*(at + R[:2, :2] @ [x, 0]), TABLE + size[2] / 2]), R, np.array(size) / 2))
    return out


class SimPut(holder_put.Put, Sim):
    ask = Sim.ask
    got = False
    clients = {}
    push_at = None

    def __init__(self, name, deg, answers=("",), seen=None, more=()):
        """more: 책상에 같이 놓인 [(이름, 상자들)]"""
        every = [(seen or name, tool(name, deg)), *more]
        Sim.__init__(self, [BENCH, *(b for _, parts in every for b in parts)], answers=answers, thing=24.0)
        self.track, self.drops, self.limits = [], [], []
        self.home_first, self.leaving = True, lambda: None
        self.begun = True                                    # main이 run에서 하는 대로다. 3초 알리고 바로 움직인다
        self.eyes = FakeEyes(self, *every)
        self.handles = [parts[0] for _, parts in every]
        self.setup(SCENE)

    def look(self, note):
        """손잡이만 어둡게 칠한 사진"""
        bgr, dep, q = super().look(note)
        for h in self.handles:
            bgr[render(self.camera(q), [h], step=2) > 0] = 60
        self.bgr = bgr
        return bgr, dep, q

    def start_spline(self, path, seconds):
        assert 2 <= len(path) <= 100
        self.limits.append(self.push_limit)
        if self.push_at is not None and self.held:
            self.q = np.array(path[self.push_at])
            raise Stop("평소보다 큰 힘이 걸렸습니다.")
        self.track += list(path)
        self.q = np.array(path[-1])

    def move(self, width, force):
        if self.got and width > self.opening and self.tip() > 60:     # 책상이 아니라 칸에서 벌린다
            self.drops.append(self.q.copy())
            self.got = False
        super().move(width, force)

    def pick_up(self):
        super().pick_up()
        self.grabbed = np.array(self.posx()[:2])


@pytest.mark.parametrize("name, deg", [("screwdriver", 0.0), ("screwdriver", 135.0), ("file", 90.0), ("file", 250.0)])
def test_집어서_칸에_세워_넣고_홈으로_옴(name, deg):
    f = SimPut(name, deg)
    assert f.run([name]) is True
    assert np.abs(f.q - HOME).max() < 0.1 and not f.answers      # 칸 위에서 꼭 한 번 물었다
    assert f.limits[0] == holder_put.PUSH and f.limits[1] == f.push_limit != holder_put.PUSH

    a = np.radians(deg)
    end = SPOT + holder_put.LENGTH[name] / 2 * np.array([np.cos(a), np.sin(a)])      # 진짜 손잡이 끝
    tail = np.linalg.norm(end - f.grabbed)
    assert abs(tail - holder_put.TAIL) < 6
    slot, F = f.slots[holder_put.PLACE[name]], forward(f.drops[0])[-1]
    held = F[:3, 3] + F[:3, 2] * (TCP_LENGTH + tip_length(24, 1.0) - 10)
    tip, top = held - F[:3, 1] * (holder_put.LENGTH[name] - tail), held + F[:3, 1] * tail
    assert top[2] > slot.center[2] + 10 > tip[2] + 60            # 손잡이는 위, 날 끝은 칸 안 깊이
    assert tip[2] > slot.center[2] - slot.depth + 2
    assert (np.abs(tip - slot.center)[:2] < np.array(slot.inner) / 2 - 6).all()


@pytest.mark.parametrize("deg, away", [(90.0, (120.0, 0.0)), (0.0, (0.0, 110.0)), (0.0, (0.0, -110.0))])
def test_둘_다_차례로_넣음(deg, away):
    f = SimPut("screwdriver", deg, answers=("", ""), more=[("file", tool("file", deg, SPOT + away))])
    assert f.run(["screwdriver", "file"]) is True
    assert len(f.drops) == 2 and np.abs(f.q - HOME).max() < 0.1 and not f.answers
    x = [(forward(q)[-1][:3, 3] + forward(q)[-1][:3, 2] * TCP_LENGTH)[0] for q in f.drops]
    assert abs(x[0] - f.slots[2].center[0]) < 25 and abs(x[1] - f.slots[1].center[0]) < 25


def test_칸_위에서_멈추면_놓지_않고_끝냄():
    f = SimPut("screwdriver", 0.0, answers=("q",))
    with pytest.raises(Stop, match="공구를 든 채"):
        f.run(["screwdriver"])
    assert not f.drops and not f.track and f.held is not None


def test_넣다가_힘이_걸리면_벌리지_않음():
    f = SimPut("screwdriver", 0.0)
    f.push_at = 3
    with pytest.raises(Stop, match="넣다가 멈췄습니다"):
        f.run(["screwdriver"])
    assert not f.drops and f.push_limit != holder_put.PUSH


def test_손잡이는_폭이_아니라_어두운_쪽():
    img = np.full((200, 400, 3), 130, np.uint8)
    img[80:110, 250:350] = 50                                # 쇠줄: 날과 손잡이의 폭이 같다
    line = [[50, 80], [350, 80], [350, 110], [50, 110]]
    grip, tip = holder_put.handle_end(img, line)
    assert grip[0] > 330 and tip[0] < 70
    with pytest.raises(Stop, match="가리지 못했습니다"):
        holder_put.handle_end(np.full((200, 400, 3), 130, np.uint8), line)


def test_YOLO가_다른_공구라고_하면_움직이지_않음():
    f = SimPut("screwdriver", 0.0, seen="file")
    with pytest.raises(Stop, match="찾지 못했습니다"):
        f.check(["screwdriver"])
    assert f.moves == 0 and not f.log


def test_check는_움직이지_않음():
    f = SimPut("file", 90.0, answers=())
    f.check(["file"])
    assert f.put is not None and np.allclose(f.q, HOME) and f.moves == 0 and not f.log and not f.track


@pytest.mark.parametrize("words, jobs", [([], ["screwdriver", "file"]), (["쇠줄"], ["file"]), (["file", "드라이버"], ["screwdriver", "file"])])
def test_명령(monkeypatch, words, jobs):
    from unittest.mock import Mock
    p = Mock()
    monkeypatch.setattr(holder_put, "Put", lambda cfg: p)
    monkeypatch.setattr(holder_put, "ToolEyes", Mock())
    monkeypatch.setattr(holder_put.settings, "load", dict)
    monkeypatch.setattr("signal.signal", lambda *_: None)
    monkeypatch.setattr("sys.argv", ["holder_put", "check", *words])
    holder_put.main()
    p.check.assert_called_once_with(jobs)
    p.run.assert_not_called()
