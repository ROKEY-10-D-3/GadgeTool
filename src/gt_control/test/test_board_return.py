"""board_return: 가상 작업장에서 망치를 찾아 집고 거는 것까지 돌려 본다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import os

import numpy as np
import pytest
from test_scene_scan import BENCH
from test_tool_pick import Sim, hammer

from gt_control import board_return as br
from gt_control import hang
from gt_control.auto_calib import forward
from gt_control.robot import Stop
from gt_control.tool_shoot import HOME

SCENE = os.path.join(os.path.dirname(__file__), "../../../docs/scene")


class SimReturn(br.Return, Sim):
    drop = False

    def __init__(self, *a, hung=(), **kw):
        Sim.__init__(self, *a, **kw)
        self.track, self.opened = [], None
        self.setup("hammer", [2, 3], SCENE, hung)

    def start_spline(self, path, seconds):
        assert 2 <= len(path) <= 100
        self.track += list(path)
        self.q = np.array(path[-1])

    def start_joint(self, goal, vel):
        super().start_joint(goal, vel)
        if self.drop and self.held:                      # 옮기다가 떨어뜨린다
            self.got = False

    def move(self, width, force):
        if self.track and self.opened is None:           # 걸고 벌리는 순간
            self.opened, self.got = self.q.copy(), False
            self.opening = width
            return
        super().move(width, force)

    def width(self):
        return self.opening if self.opened is not None else super().width()


def world(deg=-90.0):
    return [BENCH, *hammer(at=np.array([400.0, 40.0]), deg=deg, width=18.0, thick=20.0)]


@pytest.mark.parametrize("deg", [-90.0, 90.0])
def test_찾아서_집고_걸고_홈으로_옴(deg):
    f = SimReturn(world(deg), answers=[""] * 5, thing=18.0)
    assert f.run() is True
    assert np.abs(f.q - HOME).max() < 0.1 and not f.answers
    a = np.radians(deg)
    end = np.array([400.0, 40.0]) + 95 * np.array([np.cos(a), np.sin(a)])        # 진짜 머리 끝
    assert abs(np.linalg.norm(end - f.found.grasp.point) - (br.TALL + br.GRIP)) < 8
    # 놓는 순간 머리 밑면이 두 후크의 가운데 위 조금 높은 곳에 있다
    tool = {**f.tool, "width": f.found.grasp.width, "grip": np.linalg.norm(end - f.found.grasp.point) - br.TALL}
    spot = hang.held(f.opened, tool, f.camera_up)[:3, 3]
    off = spot - np.mean([h[1] for h in f.hooks], 0)
    assert abs(off @ f.rack.r) < 3 and 0 < off @ f.rack.u - hang.ROD / 2 < 14
    assert forward(f.opened)[-1][:3, 2] @ f.rack.n < -0.98


def test_든_채_떨어뜨리면_멈춤():
    f = SimReturn(world(), answers=[""] * 5, thing=18.0)
    f.drop = True
    with pytest.raises(Stop, match="놓쳤"):
        f.run()
    assert not f.track                                   # 걸이판 쪽으로 밀어 넣지 않는다


def test_못_잡으면_걸러_가지_않음():
    f = SimReturn(world(), answers=[""] * 5, thing=0.0)
    with pytest.raises(Stop, match="잡지 못"):
        f.run()
    assert not f.track


@pytest.mark.parametrize("answers", [["q"], ["", "q"]])
def test_그만두면_집지_않고_홈으로(answers):
    f = SimReturn(world(), answers=answers, thing=18.0)
    assert f.run() is False
    assert not f.log and np.abs(f.q - HOME).max() < 0.1


def test_머리에_바짝_잡으면_걸_수_없음(monkeypatch):
    monkeypatch.setattr(hang, "TURNS", (0,))
    monkeypatch.setattr(hang, "BEFORE", (20.0,))
    f = SimReturn(world(), thing=18.0)
    f.from_head, f.q = br.TALL + 30.0, br.look_pose()
    f.begin()
    with pytest.raises(Stop):
        f.aim(f.look("")[1], f.q)
    assert f.steps is None


def test_망치만_받음():
    f = SimReturn(world())
    with pytest.raises(Stop, match="망치"):
        f.setup("wrench", [1], SCENE)
    with pytest.raises(Stop, match="이미"):
        f.setup("hammer", [2, 3], SCENE, [("wrench", [2])])
