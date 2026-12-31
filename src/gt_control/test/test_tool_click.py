"""영상 창을 클릭해 잡을 곳을 고른다. 진짜 로봇, 그리퍼, 카메라, 창은 쓰지 않는다."""
import cv2
import numpy as np
import pytest
from test_scene_scan import TABLE
from test_tool_pick import SPOT
from test_tool_tilt import TiltSim, quick  # noqa: F401

from gt_control.common import scene_scan
from gt_control.measure import tool_click as tc
from gt_control.pick import tool_pick as tp
from gt_control.measure import tool_tilt as tt


class Presses(TiltSim):
    """잡을 곳을 묻는 동안 clicks의 자리(공구 가운데에서 머리 쪽으로 mm, 옆으로 mm)를 차례로 누른 뒤 답한다."""

    def ask(self, text, note, draw=None):
        while self.choosing and self.clicks:
            along, side = self.clicks.pop(0)
            at = SPOT + along * self.way() + side * np.array([-self.way()[1], self.way()[0]])    # 망치의 가운데는 SPOT이다
            x, y = self.project(self.camera(self.q), [[*at, self.found.floor + self.found.top]])[0]
            self.mouse(cv2.EVENT_LBUTTONDOWN, round(x * tc.SHOWN), round(y * tc.SHOWN), 0, None)
            self.show(note)
            self.spots.append(float((np.array(self.found.grasp.point) - SPOT) @ self.way()))
        return super().ask(text, note, draw)


class ClickSim(tc.Click, Presses):
    begin = tt.Tilt.begin                                    # 진짜 창은 만들지 않는다

    def __init__(self, deg, clicks=(), answers=("", "")):
        super().__init__(deg, 0.02, answers=answers)
        self.clicks, self.spots, self.gripped = list(clicks), [], []

    def way(self):
        return np.array([np.cos(np.radians(self.deg)), np.sin(np.radians(self.deg))])

    def move(self, width, force):
        super().move(width, force)
        if self.got:
            self.gripped.append(float((np.array(self.posx()[:2]) - SPOT) @ self.way()))


@pytest.mark.parametrize("deg", [0, 30, 200])
@pytest.mark.parametrize("at", [-50, -20, 15])
def test_클릭한_자리를_잡음(deg, at):
    f = ClickSim(deg, [(at, 4)])
    f.run(1)
    assert abs(f.spots[0] - at) < 3 and len(f.gripped) == 1 and abs(f.gripped[0] - at) < 3


def test_다시_클릭하면_마지막_자리를_고르고_못_잡을_곳과_바깥은_무시함():
    f = ClickSim(0, [(-20, 0), (-45, 0), (-92, 0), (0, 60)], ["", "q"])
    f.run(1)
    assert np.allclose(f.spots, [-20, -45, -45, -45], atol=3)
    assert f.log == [] and not f.gripped                     # 클릭만으로는 잡으러 가지 않는다


def test_묻지_않을_때의_클릭은_버림():
    f = ClickSim(0)
    f.mouse(cv2.EVENT_LBUTTONDOWN, 300, 200, 0, None)
    assert f.clicked is None


def test_다음_번에도_고른_자리를_따라감():
    f = ClickSim(30, [(-40, 0)], ["", "", ""])
    f.run(2)
    assert np.allclose(f.gripped, [-40, -40], atol=3)


def test_클릭하지_않으면_스스로_고름():
    a, b = ClickSim(30), TiltSim(30, 0.02)
    a.run(1)
    b.q = tp.look_pose()
    g = tp.find(b.look("")[1], b.K, b.camera(b.q), TABLE, b.q).grasp
    assert abs((np.array(g.point) - SPOT) @ a.way() - a.gripped[0]) < 4


def test_새_자리도_앞의_자리도_안_되면_가지_않음(monkeypatch):
    f = ClickSim(0, answers=("", "", "q"))
    f.q = tp.look_pose()
    f.shots = [f.look("")]
    f.aim(*f.shots[0][1:])
    assert f.path is not None

    def no(*a, **k):
        raise tp.Stop("안 됨")
    monkeypatch.setattr(tc, "find", no)
    f.choose(f.project(f.camera(f.q), [[*SPOT, f.found.floor + f.found.top]])[0])
    assert f.path is None


def test_창에_보여_주는_배율이_같음():
    import inspect
    assert f"fx={tc.SHOWN}, fy={tc.SHOWN}" in inspect.getsource(scene_scan.Scan.show)


def test_명령(monkeypatch):
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    assert tt.parse(["run", "--click"]).click
    assert issubclass(tt.ClickTilt, tc.Click) and tt.ClickTilt.ask is tc.Click.ask and tt.ClickTilt.find is tc.Click.find
    for argv in (["run", "--click", "--at", "20"], ["run", "--click", "--points", "2"], ["run", "--click", "--web"]):
        with pytest.raises(SystemExit):
            tt.parse(argv)
    monkeypatch.setenv("SSH_CONNECTION", "1")
    with pytest.raises(SystemExit):
        tt.parse(["run", "--click"])
