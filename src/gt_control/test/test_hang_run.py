"""집기부터 걸기까지 이은 길. 계산만 확인하고 로봇은 쓰지 않는다."""
import os

import numpy as np
import pytest

from gt_control.rack import hang, hang_run as r
from gt_control.common.auto_calib import forward
from gt_control.common.robot import Stop

SCENE = os.path.join(os.path.dirname(__file__), "scene")


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv("GT_RULER_CONFIG", os.path.join(os.path.dirname(__file__), "../../gt_bringup/config/ruler_hold.yaml"))


@pytest.mark.parametrize("head, most", [(-90, 160), (-45, 190), (90, 300)])
def test_끊김_없이_집어서_걺(head, most):
    moves, how = r.prepare("hammer", [2, 3], (420, 60), head, SCENE)
    assert [m.name for m in moves] == ["공구 위로", "내려가 집기", "들기", "후크 앞으로", "막대를 따라 밀어 넣기", "내려 걸기", "놓고 뒤로 빠지기", "홈포즈로"]
    for a, b in zip(moves, moves[1:]):
        assert np.allclose(a.path[-1], b.path[0], atol=1e-6)
    assert ("카메라 위" in how) == (head == 90)                # 머리가 걸이판 쪽이면 카메라를 아래로 할 때 훨씬 덜 돈다
    go = moves[3].path
    assert np.abs(np.diff(go, axis=0)).sum() < most
    assert [m.name for m in moves if m.width is not None] == ["공구 위로", "내려가 집기", "내려 걸기"]
    for m in moves:
        if m.straight:                                       # 잇달아 지나는 자세라 촘촘하고, 한 번에 보낼 수 있는 수를 넘지 않는다
            hand = np.array([forward(q)[-1][:3, 3] for q in m.path])
            assert 3 <= len(m.path) <= 100 and np.abs(np.diff(m.path, axis=0)).max() < 6
            assert np.linalg.norm(np.diff(hand, axis=0), axis=1).max() < 9


def test_번호는_왼쪽부터이고_맞지_않으면_이유를_알려_줌():
    for tool, hooks, why in (("hammer", [1, 2], "걸 수 없습니다"), ("hammer", [2], "두 개"), ("wrench", [1, 2], "하나"), ("saw", [1], "공구는"),
                             ("hammer", [2, 4], "1~3번"), ("wrench", [1], "받침")):
        with pytest.raises(Stop, match=why):
            r.prepare(tool, hooks, (420, 60), -90, SCENE)


def test_후크_id와_이름도_번호와_같은_자리():
    _, hooks, _, others, _ = r.choose("hammer", ["r2c17-18", "2행 15-16열"], SCENE, [("wrench", ["r2c9-10"])])
    _, expected, _, hung, _ = r.choose("hammer", [2, 3], SCENE, [("wrench", [1])])
    assert [h[0] for h in hooks] == [h[0] for h in expected]
    assert len(others) == 1 and all(np.allclose(a, b) for a, b in zip(others[0], hung[0]))
    with pytest.raises(Stop, match="이미"):
        r.choose("hammer", ["r2c15-16", 3], SCENE, [("wrench", [2])])
    with pytest.raises(Stop, match="후크"):
        r.choose("hammer", ["r2c15-16", "r2c17-98"], SCENE)
    with pytest.raises(Stop, match="알 수 없습니다"):
        r.choose("hammer", [2, 3], SCENE, [("wrench", ["없는 후크"])])


def test_닿지_않는_곳의_공구는_거절함():
    with pytest.raises(Stop):
        r.prepare("hammer", [2, 3], (1500, 60), -90, SCENE)


def test_얇은_렌치는_받쳐_띄우면_집어서_걺():
    with pytest.raises(Stop, match="--rest"):
        r.prepare("wrench", [1], (420, 60), -90, SCENE)
    moves, how = r.prepare("wrench", [1], (420, 60), -90, SCENE, rest=5.0)
    assert "카메라 아래" in how
    tool = hang.load(SCENE)[1]["wrench"]
    F = forward(moves[1].path[-1])[-1]
    tip = F[2, 3] - (hang.TCP_LENGTH + hang.tip_length(tool["width"], 1.0))
    assert tip - 11.6 == pytest.approx(5 + tool["thick"] - 5, abs=0.2)           # 받침 5, 윗면에서 5만큼 물었다


def test_받침이_낮거나_잘못되면_거절함():
    for rest, why in ((0.5, "얕게"), (-4.0, "0보다")):
        with pytest.raises(Stop, match=why):
            r.prepare("wrench", [1], (420, 60), -90, SCENE, rest=rest)


def test_이미_걸린_공구를_피함():
    with pytest.raises(Stop, match="이미 hammer"):
        r.prepare("wrench", [2], (420, 60), -90, SCENE, rest=5.0, hung=[("hammer", [2, 3])])
    with pytest.raises(Stop, match="알 수 없습니다"):
        r.prepare("wrench", [1], (420, 60), -90, SCENE, rest=5.0, hung=[("hammer", [2])])
    assert r.prepare("wrench", [1], (420, 60), -90, SCENE, rest=5.0, hung=[("hammer", [2, 3])])[0]
