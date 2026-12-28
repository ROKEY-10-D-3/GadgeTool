"""집기부터 걸기까지 이은 길. 계산만 확인하고 로봇은 쓰지 않는다."""
import os

import numpy as np
import pytest

from gt_control import hang, hang_run as r
from gt_control.auto_calib import forward
from gt_control.robot import Stop

SCENE = os.path.join(os.path.dirname(__file__), "../../../docs/scene")


@pytest.fixture(autouse=True)
def config(monkeypatch):
    monkeypatch.setenv("GT_RULER_CONFIG", os.path.join(os.path.dirname(__file__), "../../gt_bringup/config/ruler_hold.yaml"))


@pytest.mark.parametrize("head, most", [(-90, 160), (-45, 190), (90, 300)])
def test_끊김_없이_집어서_걺(head, most):
    moves, how = r.prepare("hammer", [2, 3], (420, 60), head, SCENE)
    assert [m.name for m in moves] == ["공구 위로", "내려가 집기", "들기", "후크 앞으로", "막대를 따라 밀어 넣기", "내려 걸기", "놓고 뒤로 빠지기", "홈포즈로"]
    for a, b in zip(moves, moves[1:]):
        assert np.allclose(a.path[-1], b.path[0], atol=1e-6)
    assert "카메라 위" in how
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


def test_닿지_않는_곳의_공구는_거절함():
    with pytest.raises(Stop):
        r.prepare("hammer", [2, 3], (1500, 60), -90, SCENE)
