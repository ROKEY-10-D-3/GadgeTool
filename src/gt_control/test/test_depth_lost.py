from types import SimpleNamespace
from unittest.mock import Mock, mock_open

import numpy as np
import pytest

from gt_control.ruler import ruler_hold as rl, ruler_hover as rh
from gt_control.common import tool_shoot as ts
from gt_control.common.robot import Stop


@pytest.fixture
def bgr(monkeypatch):
    monkeypatch.setattr(rh.cv2, "imshow", Mock())
    monkeypatch.setattr(rh.cv2, "waitKey", lambda ms: -1)
    return np.zeros((16, 16, 3), np.uint8)


@pytest.mark.parametrize("kind", [ts.Shoot, rh.Hover])
@pytest.mark.parametrize("case", ["이동 중 끊김", "두 장 뒤 회복", "출발 전 회복", "Esc", "출발 전 끊김", "오래된 깊이", "검사 안 함"])
def test_이동_중_깊이(monkeypatch, bgr, kind, case):
    h = kind.__new__(kind)
    now = 10.0
    goal = [0, 0, 10, 0, 0, 0]
    h.robot = Mock(push=lambda: np.zeros(3), busy=lambda: False,
                   posx=lambda: goal if now >= 10.5 else [0] * 6)
    h.state, h.hand, h.on_ruler = Mock(), Mock(return_value=False), Mock(return_value=False)
    h.what, h.target, h.angle = "", goal, 0
    h.web, h.pen, h.eyes = None, SimpleNamespace(write=lambda img, text: img), SimpleNamespace(items=[])
    if kind is ts.Shoot:
        start, move = h.robot.start_line, h.go
        note = "촬영" if case == "검사 안 함" else "이동"
    else:
        start, move = h.robot.call, h.move
        note = "GOING BACK" if case == "검사 안 함" else "MOVING DOWN"
    monkeypatch.setattr(ts if kind is ts.Shoot else rh, "time", SimpleNamespace(monotonic=lambda: now))
    dep = np.ones((16, 16), np.uint16)

    def frame():
        nonlocal now
        if not start.called:
            assert case != "검사 안 함"
            if case in ("출발 전 회복", "Esc", "출발 전 끊김", "오래된 깊이"):
                now += 0.0625
                if now == 10.0625 and case != "오래된 깊이":
                    return now, bgr, None
            return now - (case == "오래된 깊이"), bgr, None if case == "출발 전 끊김" else dep
        if case == "출발 전 회복":
            assert now >= 10.125
        now += 0.0625
        return now, bgr, dep if case == "출발 전 회복" or (case == "두 장 뒤 회복" and now > 10.125) else None

    h.ros = SimpleNamespace(frame=frame)
    if case == "Esc":
        monkeypatch.setattr(rh.cv2, "waitKey", Mock(side_effect=[-1, 27]))
        with pytest.raises(Stop, match="Esc"):
            move(goal, note)
        start.assert_not_called()
        h.robot.stop.assert_called_once()
    elif case in ("두 장 뒤 회복", "출발 전 회복", "검사 안 함"):
        move(goal, note)
        start.assert_called_once()
        h.robot.stop.assert_not_called()
        assert h.hand.called == (case != "검사 안 함")
    else:
        with pytest.raises(Stop, match="깊이 영상") as error:
            move(goal, note)
        assert type(error.value) is Stop
        assert start.called == (case == "이동 중 끊김")
        assert now == 10.25
        h.robot.stop.assert_called_once()


def test_누르는_중_깊이가_끊겨도_놓고_올라옴(monkeypatch, bgr):
    h = rl.Hold.__new__(rl.Hold)
    h.eyes, h.ros = SimpleNamespace(items=[]), SimpleNamespace(frame=lambda: (0, bgr, None))
    h.goal, h.table_z = [0, 0, 10, 0, 0, 0], 0
    h.gripper, h.tip = Mock(), lambda width: 0
    h.robot = Mock(push=lambda: np.zeros(3), busy=lambda: False)
    h.robot.posx.side_effect = lambda: h.goal if h.robot.call.called else [0] * 6
    h.state, h.lower, h.rest = Mock(), Mock(return_value=True), Mock(return_value=np.zeros((10, 3)))
    h.force, h.let_go = Mock(return_value=(np.zeros(3), 0)), Mock(return_value=True)
    monkeypatch.setattr(rl, "open", mock_open(), raising=False)
    monkeypatch.setattr(rh, "note", Mock())
    monkeypatch.setattr(rl.sys, "stdin", Mock(isatty=lambda: False))
    h.hold()
    h.let_go.assert_called_once()
    h.robot.call.assert_called_once()
    assert h.robot.call.call_args.kwargs["pos"] == h.goal
    h.robot.stop.assert_not_called()
