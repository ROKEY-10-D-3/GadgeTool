"""롱노즈를 한쪽 손잡이로 집어 8번 후크에 거는 것까지 가상 작업장에서 돌려 본다. 진짜 로봇은 쓰지 않는다."""
import io

import numpy as np
import pytest
from gt_vision import plier
from test_board_return import SimReturn
from test_pick_pliers import AT, Dark, longnose, outline, turn
from test_scene_scan import BENCH, TABLE

from gt_control.rack import board_return as br
from gt_control.rack import hang
from gt_control.common.auto_calib import forward
from gt_control.rack.hang_run import choose, scene_dir
from gt_control.common.robot import Stop
from gt_control.pick.tool_pick import ABOVE
from gt_control.common.tool_shoot import HOME


class SimPliers(Dark, SimReturn):
    def setup(self, *_):
        super().setup("long_nose", [8], scene_dir(), getattr(self, "near", ()))


def test_후크가_받칠_곳은_두_손잡이의_한가운데():
    for deg in (0, 70, 200):
        s = plier.seat(outline() @ turn(deg).T + AT)
        x, y = turn(deg).T @ (np.array(s.point) - AT)
        assert abs(x) < 1 and -4 < y < 4                    # 관절 막대의 아랫면은 -1이다
        assert np.array(s.way) @ turn(deg) @ [0, 1] > 0.999
        assert 15 < s.gap < 32


@pytest.mark.parametrize("deg", [180, 90])
def test_집어서_8번에_걸고_홈으로_옴(deg):
    f = SimPliers([BENCH, *longnose(deg)], answers=[""], thing=12.0)
    assert f.run() is True
    assert np.abs(f.q - HOME).max() < 0.1 and not f.answers
    # 놓는 순간 진짜 공구의 자리. 집은 순간의 손과 공구의 관계를 그대로 옮긴다
    T = np.eye(4)
    T[:2, 1] = turn(deg) @ [0, 1]
    T[:3, 2] = 0, 0, 1
    T[:3, 0] = np.cross(T[:3, 1], T[:3, 2])
    T[:3, 3] = *(AT + turn(deg) @ [0, -1]), TABLE + 6
    grab = f.steps[0].q                                      # 집은 자리에서 똑바로 든 자세
    lifted = T.copy()
    lifted[2, 3] += ABOVE
    now = forward(f.opened)[-1] @ np.linalg.inv(forward(grab)[-1]) @ lifted
    off = now[:3, 3] - f.hooks[0][1]
    assert abs(off @ f.rack.r) < 4                           # 후크가 두 손잡이 한가운데
    assert -1 < off @ f.rack.u - hang.ROD / 2 < 9            # 갈라진 곳이 막대 바로 위
    assert now[:3, 1] @ f.rack.u > 0.99                      # 날이 위로 똑바로
    assert hang.PLATE < off @ f.rack.n < hang.FLAT           # 꺾인 끝보다 안쪽


def test_들어가는_동안_후크가_손잡이에_안_닿음():
    tool, hooks, rack, _, _ = choose("long_nose", [8], scene_dir())
    P, r = hang.solid(tool)
    rod = hang.rods(rack._replace(hooks=hooks))
    B = np.stack([rack.r, rack.u, rack.n])
    path = hang.points(tool, hooks, rack)
    for (_, a), (_, b) in zip(path, path[1:-1]):
        for t in np.linspace(0, 1, 20):
            Q = P @ B + a + (b - a) * t
            assert np.linalg.norm(Q[:, None] - rod[None], axis=2).min() - r - hang.ROD / 2 > 3


def test_망치가_5_6번에_있으면_날이_닿아_집지_않음():
    tool, hooks, rack, others, _ = choose("long_nose", [8], scene_dir(), [("hammer", [5, 6])])
    P, r = hang.hung(tool, hooks, rack)
    Q, w = others[0]
    assert np.linalg.norm(P[:, None] - Q[None], axis=2).min() - r - w < hang.BESIDE
    steps, _ = hang.plan(hang.nominal(tool), hooks, rack, TABLE, flips=(True,), others=others)
    assert steps is None


def test_틈이_좁으면_걸지_않음():
    tool, hooks, *_ = choose("long_nose", [8], scene_dir())
    assert hang.fit(tool, hooks).ok and not hang.fit({**tool, "gap": 12.0}, hooks).ok
    with pytest.raises(Stop, match="하나"):
        choose("long_nose", [7, 8], scene_dir())


def test_쥐는_힘을_바꾸면_그리퍼까지_전해짐(monkeypatch):
    sent = []
    monkeypatch.setattr(SimPliers, "move", lambda self, width, force: sent.append(force))
    monkeypatch.setattr(br.settings, "load", dict)
    monkeypatch.setattr(br, "Return", lambda cfg: SimPliers([BENCH]))
    monkeypatch.setattr(SimPliers, "got", False, raising=False)
    monkeypatch.setattr(SimPliers, "check", lambda self: self.fingers(30))
    monkeypatch.setattr(SimPliers, "close", lambda self: None)
    monkeypatch.setattr("signal.signal", lambda *_: None)
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    for extra in ([], ["--force", "30"]):
        monkeypatch.setattr("sys.argv", ["board_return", "check", "long_nose", "8", *extra])
        br.main()
    assert sent == [40, 30]


def test_깨진_글자가_섞인_q도_멈춤(monkeypatch):
    f = SimPliers([BENCH])
    monkeypatch.setattr("sys.stdin", io.StringIO("\ufffdq\nㅂ\n66\n\n"))
    assert [f.read_key() for _ in range(4)] == ["q", "q", "66", ""]


def test_빼는_길은_아직_없어_거절():
    from gt_control.rack.board_take import Take
    with pytest.raises(Stop, match="빼는 길"):
        Take({"table_z": TABLE + 31.0}).setup("long_nose", [8], scene_dir())
