import numpy as np
import pytest
from gt_control import hang
from gt_control.space import ARM_BALLS, body

from gt_ui import shell

needs_model = pytest.mark.skipif(not shell.skin(), reason="두산이나 OnRobot 모델이 설치되지 않음")


def test_no_model(monkeypatch):
    """모델이 없는 PC에서는 비워 보내고, 화면은 공을 그린다."""
    def missing(package):
        raise LookupError(package)
    monkeypatch.setattr(shell, "share", missing)
    assert shell.skin.__wrapped__() == b""
    monkeypatch.setattr(shell, "skin", lambda: b"")
    assert shell.pose([0, 0, 90, 0, 90, 0]) == b""


@needs_model
@pytest.mark.parametrize("q", [[0, 0, 90, 0, 90, 0], [30, -20, 100, 15, 60, -40]])
def test_matches_robot(q):
    """팔은 부딪힘 검사용 공 안에 들어오고, 손끝은 걸기에서 계산한 곳에 있다."""
    skin = np.frombuffer(shell.skin(), shell.CORNER)[::5]
    pose = np.frombuffer(shell.pose(q, 20), "<f4").reshape(13, 4, 4).transpose(0, 2, 1)
    P = np.einsum("nij,nj->ni", pose[skin["part"], :3, :3], skin["p"]) + pose[skin["part"], :3, 3]
    P, part = P * 1000, skin["part"]
    centers, radius = body(q, ARM_BALLS)
    arm = P[(part >= 1) & (part <= 5)]
    assert min(0, 2 - np.min([np.linalg.norm(arm - c, axis=1) - r for c, r in zip(centers, radius)], axis=0).max()) == 0
    hand = P[part >= 7]
    assert max(np.linalg.norm(hand - p, axis=1).min() for p in hang.fingers(q, 20)) < 10
