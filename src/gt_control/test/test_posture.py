import numpy as np
import pytest

from gt_control import posture as p
from gt_control.auto_calib import forward
from gt_control.space import joints
from gt_control.tool_shoot import HOME

TABLE = 11.6


def test_빠른_계산이_원래_계산과_같음():
    for q in np.random.default_rng(0).uniform(-180, 180, (50, 6)):
        assert np.allclose(joints(q), forward(q), atol=1e-9)


def test_여덟_자세가_모두_같은_손_위치를_만듦():
    rng = np.random.default_rng(1)
    for _ in range(200):
        q = rng.uniform(-1, 1, 6) * [170, 90, 130, 170, 130, 170]
        if min(abs(q[2]), abs(q[4])) < 5:
            continue
        T = forward(q)[-1]
        found = p.solutions(T)
        assert len({name for name, _ in found}) == len(found) == 8
        assert all(np.allclose(forward(s)[-1], T, atol=1e-6) for _, s in found)
        assert any(np.abs(p.turn(q, s)).max() < 1e-3 for _, s in found)


def test_팔꿈치가_아래인_자세는_바닥에_닿아_버림():
    all_of_them = p.candidates(450, 0, 0, TABLE)
    down = [c for c in all_of_them if "팔꿈치 아래" in c[1]]
    assert down and all("바닥" in c[4] for c in down)
    name, above, grab = p.choose(450, 0, 0, TABLE)
    assert "팔꿈치 위" in name and p.floor_gap(grab, TABLE) >= p.FLOOR


@pytest.mark.parametrize("x, y, yaw", [(450, 0, 0), (350, -250, 60), (600, 200, 130), (250, 100, 90)])
def test_고른_자세는_손끝이_공구에_가고_내려가는_내내_안전(x, y, yaw):
    _, above, grab = p.choose(x, y, yaw, TABLE)
    tip = forward(grab)[-1] @ [0, 0, p.TCP_LENGTH + p.TIP, 1]
    assert np.allclose(tip[:3], [x, y, TABLE + 5], atol=0.01)
    close = forward(grab)[-1][:3, 0]                          # 손가락이 오므라드는 방향
    assert abs(abs(close @ [np.cos(np.radians(yaw)), np.sin(np.radians(yaw)), 0]) - 1) < 1e-6
    assert np.abs(above - grab).max() < 40                    # 조합이 바뀌지 않는다
    assert all(not p.problem(q, TABLE) for q in np.linspace(above, grab, 8))


def test_멀면_기울여서_잡고_못_닿으면_없다고_함():
    assert p.choose(760, 0, 0, TABLE, tilts=(0,)) is None
    assert "기울기" in p.choose(760, 0, 0, TABLE)[0]
    assert p.choose(1000, 0, 0, TABLE) is None


def test_손목이_덜_도는_쪽으로_잡음():
    now = np.array(HOME, float)
    _, above, _ = p.choose(450, 0, 170, TABLE, now=now)
    assert abs(p.turn(now[5], above[5])) < 90
