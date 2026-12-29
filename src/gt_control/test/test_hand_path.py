import numpy as np
import pytest

from gt_control import hand_path as hp
from gt_control.hand_path import bt, hang

RACK, TOOLS = hang.load(bt.scene_dir())
PALM = (350, 155, 150)


@pytest.mark.parametrize("name, bite, at, deep", [("hammer", 70, 135, None), ("wrench", 45, 110, 0.0)])
def test_손잡이를_사람_쪽으로_건넨다(name, bite, at, deep):
    p = hp.plan(PALM, name, RACK, TOOLS, deep=deep)
    assert p.tool["grip"] == bite
    if deep is not None:
        assert p.tool["deep"] == deep
    assert np.allclose(hang.held(p.go[0], p.tool, False)[:2, 3], bt.MIDDLE[:2])
    assert np.allclose(p.flange, hang.forward(p.go[-1])[-1])
    assert np.allclose(p.flange[:3, 2], [0, 0, -1])
    T = hang.held(p.go[-1], p.tool, False)
    assert np.allclose(-T[:3, 1], [0, 1, 0])
    assert np.allclose(T[:2, 3] + [0, at], PALM[:2])
    assert T[2, 3] - p.tool["thick"] / 2 == pytest.approx(PALM[2] + 40)
    for width in (p.tool["width"], p.release):
        edge = hang.fingers(p.go[-1], width)[:, 1].max() + hang.FINGER
        assert PALM[1] - hp.HALF - edge == pytest.approx(p.clear)
    assert p.clear == 10.5 and p.release > p.tool["width"]
    assert np.allclose(p.go, p.back[::-1]) and p.seconds > 0


def test_구역_도달거리_옆_여유가_맞지_않으면_거절한다():
    with pytest.raises(bt.Stop, match="구역"):
        hp.plan((350, 230, 150), "hammer", RACK, TOOLS)
    with pytest.raises(bt.Stop, match="닿지"):
        hp.plan((600, 200, 200), "hammer", RACK, TOOLS)
    with pytest.raises(bt.Stop, match="옆 여유"):
        hp.plan(PALM, "wrench", RACK, TOOLS, grip=TOOLS["wrench"]["grip"])
