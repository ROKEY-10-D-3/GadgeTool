import os

import numpy as np
import pytest

from gt_control import hang as h
from gt_control.auto_calib import forward

RACK, TOOLS = h.load(os.path.join(os.path.dirname(__file__), "../../../docs/scene"))
BENT = [k for k in RACK.hooks if k[2] == "bent"]
STRAIGHT = [k for k in RACK.hooks if k[2] == "straight"]
CASES = [("wrench", BENT[:1]), ("wrench", STRAIGHT), ("wrench_small", STRAIGHT), ("hammer", sorted(BENT, key=lambda k: k[1] @ RACK.r))]


def test_축이_오른손_좌표이고_위를_향함():
    assert np.allclose(np.cross(RACK.r, RACK.u), RACK.n) and RACK.u[2] > 0.9
    assert RACK.r[0] < -0.9                                  # 로봇이 볼 때 오른쪽은 열 번호가 커지는 -x


def test_구멍_크기로_후크를_고름():
    assert h.fit(TOOLS["wrench"], BENT[:1]).ok
    assert not h.fit(TOOLS["wrench_small"], BENT[:1]).ok and h.fit(TOOLS["wrench_small"], STRAIGHT).ok
    need = TOOLS["wrench"]["hole"] - 2 * (h.fit(TOOLS["wrench"], STRAIGHT).margin - h.ERROR)       # 딱 맞는 구멍
    assert h.ROD + h.BOW + 2 * h.ERROR - 0.5 < need < h.ROD + h.BOW + 2 * h.ERROR + 0.5
    assert not h.fit({**TOOLS["wrench"], "hole": need - 0.1}, STRAIGHT).ok and h.fit({**TOOLS["wrench"], "hole": need + 0.1}, STRAIGHT).ok


def test_머리는_이웃한_두_후크에만_얹음():
    good = [p for p in h.pairs(TOOLS["hammer"], RACK) if h.fit(TOOLS["hammer"], p).ok]
    assert [[k[0] for k in p] for p in good] == [["3행 16-17열", "3행 18-19열"]]
    assert not h.fit({**TOOLS["hammer"], "right": 28.0}, good[0]).ok


@pytest.mark.parametrize("name, hooks", CASES)
def test_막대를_따라_들어가고_마지막에_막대에_얹힘(name, hooks):
    tool, spots = TOOLS[name], h.points(TOOLS[name], hooks, RACK)
    o, kinds, half = np.mean([k[1] for k in hooks], 0), [k[2] for k in hooks], tool["thick"] / 2
    end = max((h.REACH if k == "bent" else h.FLAT) for k in kinds) + h.ROD / 2
    P = [((p - o) @ RACK.n, (p - o) @ RACK.u) for _, p in spots]
    assert P[0][0] - half == pytest.approx(end + h.BEFORE[0]) and P[-2][0] - half == pytest.approx(h.PLATE + h.SPARE)
    for (d0, y0), (d1, y1) in zip(P[:-2], P[1:-1]):                       # 꺾은 길 위의 모든 곳에서 막대가 닿지 않는다
        for t in np.linspace(0, 1, 30):
            d, y = d0 + (d1 - d0) * t, y0 + (y1 - y0) * t
            low, high = h.through(tool, kinds, d)
            if d - half > end:
                continue
            if tool["way"] == "hole":
                assert min(y + tool["hole"] / 2 - high, low - (y - tool["hole"] / 2)) > h.ERROR - 1
            else:
                assert y - high > h.OVER - 1
    assert P[-1][1] == pytest.approx(h.ROD / 2 - (tool["hole"] / 2 if tool["way"] == "hole" else 0))
    assert len(spots) <= 7                                                # 멈추는 곳이 많지 않다


@pytest.mark.parametrize("name, hooks", CASES)
def test_관절각으로_되짚으면_공구가_그_자리에_있음(name, hooks):
    tool = TOOLS[name]
    steps, how = h.plan(tool, hooks, RACK, 11.6)
    assert steps, how
    assert "카메라 위" in how and "정면으로" in how
    assert list(dict.fromkeys(s.name for s in steps)) == ["후크 앞으로", "후크 앞", "밀어 넣기", "내려 걸기", "놓고 빠지기"]
    for s in steps:
        if s.tool is not None and s.held:
            assert np.allclose(h.held(s.q, tool, True), s.tool, atol=1e-3)
            assert forward(s.q)[-1][:3, 1] @ RACK.u > 0.99               # 카메라가 위
    q = np.array([s.q for s in steps])
    assert np.abs(np.diff(q, axis=0)).max() < 25 and (np.abs(q) <= h.RANGE).all()
    assert min(h.gap(p, RACK, h.rods(RACK)) for p in q) >= h.CLOSE
    assert np.allclose(steps[-1].tool[:3, 3], h.points(tool, hooks, RACK)[-1][1])
    start = [s.q for s in steps if s.name == "후크 앞으로"]
    hand = np.array([forward(p)[-1][:3, 3] for p in start])
    assert np.linalg.norm(np.diff(hand, axis=0), axis=1).sum() < 1.3 * np.linalg.norm(hand[-1] - hand[0])      # 팔을 휘두르지 않는다
    for p in start:
        assert min(h.tool_gap(h.held(p, tool, True), tool, RACK, h.rods(RACK))) >= h.TOOL_CLOSE - 1


def test_옆에_걸린_공구에_닿으면_걸지_않음():
    left, right = CASES[3][1]
    beside = h.hung(TOOLS["hammer"], [left, right], RACK)
    assert h.plan(TOOLS["wrench"], [left], RACK, 11.6)[0]
    steps, why = h.plan(TOOLS["wrench"], [left], RACK, 11.6, others=[beside])
    assert steps is None and why
    assert h.plan(TOOLS["wrench"], STRAIGHT, RACK, 11.6, others=[beside])[0]


def test_닿지_않는_곳은_이유를_알려_줌():
    far = [("먼 후크", STRAIGHT[0][1] + np.array([2000.0, 0, 0]), "straight")]
    steps, why = h.plan(TOOLS["wrench"], far, RACK, 11.6)
    assert steps is None and why


@pytest.mark.parametrize("name, hooks", CASES)
@pytest.mark.parametrize("flip", [False, True])
def test_집은_자세에서_잡은_거리와_카메라_방향을_되찾음(name, hooks, flip):
    tool = TOOLS[name]
    steps, how = h.plan(tool, hooks, RACK, 11.6, flips=(flip,))
    if steps is None:
        pytest.skip(how)
    q, spot = steps[-20].q, steps[-20].tool[:3, 3]
    held, up, side = h.carry(q, spot, {**tool, "grip": 0.0})
    assert held["grip"] == pytest.approx(tool["grip"], abs=1e-3) and up == flip and abs(side) < 1e-3
    assert h.carry(q, spot + 5 * h.forward(q)[-1][:3, 0], tool)[2] == pytest.approx(5)
