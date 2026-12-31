"""잰 자리들 가운데 무게중심에 가까운 곳부터 고르는지 본다."""
from types import SimpleNamespace

from gt_control.rack.hung_look import choices

NAN = float("nan")
SPOTS = ((40., 3., 13.), (60., 2., 14.), (72., 1., 15.))


def order(tool, middle=NAN, up=-2.):
    m = SimpleNamespace(up=up, roll=1., middle=middle, spots=SPOTS)
    return choices(m, dict(grip=70., width=16.) | tool, 17.)


def test_등록한_무게중심_면적_등록한_자리_순서로_기준을_씀():
    assert [g.grip for g in order({})] == [70, 58, 38]
    assert [g.grip for g in order({}, middle=42.)] == [38, 58, 70]
    assert [g.grip for g in order(dict(balance=85., top=26.), middle=42.)] == [58, 70, 38]
    assert order(dict(balance=85.), middle=42.)[0].grip == 38          # top이 없으면 면적으로


def test_등록한_자리에서는_등록한_폭():
    got = {g.grip: (g.side, g.width, g.depth) for g in order({})}
    assert got == {70: (1, 16, 17), 58: (2, 14, 17), 38: (3, 13, 17)}


def test_무거운_공구는_무게중심에서_먼_곳을_잡지_않음():
    heavy = dict(balance=66., top=26., weight=1000.)                   # 무게중심이 거는 점에서 40 아래
    assert [g.grip for g in order(heavy)] == [38]
    assert len(order(dict(heavy, weight=300.))) == 3
