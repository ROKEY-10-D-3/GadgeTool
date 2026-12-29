import numpy as np
import pytest

from gt_vision.grasp import CannotGrasp, holding, plan, to_plane

# 길이 300, 손잡이 폭 30, 머리 25 x 110인 망치. 머리는 +x 쪽이고 한쪽(장도리)이 더 길다
HAMMER = np.array([[0, -15], [275, -15], [275, -45], [300, -45], [300, 65], [275, 65], [275, 15], [0, 15]], float)
STICK = np.array([[0, -13], [328, -13], [328, 13], [0, 13]], float)


def place(shape, deg, at=(400, 50)):
    a = np.radians(deg)
    return shape @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + at


def off(a, b, turn):
    return abs((a - b + turn / 2) % turn - turn / 2)


@pytest.mark.parametrize('deg', range(0, 360, 15))
def test_어떻게_놓여도_같은_곳을_잡음(deg):
    g = plan(place(HAMMER, deg))
    assert off(g.handle_deg, deg, 360) < 1.5
    assert off(g.close_deg, deg + 90, 180) < 1.5
    assert abs(g.width - 30) < 2 and abs(g.length - 300) < 4
    assert np.linalg.norm(np.array(g.point) - place(np.array([[255, 0]]), deg)[0]) < 4


@pytest.mark.parametrize('deg', [10, 130, 250])
def test_저장한_비율로_잡음(deg):
    g = plan(place(HAMMER, deg), ratio=0.4)
    assert np.linalg.norm(np.array(g.point) - place(np.array([[180, 0]]), deg)[0]) < 4


def test_윤곽이_거칠어도_크게_벗어나지_않음():
    rng = np.random.default_rng(0)
    corners = np.vstack([HAMMER, HAMMER[:1]])
    line = np.vstack([np.linspace(p, q, 40, endpoint=False) for p, q in zip(corners, corners[1:])])
    for deg in (20, 200):
        g = plan(place(line + rng.normal(0, 1, line.shape), deg), ratio=0.3)
        assert np.linalg.norm(np.array(g.point) - place(np.array([[210, 0]]), deg)[0]) < 5


def test_머리가_없으면_가운데만_잡음():
    assert np.allclose(plan(place(STICK, 30)).point, place(np.array([[164, 0]]), 30)[0], atol=2)
    with pytest.raises(CannotGrasp):
        plan(STICK, ratio=0.2)


def test_못_잡을_것은_거절():
    with pytest.raises(CannotGrasp):
        plan(HAMMER, ratio=0.04)             # 머리는 폭이 110이라 들어가지 않는다
    with pytest.raises(CannotGrasp):
        plan(np.array([[0, 0], [50, 0], [50, 50], [0, 50]]))


def tops(shape, tall):
    """윤곽 안을 2mm마다 채운 윗면의 점들. tall(x)는 그 자리의 높이"""
    x, y = np.meshgrid(np.arange(shape[:, 0].min(), shape[:, 0].max(), 2), np.arange(-60, 60, 2))
    return np.c_[x.ravel(), y.ravel(), [tall(v) for v in x.ravel()]]


# 2026-12-28에 놓친 몽키스패너처럼 가운데에서 손잡이(폭 30)가 끝나고 가는 목(폭 14)이 시작하는 공구
WRENCH = np.array([[0, -15], [100, -15], [100, -7], [150, -7], [150, -20], [190, -20], [190, 20], [150, 20],
                   [150, 7], [100, 7], [100, 15], [0, 15]], float)


@pytest.mark.parametrize('deg', [0, 75, 200, 310])
def test_폭이_바뀌는_가운데_대신_넓게_닿는_손잡이를_잡음(deg):
    t = tops(WRENCH, lambda x: 17 if x < 100 else 9)
    g = plan(place(WRENCH, deg), tops=np.c_[place(t[:, :2], deg), t[:, 2]])
    x = (np.array(g.point) - (400, 50)) @ [np.cos(np.radians(deg)), np.sin(np.radians(deg))]
    assert 70 < x < 90 and abs(g.width - 30) < 2       # 손끝 면(앞뒤 10mm)이 모두 손잡이 위에 있다


def test_폭이_같으면_높은_쪽을_고르게_고르면_가운데를_잡음():
    assert plan(STICK, tops=tops(STICK, lambda x: 20 if x > 180 else 8)).point[0] > 185
    assert abs(plan(STICK, tops=tops(STICK, lambda x: 15)).point[0] - 164) < 3


def test_손끝보다_낮은_공구는_닿을_자리가_없다고_거절():
    with pytest.raises(CannotGrasp):
        plan(STICK, tops=tops(STICK, lambda x: 3))


@pytest.mark.parametrize('deg', [0, 75, 200])
def test_정한_쪽으로_넓게_닿는_데까지만_감(deg):
    t = tops(WRENCH, lambda x: 17 if x < 100 else 6)
    P, up = place(WRENCH, deg), np.c_[place(t[:, :2], deg), t[:, 2]]
    way = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    where = lambda g: (np.array(g.point) - (400, 50)) @ way - 95      # 길이의 가운데가 95
    assert abs(where(plan(P, tops=up, at=(-40, deg))) + 40) < 2
    assert -30 < where(plan(P, tops=up, at=(40, deg))) < 10          # 목은 낮아서 손잡이 끝까지만 간다
    g = plan(P, tops=up, at=(-40, deg + 180))                         # 기준 방향이 반대면 반대쪽을 잡고 그 방향을 지킨다
    assert where(g) > -30 and abs((g.handle_deg - deg) % 360 - 180) < 2 and not g.head


@pytest.mark.parametrize('deg', [0, 70, 200])
def test_정한_사이에서만_넓게_닿는_곳을_고름(deg):
    """가운데(150)에서 머리 쪽 80~120은 망치 손잡이, 125부터는 넓은 머리다."""
    up = tops(HAMMER, lambda x: 25)
    P, up = place(HAMMER, deg), np.c_[place(up[:, :2], deg), up[:, 2]]
    a = np.radians(deg)

    def where(g):
        return (np.array(g.point) - place(np.array([[150, 0]], float), deg)[0]) @ [np.cos(a), np.sin(a)]
    for goal, within in ((-40, (-55, -25)), (60, (45, 75)), (60, (62, 75)), (150, (-20, 100))):
        got = where(plan(P, tops=up, at=(goal, deg), within=within))
        assert within[0] - 1.5 <= got <= within[1] + 1.5 and abs(got - np.clip(goal, *within)) < 3
    with pytest.raises(CannotGrasp):
        plan(P, tops=up, at=(148, deg), within=(145, 155))


def test_폭으로_잡았는지_판단():
    g = plan(HAMMER)
    assert holding(29, g) and not holding(g.close_to, g) and not holding(60, g)


def test_픽셀을_책상_좌표로():
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
    T = np.diag([1.0, -1, -1, 1])            # 500mm 위에서 똑바로 내려다봄
    T[:3, 3] = 400, 0, 500
    assert np.allclose(to_plane([[320, 240], [440, 240], [320, 360]], K, T, 20), [[400, 0], [496, 0], [400, -96]])
