"""판과 공구를 카메라에 투영한다. 거는 점은 후크 막대 중심에서 따로 계산한다."""
from types import SimpleNamespace

import cv2
import numpy as np

from gt_control.hung_look import measure

R = SimpleNamespace(r=np.array([1., 0, 0]), u=np.array([0., -1, 0]), n=np.array([0., 0, -1]))
HOOKS = [(str(x), x*R.r, "bent") for x in (-25, 25)]
HAMMER = dict(way="head", left=37, right=33, neck=17, thick=25, width=16, grip=70)
WRENCH = dict(way="hole", hole=22.6, thick=7, width=13, grip=62)


def shot(side, roll=4, tool=HAMMER, cover=False, front=0):
    K = np.array([[950., 0, 480], [0, 950., 360], [0, 0, 1]])
    T = np.eye(4)
    T[:3, 3] = [70, 35, -400]
    image = np.full((720, 960, 3), 215, np.uint8)
    depth = np.full(image.shape[:2], 400, np.uint16)
    for x in range(15, 960, 60):
        for y in range(20, 720, 60):
            cv2.circle(image, (x, y), 7, (45,)*3, -1)
    cv2.line(image, (180, 280), (215, 315), (0,)*3, 4)
    if side is None:
        return image, depth, K, T
    hole = tool.get("hole", 0)
    z = 400 - (12.5 if hole else 21.5) - front
    v, u = np.indices(depth.shape)
    x = (u-480)*z/950 + 70 - side
    y = (v-360)*z/950 + 35 + 2.75 - hole/2 + 2
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    x, y = c*x-s*y, s*x+c*y
    handle = (abs(x) < tool["width"]/2) & (y >= 0) & (y < 125)
    head = np.hypot(x, y) < 16 if hole else (x > -37) & (x < 33) & (y > -25) & (y < 0)
    mask = (head | handle) & (np.hypot(x, y) >= hole/2)
    image[(x > 0) & (x < 23) & (y > 0)] = 134
    image[mask] = 38
    depth[mask] = 0 if hole else z - tool["thick"]/2
    image[(abs(x) < 4) & (abs(y-69) < 6)] = 240
    if cover:
        image[(y > 50) & (y < 68)] = 210
    return image, depth, K, T


def test_망치_상표와_그림자():
    for side in (-5, 5):
        result = measure([shot(side)], R, HOOKS, HAMMER)
        assert result.ok and result.seen["depth"] == 1, result
        np.testing.assert_allclose(result[2:6], [side, 2, 4, 16], atol=1)


def test_깊이가_빠진_렌치():
    hooks = [("가", np.zeros(3), "straight")]
    missing = shot(-5, -4, WRENCH)
    good = shot(-5, -4, WRENCH)
    good[1][good[1] == 0] = 384
    for shots in ([missing], [good, missing]):
        result = measure(shots, R, hooks, WRENCH)
        assert not result.ok and "깊이" in result.why
    result = measure([good], R, hooks, WRENCH)
    assert result.ok and result.seen["depth"] == 1, result
    np.testing.assert_allclose(result[2:6], [-5, 2, -4, 13], atol=1)
    assert not measure([good], R, hooks, dict(WRENCH, hole=18.8)).ok


def test_앞뒤_가운데값은_4mm까지():
    for sign in (-1, 1):
        a, b = shot(0, front=sign * 3), shot(0, front=sign * 5)
        result = measure([a, b], R, HOOKS, HAMMER)
        assert result.ok and result.front == sign * 4, result
        result = measure([b], R, HOOKS, HAMMER)
        assert not result.ok and result.front == sign * 5 and "앞뒤" in result.why


def test_빈_후크와_가림과_사진_불일치():
    front = shot(0)
    front[1][front[1] == 366] = 260
    for shots in ([shot(None)], [shot(0, cover=True)], [front], [shot(-5), shot(5)], [shot(0), shot(None)]):
        result = measure(shots, R, HOOKS, HAMMER)
        assert not result.ok and result.why


def test_자루가_머리보다_얇고_판에_붙어_걸린_망치():
    tool = dict(HAMMER, handle=15, seat=17.5)
    image, depth, K, T = shot(5, front=-4)                       # 두께 가운데가 판에서 17.5
    depth[depth == 370] = 375                                     # 자루 앞면은 25
    assert (depth == 375).any()
    thick = measure([(image, depth, K, T)], R, HOOKS, HAMMER)
    assert not thick.ok and thick.front == -9
    m = measure([(image, depth, K, T)], R, HOOKS, tool)
    assert m.ok and m.front == 0, m


def test_잡을_곳은_기운_자루를_따라감():
    m = measure([shot(5, roll=4)], R, HOOKS, HAMMER)
    assert m.ok and len(m.spots) >= 5
    for down, side, width in m.spots:
        assert abs(side - (5 + (down + m.up) * np.tan(np.radians(4)))) < 1 and abs(width - 16) < 1
    # 머리 70x25와 자루 16x125의 중심은 거는 점에서 약 28 아래
    whole = measure([shot(0, roll=0)], R, HOOKS, dict(HAMMER, down=130))
    assert whole.spots[-1][0] >= 105                               # 등록한 grip(70)보다 훨씬 아래까지 찾는다
    assert abs(whole.middle + whole.up - (125 * 16 * 62.5 - 70 * 25 * 12.5) / (125 * 16 + 70 * 25)) < 2
    cut = measure([shot(0, roll=0)], R, HOOKS, dict(HAMMER, down=80))
    assert cut.ok and np.isnan(cut.middle)
