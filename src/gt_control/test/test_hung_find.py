"""구멍으로 걸린 공구를 여러 방향에서 그려 본다. 후크가 고리 앞을 가리고, 구멍은 원이 아닐 수도 있다."""
from functools import lru_cache

import cv2
import numpy as np
import pytest

from gt_control.rack import hang, hung_find
from gt_control.rack.hung_look import measure

R = hang.Rack(np.array([0., 0, -1]), np.array([1., 0, 0]), np.array([0., -1, 0]), [("가", np.zeros(3), "bent")])
WRENCH = dict(way="hole", hole=22.6, thick=7, width=13, grip=62, down=150)
K = np.array([[910., 0, 640], [0, 910., 360], [0, 0, 1]])
VIEWS = (0, -8, 8)


def inside(shape, x, y, size):
    """구멍 가운데에서 (오른쪽, 위)인 점이 구멍 안인지"""
    if shape == "원":
        return np.hypot(x, y) < size / 2
    if shape == "긴 구멍":
        return np.hypot(x, y - np.clip(y, -4, 4)) < size / 2
    if shape == "육각":
        return np.max([np.abs(x * np.cos(a) + y * np.sin(a)) for a in np.radians((0, 60, 120))], 0) < size / 2
    return (np.hypot(x, y) < size / 2) | ((y > 0) & (np.abs(x) < size / 2 - y * 0.45))       # 물방울


@lru_cache(maxsize=None)
def shot(yaw, side=2.0, up=-1.0, roll=3.0, shape="원", size=22.6, tone=75.0, mid=8.0, noise=0.0, rod=True):
    """구멍 가운데가 예상한 자리에서 side, up만큼 벗어난 공구. mid: 판에서 두께 가운데까지"""
    a = np.radians(yaw)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    T[:3, 3] = np.array([0, 45, -12]) - 340 * T[:3, 2]
    v, u = np.indices((720, 1280))
    ray = np.stack([(u - 640) / 910, (v - 360) / 910, np.ones_like(u)], -1) @ T[:3, :3].T
    gray, depth = np.full(u.shape, 135.0), -T[2, 3] / ray[..., 2]
    P = ray * depth[..., None] + T[:3, 3]
    gray[np.hypot(P[..., 0] % 25 - 12.5, (P[..., 1] + 12.5) % 25 - 12.5) < 3] = 40      # 판 구멍
    c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
    for z, shade in ((mid - 3.5, tone * 0.8), (mid + 3.5, tone)):
        t = (-z - T[2, 3]) / ray[..., 2]
        P = ray * t[..., None] + T[:3, 3]
        x, y = P[..., 0] - side, -P[..., 1] - up + (22.6 - hang.ROD) / 2
        x, y = c * x + s * y, -s * x + c * y                    # 자루 끝이 오른쪽으로 기울면 양의 각도
        tool = ((np.hypot(x, y) < size / 2 + 6) | (np.abs(x) < 6.5) & (y < 0) & (y > -130)) & ~inside(shape, x, y, size)
        gray[tool], depth[tool] = shade, t[tool]
    if rod:
        for out, high in hang.rod("bent"):
            p = T[:3, :3].T @ (np.array([0, -high, -out]) - T[:3, 3])
            i, j, r = round(p[1] / p[2] * 910 + 360), round(p[0] / p[2] * 910 + 640), hang.ROD / 2 * 910 / p[2]
            box = np.s_[i - 12:i + 13, j - 12:j + 13]
            m = (np.hypot(*np.indices((25, 25)) - 12) < r) & (depth[box] > p[2] - 3)
            gray[box][m], depth[box][m] = 185, p[2]
    rng = np.random.default_rng(0)
    image = cv2.GaussianBlur(np.repeat(gray[..., None], 3, 2), (0, 0), 1) + rng.normal(0, 2, (*u.shape, 1))
    depth = depth + rng.normal(0, noise, u.shape) if noise else depth
    return image.clip(0, 255).astype(np.uint8), np.rint(depth).astype(np.uint16), K, T


@pytest.mark.parametrize("shape", ["원", "긴 구멍", "육각"])
@pytest.mark.parametrize("side, roll", [(-3, -5), (2, 6)])
def test_후크에_가린_구멍(shape, side, roll):
    m = measure([shot(a, side, -1, roll, shape, noise=1.5) for a in VIEWS], R, R.hooks, WRENCH)
    assert m.ok, m
    high = 4 * np.cos(np.radians(roll)) if shape == "긴 구멍" else 0       # 긴 구멍은 어디든 넓다. 그 안이면 된다
    assert abs(m.side - side) < 1.5 and abs(m.up + 1) < 2 + high and abs(m.roll - roll) < 0.7 and abs(m.width - 13) < 1.5, m
    assert abs(m.front - (8 - 12.5)) < 1.2


def test_밝은_공구도():
    m = measure([shot(a, tone=215) for a in VIEWS], R, R.hooks, WRENCH)
    assert m.ok and abs(m.side - 2) < 1.5, m


def test_물방울은_안에_들어가는_원으로():
    shots = [shot(a, shape="물방울", size=20) for a in VIEWS]
    founds = [hung_find.find(s, R, R.hooks) for s in shots]
    side, low, room = hung_find.opening(shots, R, R.hooks[0], founds)
    assert 8 < room < 10.5 and abs(side - 2) < 1.5


def test_재지_못하면_멈춤():
    good = [shot(a) for a in VIEWS]
    assert not measure(good[:1], R, R.hooks, WRENCH).ok
    assert "구멍이" in measure(good, R, R.hooks, dict(WRENCH, hole=30.0)).why
    assert not measure([shot(a, tone=128) for a in VIEWS], R, R.hooks, WRENCH).ok         # 판과 같은 색
    assert not measure([shot(0, side=-4), shot(-8, side=4)], R, R.hooks, WRENCH).ok
    empty = [(i, np.full_like(d, 340), k, t) for i, d, k, t in good]
    assert not measure(empty, R, R.hooks, WRENCH).ok
