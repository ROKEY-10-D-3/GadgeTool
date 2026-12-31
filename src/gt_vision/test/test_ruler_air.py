import cv2
import numpy as np
import pytest

from gt_vision.ruler_air import BLANK, END, LENGTH, ON_TABLE, AirError, cross, look

WIDTH = 26.0
K = np.array([[909.0, 0, 640], [0, 909.0, 360], [0, 0, 1]])


TABLE = (np.array([0, 0, -1.0]), 660.0)                 # 카메라가 660 위에서 똑바로 내려다본다


def scene(yaw=0, slope=0, roll=0, at=(0, 0, 440), hand=(-164, -70), holes=0.05, wild=0.0, back=660.0, noise=1.5, seed=0):
    """자와 손이 있는 깊이, 자 윤곽, 자의 두 끝. hand: 자를 따라 손이 덮은 구간(mm)"""
    R = cv2.Rodrigues(np.radians([0, 0, float(yaw)]))[0] @ cv2.Rodrigues(np.radians([0, float(slope), 0]))[0] @ cv2.Rodrigues(np.radians([float(roll), 0, 0]))[0]
    c, rng = np.array(at, float), np.random.default_rng(seed)
    out = np.full((720, 1280), back)

    def put(x0, x1, half, lift):
        q = (np.array([[x0, -half, lift], [x1, -half, lift], [x1, half, lift], [x0, half, lift]]) @ R.T + c)
        px = q @ K.T
        px = px[:, :2] / px[:, 2:]
        m = np.zeros(out.shape, np.uint8)
        cv2.fillPoly(m, [np.int32(np.round(px))], 1)
        n, (v, u) = R[:, 2], np.nonzero(m)
        ray = np.stack([(u - 640) / 909, (v - 360) / 909, np.ones(len(u))], 1)
        z = n @ q[0] / (ray @ n)
        out[v, u] = np.minimum(out[v, u], z)
        return px, m > 0
    px, m = put(-LENGTH / 2, LENGTH / 2, WIDTH / 2, 0)
    bad = m & (rng.random(m.shape) < wild)
    out[bad] = rng.uniform(200, 900, bad.sum())
    if hand:
        put(*hand, 45, -18)
    out += rng.normal(0, noise, out.shape)
    out[rng.random(out.shape) < 0.02] = 0
    out[m & (rng.random(m.shape) < holes)] = 0
    return out, px, np.array([R @ [-LENGTH / 2, 0, 0] + c, R @ [LENGTH / 2, 0, 0] + c])


@pytest.mark.parametrize("yaw", [0, 50, 70, 200])
@pytest.mark.parametrize("slope", [-48, -35, 0, 30, 45])
def test_grips_end_away_from_hand(yaw, slope):
    depth, px, ends = scene(yaw, slope)
    a = look(px, depth, K, table=TABLE)
    way = (ends[1] - ends[0]) / LENGTH
    assert np.linalg.norm(a.grip - (ends[1] - way * END)) < (18 if abs(slope) > 40 else 8)      # 손가락 여유는 22
    assert a.along @ way > 0.995 and not a.why


@pytest.mark.parametrize("holes,wild", [(0.8, 0), (0.5, 0.4), (0.9, 0.05)])
def test_shiny_ruler(holes, wild):
    for seed in range(4):
        depth, px, ends = scene(30, 15, holes=holes, wild=wild, seed=seed)
        way = (ends[1] - ends[0]) / LENGTH
        assert np.linalg.norm(look(px, depth, K).grip - (ends[1] - way * END)) < 12


@pytest.mark.parametrize("through", [False, True])
def test_no_depth_is_refused(through):
    """자의 깊이가 하나도 없거나, 자 대신 뒤의 책상이 비치면 엉뚱한 자리를 주지 않는다"""
    depth, px, _ = scene(hand=None, holes=1.0)
    if through:
        depth[depth == 0] = 660
    with pytest.raises(AirError, match="돌려"):
        look(px, depth, K, table=TABLE)


def test_other_hand_and_middle():
    assert look(*_two(scene(hand=(60, 164))), K).along[0] < -0.99                 # 반대쪽 끝을 쥐면 반대로
    assert look(*_two(scene(hand=(-40, 60))), K).why                             # 가운데를 쥐면 물 자리가 손에 가깝다
    assert look(*_two(scene(hand=(-100, 100))), K).why                           # 넓게 쥐면 남는 끝이 없다


def _two(s):
    return s[1], s[0]


def test_no_hand():
    depth, px, ends = scene(hand=None)
    with pytest.raises(AirError, match="손"):
        look(px, depth, K)
    a = look(px, depth, K, away=np.array([1.0, 0, 0]))
    assert np.linalg.norm(a.grip - (ends[1] - [END, 0, 0])) < 8 and a.gap == np.inf


def test_end_outside_picture():
    depth, px, _ = scene(at=(180, 0, 440))
    px = np.clip(px, 0, [1279, 719])
    with pytest.raises(AirError, match="밖"):
        look(px, depth, K)


def test_on_table_and_lifted_are_told_apart():
    depth, px, _ = scene(at=(0, 0, 655), hand=None)                               # 책상에 놓은 자
    with pytest.raises(AirError, match=ON_TABLE):
        look(px, depth, K, table=TABLE)
    depth, px, _ = scene(hand=(-164, -120), holes=1.0)                             # 든 자. 깊이는 뒤의 책상이 나온다
    depth[depth == 0] = 660
    with pytest.raises(AirError, match=BLANK):
        look(px, depth, K, table=TABLE)


def _views(yaw, slope, sway=(0, 0, 0), side=150.0, left=0.1, seed=0):
    """손 쪽 left만 깊이가 나오는 자를 두 자리에서. 카메라는 자와 직각으로 side만큼 옮긴다. 자는 그 사이 sway만큼 움직인다"""
    a = np.radians(yaw)
    go = np.array([-np.sin(a), np.cos(a), 0]) * side
    _, before, _ = scene(yaw, slope, at=np.array([0, 0, 480.0]) + go / 2)
    depth, px, ends = scene(yaw, slope, at=np.array([0, 0, 480.0]) - go / 2 + sway, hand=(-164, -100), seed=seed)
    m = np.zeros(depth.shape, np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(px))], 1)
    v, u = np.nonzero(m)
    h = [(K @ e)[:2] / e[2] for e in ends]
    k = (np.stack([u, v], 1) - h[0]) @ (h[1] - h[0]) / np.sum((h[1] - h[0]) ** 2)
    blank = k > 0.25 + left
    depth[v[blank], u[blank]] = 660
    move = np.eye(4)
    move[:3, 3] = -go
    return px, depth, before, move, ends


@pytest.mark.parametrize("yaw,slope", [(0, 0), (50, 0), (90, 8), (200, -25)])
@pytest.mark.parametrize("sway", [(0, 0, 0), (6, -5, 12), (-6, 5, -15)])
def test_two_views_measure_blank_ruler(yaw, slope, sway):
    px, depth, before, move, ends = _views(yaw, slope, sway)
    with pytest.raises(AirError, match=BLANK):
        look(px, depth, K, table=TABLE)
    got = look(px, depth, K, table=TABLE, known=cross(px, depth, K, before, move))
    way = (ends[1] - ends[0]) / LENGTH
    assert np.linalg.norm(got.grip - (ends[1] - way * END)) < 12 and got.along @ way > 0.99 and not got.why


def test_two_views_refuse_when_not_enough():
    px, depth, before, move, _ = _views(0, 0, side=20.0)
    with pytest.raises(AirError, match="비슷"):
        cross(px, depth, K, before, move)
    px, depth, before, move, _ = _views(0, 0)
    with pytest.raises(AirError, match=BLANK):                                     # 손 쪽 깊이도 없으면 흔들린 만큼을 모른다
        cross(px, np.full(depth.shape, 660.0), K, before, move)
