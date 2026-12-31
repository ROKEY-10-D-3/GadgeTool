import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gt_vision.plate_look import PlateError, Still, look, millimeters, turn

K = np.array([[909.0, 0, 640], [0, 909.0, 360], [0, 0, 1]])


def scene(tilt=(20, 15), spin=10, size=(400, 200), at=(0, 0, 550), hand=-1, noise=1.5, back=1500.0, reach=70, more=()):
    """판과 한쪽 끝을 쥔 손이 있는 깊이 그림. hand는 손이 있는 끝(-1, 1), 0이면 없음"""
    R = cv2.Rodrigues(np.radians([tilt[0], 0, 0.]))[0] @ cv2.Rodrigues(np.radians([0, tilt[1], 0.]))[0] @ cv2.Rodrigues(np.radians([0, 0, float(spin)]))[0]
    n, c = R[:, 2], np.array(at, float)
    v, u = np.mgrid[:720, :1280]
    ray = np.dstack([(u - 640) / 909.0, (v - 360) / 909.0, np.ones((720, 1280))])
    out = np.full((720, 1280), back)

    def put(shift, half):
        o = c + n * shift
        z = (n @ o) / (ray @ n)
        q = (ray * z[..., None] - o) @ R
        m = half(q[..., 0], q[..., 1]) & (z < out)
        out[m] = z[m]
    put(0, lambda x, y: (abs(x) < size[0] / 2) & (abs(y) < size[1] / 2))
    if hand:
        e = hand * size[0] / 2
        put(-25, lambda x, y: ((x - e) * hand > -reach) & ((x - e) * hand < 120) & (abs(y) < 45))      # 판 앞을 덮은 손
    for k, x0, x1, y0, y1 in more:                        # 다른 손 같은 것. 판에서 k만큼 뒤, 판 좌표의 네모
        put(k, lambda x, y: (x > x0) & (x < x1) & (y > y0) & (y < y1))
    rng = np.random.default_rng(1)
    out += rng.normal(0, noise, out.shape)
    out[rng.random(out.shape) < 0.05] = 0
    return out, -n * np.sign(n[2]), R[:, 0], c


@pytest.mark.parametrize("tilt,spin", [((0, 0), 0), ((25, 10), 20), ((-30, 20), -40), ((10, -30), 5), ((0, 35), 0)])
@pytest.mark.parametrize("hand", [-1, 1])
def test_angle_and_free_end(tilt, spin, hand):
    depth, n, x, c = scene(tilt, spin, hand=hand, at=(0, 0, 650))
    p = look(depth, K)
    assert turn(p.normal, n) < 1.0
    assert turn(p.along, -hand * x) < 3.0                 # 손의 반대쪽 끝
    assert np.linalg.norm(p.grip - (c - hand * x * 170)) < 20
    assert p.ok


@pytest.mark.parametrize("spin", [0, 30])
def test_noisy_depth(spin):
    depth, n, x, c = scene((0, 0), spin, at=(0, 0, 650), noise=3)
    p = look(depth, K)
    assert np.linalg.norm(p.grip - (c + x * 170)) < 15 and p.ok


def test_hand_too_close_to_grip():
    assert not look(scene(size=(240, 150), reach=70)[0], K).ok


@pytest.mark.parametrize("other", [
    (-10, 260, 400, -50, 50), (-110, 120, 220, -60, 60), (100, 150, 330, -60, 60), (15, 150, 215, -40, 40),      # 옆, 앞, 뒤, 뒤에 살짝
    (0, 120, 200, 60, 240), (-3, 150, 300, -85, 85), (-60, -60, 30, -400, 400)])                                  # 판과 같은 높이, 판을 가로지르는 팔
def test_something_near_grip(other):
    assert look(scene((10, 10), 0, at=(0, 0, 620))[0], K).ok
    try:
        assert not look(scene((10, 10), 0, at=(0, 0, 620), more=[other])[0], K).ok
    except PlateError:
        pass


def test_wall_hidden_behind_plate():
    assert not look(scene((10, 10), 0, at=(0, 0, 620), back=770.0)[0], K).ok      # 18cm 뒤. 가까운 쪽은 판에 가려 안 보인다
    assert look(scene((10, 10), 0, at=(0, 0, 620), back=900.0)[0], K).ok


def test_square_uses_hand_side():
    depth, n, x, c = scene((10, 10), 0, size=(300, 300), at=(0, 0, 620), reach=60)
    p = look(depth, K)
    assert p.ok and turn(p.along, x) < 3


def test_plate_not_hand_when_steep():
    assert look(scene((65, 0), 0, at=(0, 0, 620))[0], K).size[0] > 380


def test_millimeters():
    mm = np.array([[500, 0, 7], [1, 2, 7]], np.uint16)                            # 한 줄 끝에 남는 칸이 있다
    m = SimpleNamespace(encoding="16UC1", height=2, width=2, data=mm.tobytes())
    assert millimeters(m).tolist() == [[500, 0], [1, 2]]
    m = SimpleNamespace(encoding="32FC1", height=1, width=2, data=np.array([0.5, np.nan], np.float32).tobytes())
    assert millimeters(m).tolist() == [[500, 0]]
    with pytest.raises(ValueError):
        millimeters(SimpleNamespace(encoding="rgb8", height=1, width=1, data=b""))


def test_no_hand_is_not_ok():
    p = look(scene(hand=0)[0], K)
    assert not p.held and '손이 안' in p.why


@pytest.mark.parametrize("kw,word", [(dict(at=(0, 0, 1200)), "없습니다"), (dict(at=(330, 0, 550)), "화면 밖"), (dict(size=(150, 100), hand=0), "작습니다")])
def test_refuses(kw, word):
    with pytest.raises(PlateError, match=word):
        look(scene(**kw)[0], K)


def test_fast():
    depth = scene()[0]
    look(depth, K)
    t = time.perf_counter()
    for _ in range(5):
        look(depth, K)
    assert (time.perf_counter() - t) / 5 < 0.2


def test_still():
    a, b = look(scene()[0], K), look(scene(tilt=(28, 15))[0], K)
    s = Still()
    assert [s.update(a, t / 10) is not None for t in range(7)] == [False] * 5 + [True] * 2
    assert s.update(b, 0.7) is None                       # 8도 돌리면 처음부터
    assert s.update(None, 0.8) is None


def test_still_starts_again_after_gap():
    a, s = look(scene()[0], K), Still()
    assert [s.update(a, t / 10) is not None for t in range(7)][-1]
    assert s.update(a, 1.5) is None                       # 깊이가 끊겼다 다시 왔다


@pytest.mark.parametrize("at,k", [((0, 0, 700), 120), ((0, 0, 400), -170)])      # 판을 찾는 거리 밖에 있는 것도 본다
def test_sees_things_out_of_plate_range(at, k):
    kw = dict(tilt=(0, 0), spin=0, size=(320, 160), at=at, reach=30)
    assert look(scene(**kw)[0], K).ok
    assert not look(scene(**kw, more=[(k, 100, 260, 30, 160)])[0], K).ok


def test_small_thing_counts_with_wide_background():
    kw = dict(tilt=(10, 10), spin=0, at=(0, 0, 620))
    assert not look(scene(**kw, back=1000.0, more=[(-10, 215, 240, -12, 12)])[0], K).ok      # 손끝만 하다


def test_arm_is_not_a_plate():
    with pytest.raises(PlateError):
        look(scene((0, 0), 0, size=(420, 85), at=(0, 0, 620))[0], K)
