import numpy as np
import pytest

from gt_vision.palm_pose import PalmError, PalmFilter, estimate_palm, yaw_deg

K = np.array([[580, 0, 160], [0, 590, 120], [0, 0, 1]])
ACROSS_DEG = np.degrees(np.arctan2(-6, 57))  # 검지에서 새끼 뿌리까지


def rotation(axis, deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.eye(3)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    R[i, i] = R[j, j] = c
    R[i, j], R[j, i] = -s, s
    return R


def scene(tilt=0, turn=0, camera=0, z=520):
    T = np.eye(4)
    T[:3, :3] = rotation(2, camera) @ rotation(0, 180 + camera / 2)
    T[:3, 3] = [350, -70, 800]
    center = np.array([12, -8, z])
    axes = rotation(2, turn) @ rotation(1, tilt) @ rotation(0, 180)
    across, finger, normal = axes.T
    xy = np.zeros((21, 2))
    xy[[0, 5, 9, 13, 17]] = [[0, -40], [-36, 40], [0, 46], [15, 40], [21, 34]]
    pixels = (center + xy @ axes[:, :2].T) @ K.T
    uv = pixels[:, :2] / pixels[:, 2:]
    y, x = np.indices((240, 320))
    rays = np.stack([(x - 160) / 580, (y - 120) / 590, np.ones_like(x)], axis=2)
    depth = (center @ normal) / (rays @ normal)
    return (uv, depth, K, T), T[:3, :3] @ center + T[:3, 3], T[:3, :3] @ axes


@pytest.mark.parametrize('tilt,turn,camera', [(0, 0, 0), (35, 80, -23), (-48, 152, 55)])
def test_손바닥_자세(tilt, turn, camera):
    args, center, axes = scene(tilt, turn, camera)
    depth = args[1]
    rng = np.random.default_rng(3)
    depth[:] = np.round(depth + rng.normal(0, 0.7, depth.shape))
    noise = rng.random(depth.shape)
    depth[noise < 0.25] = 0
    depth[noise > 0.8] = 810
    depth[noise > 0.96] = 310
    pose = estimate_palm(*args)
    assert np.linalg.norm(pose.center - center) < 3
    assert pose.normal @ axes[:, 2] > np.cos(np.radians(2))
    assert pose.finger @ axes[:, 1] > np.cos(np.radians(2))
    assert abs(pose.tilt_deg - np.degrees(np.arccos(abs(axes[2, 2])))) < 2
    assert pose.count > 100 and 0 < pose.rms_mm < 1
    h, back = pose.handles
    assert h @ (axes @ rotation(2, ACROSS_DEG + 15)[:, 0]) > np.cos(np.radians(2))
    assert np.allclose(h, -back)
    assert abs(h @ pose.normal) < 1e-8


def test_배경이_더_많은_손바닥():
    args, center, _ = scene()
    depth = args[1]
    depth[np.indices(depth.shape)[1] % 5 < 3] = 810
    pose = estimate_palm(*args)
    assert np.linalg.norm(pose.center - center) < 3


@pytest.mark.parametrize('z', [279, 280, 900, 901])
def test_깊이_범위(z):
    args, _, _ = scene(z=z)
    if 280 <= z <= 900:
        estimate_palm(*args)
    else:
        with pytest.raises(PalmError, match='280~900'):
            estimate_palm(*args)


def test_점_부족과_흩어짐():
    args, _, _ = scene()
    depth = args[1]
    depth[:] = 0
    depth[110:113, 170:173] = 520
    with pytest.raises(PalmError, match='부족'):
        estimate_palm(*args)
    depth[:] = np.random.default_rng(2).normal(520, 16, depth.shape)
    with pytest.raises(PalmError, match='흩어짐'):
        estimate_palm(*args)


def test_각도_경계와_튀는_값과_시간():
    def measure(turn):
        args, _, _ = scene(turn=turn + ACROSS_DEG)
        return estimate_palm(*args, slant_deg=0)

    f = PalmFilter(alpha=0.5)
    a, b = measure(-179), measure(179)
    assert yaw_deg(a.handles[0]) == pytest.approx(179)
    assert yaw_deg(b.handles[0]) == pytest.approx(-179)
    f.update(0, a)
    smoothed = f.update(0.1, b._replace(center=b.center + [10, 0, 0]))
    assert np.allclose(smoothed.center, a.center + [5, 0, 0])
    assert abs(yaw_deg(smoothed.handles[0])) == pytest.approx(180)
    assert f.update(0.2, b._replace(center=b.center + [100, 0, 0])) is smoothed
    assert f.update(0.3, measure(90)) is smoothed
    assert f.update(0.4) is smoothed
    assert f.update(0.41) is None
    assert f.update(0.42, a) is a


def test_만료_후_늦게_온_측정():
    pose = estimate_palm(*scene()[0])
    f = PalmFilter()
    f.update(0, pose)
    assert f.update(0.5) is None
    assert f.update(0.1, pose) is None
    assert f.update(0.6, pose) is pose


def test_일정한_속도로_이동():
    pose = estimate_palm(*scene()[0])
    f = PalmFilter()
    f.update(0, pose)
    x = 0
    for i in range(1, 7):
        moved = pose._replace(center=pose.center + [40 * i, 0, 0])
        x += 0.35 * (40 * i - x)
        assert np.allclose(f.update(i / 10, moved).center, pose.center + [x, 0, 0])
