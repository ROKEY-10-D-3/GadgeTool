"""합성 깊이로 하는 시험. 물체 옆면, 반사, 실제 RealSense 잡음 모양은 포함하지 않는다."""
import numpy as np
import pytest

from gt_vision.grasp_point import find_grasp
from gt_vision.tabletop import TableError, segment_tabletop

CAMERA = dict(fx=615.0, fy=615.0, cx=320.0, cy=240.0)
SHAPE = (480, 640)

# 부품은 (긴 방향 시작, 끝, 옆 방향 시작, 끝, 높이). 단위 m, 물체 중심이 원점.
HAMMER = [(-0.15, -0.12, -0.055, 0.055, 0.025), (-0.12, 0.15, -0.015, 0.015, 0.025)]
WRENCH = [(-0.10, 0.10, -0.01, 0.01, 0.008)]
SCREWDRIVER = [(-0.10, 0.0, -0.015, 0.015, 0.03), (0.0, 0.10, -0.003, 0.003, 0.006)]


def footprint(parts):
    return sum((a1 - a0) * (b1 - b0) for a0, a1, b0, b1, _ in parts)


def render(tools, distance=0.5, tilt=0.0, noise=0.0, holes=0.0, seed=0):
    """tools는 (부품, 회전 각도(도), 작업대 위 중심 (a, b)). 깊이와 물체별 정답 윤곽을 돌려준다.

    tilt는 카메라가 x축으로 기운 각도(도). 작업대 위 (0, 0)은 광축이 작업대와 만나는 곳이다.
    """
    angle = np.radians(tilt)
    normal = np.array([0.0, np.sin(angle), -np.cos(angle)])
    side = np.cross(normal, [1.0, 0.0, 0.0])
    origin = np.array([0.0, 0.0, distance / np.cos(angle)])
    v, u = np.mgrid[0:SHAPE[0], 0:SHAPE[1]]
    rays = np.dstack(((u - CAMERA['cx']) / CAMERA['fx'], (v - CAMERA['cy']) / CAMERA['fy'],
                      np.ones(SHAPE)))
    facing = rays @ normal

    depth = distance / -facing  # 작업대
    truths = []
    for parts, degrees, center in tools:
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        truth = np.zeros(SHAPE, bool)
        for a0, a1, b0, b1, top in parts:
            z = (distance - top) / -facing
            p = rays * z[..., None] - origin
            x, y = p[..., 0] - center[0], p @ side - center[1]
            a, b = x * c + y * s, -x * s + y * c
            hit = (a >= a0) & (a <= a1) & (b >= b0) & (b <= b1) & (z < depth)
            depth = np.where(hit, z, depth)
            truth |= hit
        truths.append(truth)

    rng = np.random.default_rng(seed)
    depth = depth + rng.normal(0, noise, SHAPE)
    depth[rng.random(SHAPE) < holes] = 0
    return depth, truths


def iou(a, b):
    return (a & b).sum() / (a | b).sum()


def match(scene, truth):
    """정답 윤곽과 가장 많이 겹치는 물체."""
    return max(scene.objects, key=lambda o: (o.mask & truth).sum())


@pytest.mark.parametrize('tilt, noise', [(0, 0.001), (20, 0.001), (35, 0.001), (20, 0.002)])
def test_finds_table_plane(tilt, noise):
    depth, _ = render([], tilt=tilt, noise=noise)
    scene = segment_tabletop(depth, **CAMERA)
    angle = np.radians(tilt)
    assert scene.normal @ [0, np.sin(angle), -np.cos(angle)] > 0.999
    assert scene.offset == pytest.approx(0.5, abs=0.002)
    assert scene.inlier_ratio > 0.95
    assert scene.objects == ()


@pytest.mark.parametrize('tilt', [0, 20])
def test_separates_three_tools(tilt):
    tools = [(HAMMER, 0, (0, -0.09)), (WRENCH, 10, (0, 0.03)), (SCREWDRIVER, -5, (0, 0.11))]
    depth, truths = render(tools, tilt=tilt, noise=0.001)
    scene = segment_tabletop(depth, **CAMERA)

    assert len(scene.objects) == 3
    for (parts, _, _), truth in zip(tools, truths):
        found = match(scene, truth)
        assert iou(found.mask, truth) > 0.9  # 드라이버의 6 mm 축도 끊기지 않아야 한다
        assert found.area == pytest.approx(footprint(parts), rel=0.15)
        assert found.height == pytest.approx(max(p[4] for p in parts), abs=0.003)
        assert not found.touches_border
    assert [o.area for o in scene.objects] == sorted((o.area for o in scene.objects), reverse=True)


def test_center_is_on_top_of_tool():
    depth, truths = render([(HAMMER, 30, (0.02, -0.01))], noise=0.001)
    scene = segment_tabletop(depth, **CAMERA)
    found = scene.objects[0]
    v, u = np.nonzero(truths[0])
    expected = np.mean([(u - CAMERA['cx']) / CAMERA['fx'], (v - CAMERA['cy']) / CAMERA['fy'],
                        np.ones_like(u, float)], axis=1) * (0.5 - 0.025)
    assert found.center == pytest.approx(expected, abs=0.003)


def test_fills_missing_depth_inside_tool():
    depth, truths = render([(HAMMER, 15, (0, 0))], noise=0.001, holes=0.2)
    scene = segment_tabletop(depth, **CAMERA)
    assert len(scene.objects) == 1
    assert iou(scene.objects[0].mask, truths[0]) > 0.9


def test_keeps_real_hole_open():
    """링 렌치 구멍처럼 작업대가 보이는 구멍은 메우지 않는다."""
    ring = [(-0.04, 0.04, -0.04, -0.02, 0.01), (-0.04, 0.04, 0.02, 0.04, 0.01),
            (-0.04, -0.02, -0.02, 0.02, 0.01), (0.02, 0.04, -0.02, 0.02, 0.01)]
    depth, truths = render([(ring, 0, (0, 0))], noise=0.001)
    found = segment_tabletop(depth, **CAMERA).objects[0]
    center = (int(CAMERA['cy']), int(CAMERA['cx']))
    assert not found.mask[center]
    assert iou(found.mask, truths[0]) > 0.85


def test_ignores_specks():
    depth, _ = render([], noise=0.001)
    rng = np.random.default_rng(1)
    depth[rng.integers(0, 480, 50), rng.integers(0, 640, 50)] -= 0.03  # 튀는 점
    depth[100:104, 100:104] -= 0.03  # 2 mm 남짓한 작은 덩어리
    assert segment_tabletop(depth, **CAMERA).objects == ()


def test_marks_tool_cut_by_border():
    depth, _ = render([(HAMMER, 0, (0.2, 0))])
    assert segment_tabletop(depth, **CAMERA).objects[0].touches_border


@pytest.mark.parametrize('thickness, found', [(0.003, False), (0.004, True)])
def test_thin_tool_limit(thickness, found):
    """알려진 한계: 잡음 1 mm에서 3 mm 이하로 얇은 공구는 찾지 못한다."""
    flat = [(-0.10, 0.10, -0.01, 0.01, thickness)]
    depth, _ = render([(flat, 0, (0, 0))], noise=0.001)
    assert bool(segment_tabletop(depth, **CAMERA).objects) is found


def test_feeds_grasp_point():
    """찾은 윤곽을 그대로 첫 파지점 계산에 넘길 수 있다. find_grasp가 수직 시점을 가정하므로 tilt 0."""
    depth, truths = render([(HAMMER, 40, (0, 0))], noise=0.001)
    found = segment_tabletop(depth, **CAMERA).objects[0]
    from_segment = find_grasp(found.mask, depth, **CAMERA)
    from_truth = find_grasp(truths[0], depth, **CAMERA)
    assert from_segment.first_grasp == pytest.approx(from_truth.first_grasp, abs=0.005)
    assert from_segment.axis @ from_truth.axis > 0.999


def test_no_depth():
    with pytest.raises(TableError, match='깊이값'):
        segment_tabletop(np.zeros(SHAPE), **CAMERA)


def test_no_flat_table():
    depth = np.random.default_rng(0).uniform(0.3, 0.7, SHAPE)
    with pytest.raises(TableError, match='평면'):
        segment_tabletop(depth, **CAMERA)
