"""합성 그림으로 하는 시험. 실제 카메라 영상의 잡음과 윤곽 오차는 포함하지 않는다."""
import numpy as np
import pytest

from gt_vision.grasp_point import GraspError, find_grasp

CAMERA = dict(fx=615.0, fy=615.0, cx=320.0, cy=240.0)
DISTANCE = 0.5
LENGTH = 0.30
HANDLE = 0.03


def draw(parts, degrees=0.0, center=(0.0, 0.0)):
    """parts는 (긴 방향 시작, 끝, 옆 방향 시작, 끝). 단위 m, 화면 중앙이 원점."""
    v, u = np.mgrid[0:480, 0:640]
    x = (u - CAMERA['cx']) * DISTANCE / CAMERA['fx'] - center[0]
    y = (v - CAMERA['cy']) * DISTANCE / CAMERA['fy'] - center[1]
    angle = np.radians(degrees)
    a = x * np.cos(angle) + y * np.sin(angle)
    b = -x * np.sin(angle) + y * np.cos(angle)
    mask = np.zeros(u.shape, dtype=bool)
    for a0, a1, b0, b1 in parts:
        mask |= (a >= a0) & (a <= a1) & (b >= b0) & (b <= b1)
    return mask, np.where(mask, DISTANCE, DISTANCE + 0.03)


def hammer(head=(-0.055, 0.055), **kwargs):
    """머리가 긴 방향 -0.15 쪽에 있는 300 mm 망치."""
    return draw([(-0.15, -0.12, *head), (-0.12, 0.15, -HANDLE / 2, HANDLE / 2)], **kwargs)


@pytest.mark.parametrize('degrees', [0, 30, 45, 90, 135, 180, 250, 330])
def test_hammer_at_any_angle(degrees):
    grasp = find_grasp(*hammer(degrees=degrees), **CAMERA)
    direction = np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0])
    # 윤곽 중심: 머리 110x30, 손잡이 30x270
    centroid = (0.0033 * 0.015 + 0.0081 * 0.165) / 0.0114

    assert grasp.length == pytest.approx(LENGTH, abs=0.004)
    assert grasp.axis @ direction > 0.999
    assert grasp.first_grasp == pytest.approx(centroid, abs=0.005)
    assert grasp.opening == pytest.approx(HANDLE + 0.02, abs=0.004)
    expected = direction * (grasp.first_grasp - 0.15) + [0, 0, DISTANCE]
    assert grasp.position == pytest.approx(expected, abs=0.003)
    assert grasp.ends_clear


def test_fingers_stay_off_the_head():
    grasp = find_grasp(*hammer(), **CAMERA)
    assert 0.03 + 0.01 <= grasp.s_min < 0.055
    assert 0.28 < grasp.s_max <= LENGTH - 0.01 + 0.001


def test_uneven_head():
    grasp = find_grasp(*hammer(head=(-0.03, 0.08)), **CAMERA)
    off = np.degrees(np.arccos(grasp.axis[0]))
    assert off < 10
    assert abs(grasp.position[1]) < 0.003


def test_same_point_after_tool_is_turned():
    first = find_grasp(*hammer(degrees=20), **CAMERA)
    turned = find_grasp(*hammer(degrees=200, center=(0.03, -0.02)), **CAMERA)
    assert turned.first_grasp == pytest.approx(first.first_grasp, abs=0.004)


def test_missing_depth():
    mask, depth = hammer(degrees=30)
    expected = find_grasp(mask, depth, **CAMERA)
    holes = np.random.default_rng(0).random(mask.shape) < 0.3
    depth[holes] = 0
    depth[:, 300:330] = np.nan
    grasp = find_grasp(mask, depth, **CAMERA)
    assert grasp.first_grasp == pytest.approx(expected.first_grasp, abs=0.001)
    assert grasp.position == pytest.approx(expected.position, abs=0.001)


def test_same_ends_are_reported():
    grasp = find_grasp(*draw([(-0.1, 0.1, -0.012, 0.012)]), **CAMERA)
    assert not grasp.ends_clear


def cut_off():
    return hammer(center=(0.15, 0))


def too_wide():
    return draw([(-0.15, 0.15, -0.05, 0.05)])


def nearly_square():
    return draw([(-0.03, 0.03, -0.028, 0.028)])


def no_mask():
    return np.zeros((480, 640), bool), np.full((480, 640), DISTANCE)


def no_depth():
    mask, depth = hammer()
    return mask, depth * 0


@pytest.mark.parametrize('scene, reason', [
    (cut_off, '잘림'),
    (too_wide, '잡을 수 있는 곳이 없음'),
    (nearly_square, '긴 방향'),
    (no_mask, '윤곽이 없음'),
    (no_depth, '깊이값'),
])
def test_refuses_unclear_scene(scene, reason):
    with pytest.raises(GraspError, match=reason):
        find_grasp(*scene(), **CAMERA)
