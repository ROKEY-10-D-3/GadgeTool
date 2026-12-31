import math

import pytest

from gt_task.register_tool import GraspAdjuster, Tilt

BIG = math.radians(25)


@pytest.fixture
def adjuster():
    return GraspAdjuster(0.05, 0.25)


@pytest.mark.parametrize('degrees, level', [(0, True), (9.9, True), (10.1, False)])
def test_level_limit(adjuster, degrees, level):
    assert adjuster.is_level(Tilt(math.radians(degrees), 1)) is level


@pytest.mark.parametrize('side, expected', [(1, 0.18), (-1, 0.12)])
def test_moves_toward_low_side(adjuster, side, expected):
    assert adjuster.next_grasp(0.15, Tilt(BIG, side)) == pytest.approx(expected)


def test_takes_middle_after_tilting_both_ways(adjuster):
    second = adjuster.next_grasp(0.15, Tilt(BIG, 1))
    assert adjuster.next_grasp(second, Tilt(BIG, -1)) == pytest.approx(0.165)


def test_stays_inside_graspable_range(adjuster):
    assert adjuster.next_grasp(0.24, Tilt(BIG, 1)) == pytest.approx(0.25)
    assert adjuster.next_grasp(0.25, Tilt(BIG, 1)) is None


@pytest.mark.parametrize('angle', [math.nan, math.inf, -0.1])
def test_bad_angle_is_not_accepted_as_level(adjuster, angle):
    with pytest.raises(ValueError):
        adjuster.is_level(Tilt(angle, 1))


def test_bad_side_is_rejected(adjuster):
    with pytest.raises(ValueError):
        adjuster.next_grasp(0.15, Tilt(BIG, 0))
