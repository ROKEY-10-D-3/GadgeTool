"""로봇 없이 계산식만 확인한다. 관절 치수는 auto_calib의 M0609 값을 쓴다."""
import numpy as np
import pytest

from gt_control.measure.center_of_mass import (LoadError, estimate_flipped, estimate_load, fit_center,
                                       gravity_torque, joint_lines)

POSE = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]  # 그리퍼가 수직 아래를 보는 자세(도)
TILTED = [20.0, 15.0, 80.0, 10.0, 70.0, 30.0]
REACH = 0.2084  # 플랜지에서 손끝까지


@pytest.fixture(scope='module')
def forward(tmp_path_factory):
    # settings가 불러올 때 기록 폴더를 만들므로 임시 폴더로 돌린다
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv('GT_DATA_DIR', str(tmp_path_factory.mktemp('data')))
        auto_calib = pytest.importorskip('gt_control.common.auto_calib')
    return auto_calib.forward


@pytest.fixture
def arm(forward):
    """축, 축 위의 점, 손끝 위치"""
    frames = forward(POSE)
    axes, points = joint_lines(frames)
    return axes, points, points[-1] + frames[-1][:3, 2] * REACH


def unit(degrees):
    a = np.radians(degrees)
    return np.array([np.cos(a), np.sin(a), 0.0])


@pytest.mark.parametrize('pose', [POSE, TILTED])
def test_torque_matches_potential_energy(forward, pose):
    """토크 식을 쓰지 않고, 관절을 조금 돌렸을 때의 높이 변화로 구한 값과 비교한다."""
    weight, in_flange = 5.0, np.array([80.0, 30.0, 208.4, 1.0])  # mm
    step = 1e-3  # rad
    expected = []
    for i in range(6):
        turn = np.eye(6)[i] * np.degrees(step)
        up, down = ((forward(np.array(pose) + d)[-1] @ in_flange)[2] / 1000 for d in (turn, -turn))
        expected.append(-weight * (up - down) / (2 * step))
    frames = forward(pose)
    center = (frames[-1] @ in_flange)[:3] / 1000
    assert gravity_torque(*joint_lines(frames), weight, center) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize('angle', [0, 45, 90, 200])
@pytest.mark.parametrize('offset', [-0.10, 0.0, 0.03])
def test_finds_weight_and_offset(arm, angle, offset):
    axes, points, grasp = arm
    torque = gravity_torque(axes, points, 5.0, grasp + unit(angle) * offset)
    load = estimate_load(axes, points, torque, grasp, unit(angle))
    assert load.weight == pytest.approx(5.0)
    assert load.offset == pytest.approx(offset, abs=1e-9)
    assert load.residual == pytest.approx(0, abs=1e-9)


def test_opposite_sensor_sign_gives_same_answer(arm):
    axes, points, grasp = arm
    torque = -gravity_torque(axes, points, 5.0, grasp + unit(0) * 0.04)
    load = estimate_load(axes, points, torque, grasp, unit(0))
    assert (load.weight, load.offset) == pytest.approx((5.0, 0.04))


def test_height_of_center_does_not_matter(arm):
    axes, points, grasp = arm
    low = gravity_torque(axes, points, 5.0, grasp + unit(0) * 0.04 - [0, 0, 0.05])
    assert estimate_load(axes, points, low, grasp, unit(0)).offset == pytest.approx(0.04)


def test_flipping_removes_constant_error_from_moment(arm):
    axes, points, grasp = arm
    error = np.array([0.1, -0.2, 0.15, 0.1, 0.2, -0.1])
    first = gravity_torque(axes, points, 5.0, grasp + unit(0) * 0.04) + error
    second = gravity_torque(axes, points, 5.0, grasp - unit(0) * 0.04) + error
    once = estimate_load(axes, points, first, grasp, unit(0))
    twice = estimate_flipped(axes, points, first, second, grasp, unit(0))
    assert twice.moment == pytest.approx(5.0 * 0.04)
    assert abs(once.moment - 0.2) > 0.05  # 한 번만 재면 오차가 남는다
    assert twice.weight != pytest.approx(5.0, abs=1e-3)  # 무게의 오차는 빠지지 않는다


def test_noisy_joint_is_trusted_less(arm):
    axes, points, grasp = arm
    torque = gravity_torque(axes, points, 5.0, grasp + unit(0) * 0.04)
    torque[1] += 0.5
    plain = estimate_load(axes, points, torque, grasp, unit(0))
    weighted = estimate_load(axes, points, torque, grasp, unit(0), noise=[1, 100, 1, 1, 1, 1])
    assert abs(weighted.offset - 0.04) < abs(plain.offset - 0.04) / 10


def test_line_finds_center_from_several_grasps():
    s = np.array([0.08, 0.11, 0.14, 0.17, 0.20])
    center = fit_center(s, 5.0 * (0.12 - s))
    assert (center.s, center.weight) == pytest.approx((0.12, 5.0))
    assert center.residual == pytest.approx(0, abs=1e-9)


def test_line_with_noise_is_close():
    """모멘트가 0.05 Nm씩 흔들려도 5N 공구에서 5곳이면 평균 10 mm 안이다."""
    rng = np.random.default_rng(0)
    s = np.array([0.08, 0.11, 0.14, 0.17, 0.20])
    errors = [abs(fit_center(s, 5.0 * (0.14 - s) + rng.normal(0, 0.05, 5)).s - 0.14)
              for _ in range(500)]
    assert np.mean(errors) < 0.010


def test_whole_way_from_torque_to_center(arm):
    """공구 끝 기준 0.12 m가 무게중심인 공구를 세 곳에서 잡는다."""
    axes, points, grasp = arm
    s = [0.08, 0.12, 0.16]
    moments = [estimate_load(axes, points,
                             gravity_torque(axes, points, 5.0, grasp + unit(0) * (0.12 - x)),
                             grasp, unit(0)).moment for x in s]
    assert fit_center(s, moments).s == pytest.approx(0.12)


def test_empty_hand_is_an_error(arm):
    axes, points, grasp = arm
    with pytest.raises(LoadError):
        estimate_load(axes, points, np.zeros(6), grasp, unit(0))


def test_direction_no_joint_can_feel_is_an_error():
    axes = np.array([[0, 1.0, 0], [0, 1.0, 0], [0, 0, 1.0]])  # y축 둘레와 수직축만 있는 팔
    points = np.array([[0, 0, 0], [0.4, 0, 0], [0.8, 0, 0]])
    grasp, across = np.array([0.8, 0, 0]), unit(90)
    torque = gravity_torque(axes, points, 5.0, grasp + across * 0.05)
    with pytest.raises(LoadError):
        estimate_load(axes, points, torque, grasp, across)
    with pytest.raises(LoadError):
        estimate_flipped(axes, points, torque, torque, grasp, across)


@pytest.mark.parametrize('s, m', [([0.1], [0.2]), ([0.1, 0.1], [0.2, 0.3]), ([0.1, 0.2], [0, 0.5])])
def test_unusable_line_is_an_error(s, m):
    with pytest.raises(LoadError):
        fit_center(s, m)


def test_wrong_input_is_rejected(arm):
    axes, points, grasp = arm
    with pytest.raises(ValueError):
        estimate_load(axes, points, np.full(6, np.nan), grasp, unit(0))
    with pytest.raises(ValueError):
        estimate_load(axes, points, np.ones(6), grasp, [0, 0, 1])
    with pytest.raises(ValueError):
        estimate_load(axes, points, np.ones(6), grasp, unit(0), noise=[0] * 6)
