"""든 공구의 무게와 무게중심을 관절 토크로 계산한다. ROS 없이 동작한다.

방법은 Liu 외, arXiv 2205.01048의 4.2절을 따른다. 같은 자세에서 잰 '들었을 때 - 빈손'의
관절 토크 차이만 쓰므로 팔과 그리퍼의 무게는 빠진다. 무게중심의 높이는 이 방법으로 알 수 없다.

단위는 m, N, Nm이고 좌표는 로봇 받침대 기준(z가 위)이다. 로봇은 멈춰 있어야 한다.
offset은 파지점에서 무게중심까지 공구의 긴 축을 따라 잰 거리다. direction 쪽이면 양수다.
"""
from dataclasses import dataclass

import numpy as np

MIN_WEIGHT = 0.3  # N. 이보다 가벼우면 거리를 나눠 구할 수 없다고 본다. 실기 전 임시값


class LoadError(Exception):
    """무게중심을 계산할 수 없음."""


@dataclass(frozen=True)
class Load:
    weight: float  # N
    moment: float  # Nm, weight * offset
    residual: float  # Nm, 식으로 설명되지 않고 남은 토크(RMS). 크면 자세나 센서를 의심한다

    @property
    def offset(self):
        return self.moment / self.weight


@dataclass(frozen=True)
class Center:
    s: float  # m, 공구 끝에서 무게중심까지
    weight: float  # N
    residual: float  # Nm, 직선에서 벗어난 정도(RMS)


def joint_lines(frames):
    """auto_calib.forward의 관절별 4x4(mm) -> 회전축 방향 (n, 3), 축 위의 점 (n, 3, m)."""
    frames = np.asarray(frames, dtype=float)
    return frames[:, :3, 2], frames[:, :3, 3] / 1000.0


def gravity_torque(axes, points, weight, center):
    """center에 매달린 무게가 관절마다 만드는 토크."""
    pull = np.array([0.0, 0.0, -weight])
    return np.einsum('ij,ij->i', axes, np.cross(np.asarray(center) - points, pull))


def estimate_load(axes, points, torque, grasp, direction, noise=None):
    """한 번 든 결과로 무게와 모멘트를 구한다.

    torque는 관절별 (들었을 때 - 빈손), grasp는 파지점, direction은 공구의 긴 축이다.
    noise에 관절별 흔들림(Nm)을 주면 많이 흔들리는 관절을 덜 믿는다.
    센서의 부호가 반대여도 무게가 양수가 되도록 맞춘다.
    """
    by_weight, by_moment = _columns(axes, points, grasp, direction)
    torque, scale = _check(torque, noise, len(by_weight))
    a = np.column_stack((by_weight, by_moment))
    solution, _, rank, _ = np.linalg.lstsq(a / scale[:, None], torque / scale, rcond=1e-6)
    if rank < 2:
        raise LoadError('이 자세에서는 공구 방향의 모멘트를 잴 수 없음')
    return _load(*solution, torque - a @ solution)


def estimate_flipped(axes, points, torque, flipped, grasp, direction, noise=None):
    """손목만 180도 돌려 두 번 잰 결과로 구한다. direction과 관절 위치는 돌리기 전 값이다.

    돌리면 모멘트만 부호가 바뀌므로, 두 값의 차이에서 관절마다 일정한 오차가 빠진다.
    무게에는 그 오차가 남는다. 파지점은 손목 회전축 위에 있어야 한다.
    """
    by_weight, by_moment = _columns(axes, points, grasp, direction)
    torque, scale = _check(torque, noise, len(by_weight))
    flipped, _ = _check(flipped, noise, len(by_weight))
    weight = _fit_one(by_weight, (torque + flipped) / 2, scale)
    moment = _fit_one(by_moment, (torque - flipped) / 2, scale)
    left = np.concatenate((torque - by_weight * weight - by_moment * moment,
                           flipped - by_weight * weight + by_moment * moment))
    return _load(weight, moment, left)


def fit_center(grasps, moments):
    """여러 곳을 잡아 잰 모멘트를 직선으로 맞춰, 모멘트가 0이 되는 곳을 찾는다.

    grasps는 공구 끝에서 잰 파지점(m)이고, direction은 이 값이 커지는 쪽이어야 한다.
    """
    s, m = np.asarray(grasps, dtype=float), np.asarray(moments, dtype=float)
    if s.ndim != 1 or s.shape != m.shape or not (np.isfinite(s).all() and np.isfinite(m).all()):
        raise ValueError('grasps와 moments는 길이가 같은 유한한 값이어야 한다')
    if len(s) < 2 or np.ptp(s) < 0.005:
        raise LoadError('서로 다른 곳을 두 번 이상 잡아야 함')
    middle = s.mean()
    slope, height = np.polyfit(s - middle, m, 1)
    if -slope < MIN_WEIGHT:
        raise LoadError('잡은 위치에 따른 모멘트 변화가 너무 작거나 방향이 반대임')
    left = m - (slope * (s - middle) + height)
    return Center(float(middle - height / slope), float(-slope), _rms(left))


def _columns(axes, points, grasp, direction):
    axes, points = np.asarray(axes, dtype=float), np.asarray(points, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if axes.ndim != 2 or axes.shape[1] != 3 or axes.shape != points.shape:
        raise ValueError('axes와 points는 (관절 수, 3)이어야 한다')
    if abs(np.linalg.norm(direction) - 1) > 1e-6 or abs(direction[2]) > 0.2:
        raise ValueError('direction은 수평에 가까운 단위벡터여야 한다')
    by_weight = gravity_torque(axes, points, 1.0, grasp)
    by_moment = gravity_torque(axes, points, 1.0, np.asarray(grasp) + direction) - by_weight
    return by_weight, by_moment


def _check(torque, noise, count):
    torque = np.asarray(torque, dtype=float)
    scale = np.ones(count) if noise is None else np.asarray(noise, dtype=float)
    if torque.shape != (count,) or not np.isfinite(torque).all():
        raise ValueError('torque는 관절마다 유한한 값 하나씩이어야 한다')
    if scale.shape != (count,) or not (np.isfinite(scale) & (scale > 0)).all():
        raise ValueError('noise는 관절마다 0보다 큰 값이어야 한다')
    return torque, scale


def _fit_one(column, value, scale):
    column, value = column / scale, value / scale
    if np.abs(column * scale).max() < 1e-3:
        raise LoadError('이 자세에서는 공구 방향의 모멘트를 잴 수 없음')
    return column @ value / (column @ column)


def _load(weight, moment, left):
    if abs(weight) < MIN_WEIGHT:
        raise LoadError('무게가 거의 느껴지지 않음. 공구를 놓쳤거나 너무 가벼움')
    sign = np.sign(weight)
    return Load(float(sign * weight), float(sign * moment), _rms(left))


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))
