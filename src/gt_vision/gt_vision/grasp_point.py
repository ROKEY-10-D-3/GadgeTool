"""공구 윤곽과 깊이로 첫 파지점과 벌림 폭을 계산한다. ROS 없이 동작한다.

카메라가 작업대를 수직으로 내려다보고, 공구가 작업대에 누워 있다고 가정한다.
길이는 모두 m이고, 결과 좌표는 카메라 기준(x 오른쪽, y 아래, z 앞)이다.
"""
from dataclasses import dataclass

import numpy as np

# 실기 전 임시값
MAX_TOOL_WIDTH = 0.09  # 이보다 두꺼운 곳은 잡지 않는다
OPENING_MARGIN = 0.02  # 공구 두께보다 더 벌리는 폭. RG2 최대는 0.110
FINGER_WIDTH = 0.02  # 공구의 긴 방향으로 손끝이 차지하는 길이
SLICE = 0.005  # 두께를 재는 간격
MIN_DEPTH_RATIO = 0.5  # 윤곽 안에서 깊이값이 있어야 하는 비율
MIN_ELONGATION = 1.5  # 긴 방향과 짧은 방향으로 퍼진 정도의 비
END_DIFFERENCE = 1.1  # 두 끝의 두께가 이 비율 이상 달라야 구분된 것으로 본다


class GraspError(Exception):
    """파지점을 정할 수 없음."""


@dataclass(frozen=True)
class GraspPoint:
    first_grasp: float  # 두꺼운 쪽 끝에서 잰 거리
    s_min: float  # 잡을 수 있는 구간
    s_max: float
    length: float  # 공구 전체 길이
    opening: float  # 잡기 전 벌림 폭
    position: np.ndarray  # 첫 파지점 위치 (3,)
    axis: np.ndarray  # 두꺼운 쪽 끝에서 멀어지는 방향, 단위벡터 (3,)
    ends_clear: bool  # 두 끝이 구분되는지. False면 다시 볼 때 0점이 뒤바뀔 수 있다


def find_grasp(mask, depth, fx, fy, cx, cy):
    """mask는 공구가 True인 (H, W), depth는 같은 크기의 깊이(m). 빈 깊이는 0 또는 NaN."""
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth, dtype=float)
    if mask.ndim != 2 or mask.shape != depth.shape:
        raise ValueError('mask와 depth는 크기가 같은 2차원 배열이어야 한다')
    if not mask.any():
        raise GraspError('공구 윤곽이 없음')
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        raise GraspError('공구가 화면 밖으로 잘림')

    v, u = np.nonzero(mask)
    z = depth[v, u]
    valid = np.isfinite(z) & (z > 0)
    if valid.mean() < MIN_DEPTH_RATIO:
        raise GraspError('깊이값이 부족함')

    # 깊이가 빈 곳이 있어도 윤곽을 다 쓰도록 거리는 중앙값 하나로 계산한다.
    distance = np.median(z[valid])
    points = np.column_stack(((u - cx) * distance / fx, (v - cy) * distance / fy))
    pixel = distance / min(fx, fy)

    center = points.mean(axis=0)
    spread, directions = np.linalg.eigh(np.cov((points - center).T))
    if spread[1] < MIN_ELONGATION**2 * spread[0]:
        raise GraspError('긴 방향을 구분할 수 없음')
    axis = directions[:, 1]
    side = np.array([-axis[1], axis[0]])

    along = (points - center) @ axis
    across = (points - center) @ side
    s, low, high, length = _slice(along, across, pixel)
    width = high - low

    # 두꺼운 쪽 끝을 0으로 맞춘다.
    half = len(s) // 2
    ends = np.nanmean(width[:half]), np.nanmean(width[-half:])
    if ends[1] > ends[0]:
        axis, along = -axis, -along
        s, low, high, length = _slice(along, across, pixel)
        width = high - low
    start = along.min() - pixel / 2

    # 손끝이 닿는 구간에서 가장 두꺼운 값을 쓴다. 빈 칸(NaN)은 잡지 않는다.
    reach = FINGER_WIDTH / 2
    grip = np.array([
        width[np.abs(s - c) <= reach + SLICE / 2].max() for c in s
    ])
    usable = (grip <= MAX_TOOL_WIDTH) & (s >= reach) & (s <= length - reach)
    if not usable.any():
        raise GraspError('그리퍼로 잡을 수 있는 곳이 없음')

    candidates = np.flatnonzero(usable)
    best = candidates[np.argmin(np.abs(s[candidates] + start))]
    first = last = best
    while first > 0 and usable[first - 1]:
        first -= 1
    while last < len(s) - 1 and usable[last + 1]:
        last += 1

    middle = (low[best] + high[best]) / 2
    x, y = center + axis * (s[best] + start) + side * middle
    near = valid & (np.abs(along - start - s[best]) <= reach)
    z_grasp = np.median(z[near]) if near.any() else distance
    return GraspPoint(
        first_grasp=float(s[best]),
        s_min=float(s[first]),
        s_max=float(s[last]),
        length=float(length),
        opening=float(grip[best] + OPENING_MARGIN),
        position=np.array([x, y, z_grasp]),
        axis=np.array([axis[0], axis[1], 0.0]),
        ends_clear=bool(max(ends) >= END_DIFFERENCE * min(ends)),
    )


def _slice(along, across, pixel):
    """긴 방향으로 잘라 칸마다 가운데 위치와 양옆 경계를 구한다."""
    start = along.min() - pixel / 2
    length = along.max() + pixel / 2 - start
    count = max(int(np.ceil(length / SLICE)), 2)
    index = np.minimum(((along - start) / length * count).astype(int), count - 1)
    low = np.full(count, np.inf)
    high = np.full(count, -np.inf)
    np.minimum.at(low, index, across - pixel / 2)
    np.maximum.at(high, index, across + pixel / 2)
    empty = ~np.isfinite(low)
    low[empty] = high[empty] = np.nan
    return (np.arange(count) + 0.5) * length / count, low, high, length
