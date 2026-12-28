"""들어 본 결과로 다음 파지점을 정한다. ROS 없이 동작한다.

파지점은 공구의 긴 축을 따라 한쪽 끝에서 잰 거리(m)다.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Tilt:
    """측정 방법(웹캠, 토크 등)과 상관없이 쓰는 기울기 결과."""

    angle: float  # rad, 0 이상
    low_side: int  # 처진 쪽. 파지점 값이 커지는 쪽이면 1, 작아지는 쪽이면 -1


class GraspAdjuster:
    """처진 쪽으로 옮기고, 양쪽으로 기울어 봤으면 그 가운데를 고른다."""

    # 기울기 한계와 이동 거리는 실기 전 임시값이다.
    def __init__(self, s_min, s_max, tilt_limit=math.radians(10), step=0.03):
        if not s_min < s_max:
            raise ValueError('s_min은 s_max보다 작아야 한다')
        if tilt_limit <= 0 or step <= 0:
            raise ValueError('tilt_limit과 step은 0보다 커야 한다')
        self.s_min = s_min
        self.s_max = s_max
        self.tilt_limit = tilt_limit
        self.step = step
        self._low = None  # 무게중심이 이 값보다 크다
        self._high = None  # 무게중심이 이 값보다 작다

    def clamp(self, s):
        return min(max(s, self.s_min), self.s_max)

    def is_level(self, tilt):
        if not math.isfinite(tilt.angle) or tilt.angle < 0:
            raise ValueError('기울기는 0 이상의 유한한 값이어야 한다')
        return tilt.angle <= self.tilt_limit

    def next_grasp(self, s, tilt):
        """다음 파지점을 돌려준다. 더 옮길 곳이 없으면 None."""
        if tilt.low_side not in (1, -1):
            raise ValueError('low_side는 1 또는 -1이어야 한다')
        if tilt.low_side > 0:
            self._low = s
        else:
            self._high = s

        if self._low is not None and self._high is not None:
            return (self._low + self._high) / 2
        target = self.clamp(s + tilt.low_side * self.step)
        return None if math.isclose(target, s, abs_tol=1e-6) else target
