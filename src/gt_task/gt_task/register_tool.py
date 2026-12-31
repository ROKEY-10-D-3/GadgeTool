"""03 새 공구 파지 및 등록의 순서. ROS 없이 동작한다.

robot, vision, store는 아래 메서드를 가진 객체면 된다. 4단계에서 ROS로 연결한다.

robot
  pick(name, s, width) -> bool   파지점 s를 잡는다
  lift() -> bool                 조금 든다. 미끄러지면 멈추고 False
  put_down() -> bool             작업대에 내려놓는다
  hang(hook) -> bool             걸고 놓는다. False면 아직 들고 있다
vision
  find_tool() -> ToolShape | None
  measure_tilt() -> Tilt | None  측정하지 못하면 None
  is_hung(name, hook) -> bool
store
  get(name) -> ToolRecord | None
  is_free(hook) -> bool
  save(record)
"""
import math
from dataclasses import dataclass
from enum import Enum

# ---------------------------------------------------------------- 다음에 잡을 곳
# 들어 본 결과로 다음 파지점을 정한다. ROS 없이 동작한다.
#
# 파지점은 공구의 긴 축을 따라 한쪽 끝에서 잰 거리(m)다.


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


# ---------------------------------------------------------------- register_tool
@dataclass(frozen=True)
class ToolShape:
    name: str
    first_grasp: float  # m, 공구 한쪽 끝에서 잰 거리
    s_min: float  # 잡을 수 있는 구간, m
    s_max: float
    width: float  # 벌림 폭, m


@dataclass(frozen=True)
class ToolRecord:
    name: str
    hook: str
    grasp: float
    width: float


class Outcome(Enum):
    REGISTERED = '등록 완료'
    ALREADY_REGISTERED = '이미 등록된 공구'
    HOOK_NOT_FREE = '걸이가 비어 있지 않음'
    NOT_FOUND = '공구를 찾지 못함'
    PICK_FAILED = '잡지 못함'
    SLIPPED = '드는 중 미끄러짐'
    TILT_UNKNOWN = '기울기를 재지 못함'
    STILL_TILTED = '파지점을 옮겨도 기울어짐'
    HANG_FAILED = '걸지 못함'
    HANG_NOT_CONFIRMED = '걸렸는지 확인하지 못함'
    PUT_DOWN_FAILED = '내려놓지 못함. 공구를 들고 있을 수 있음'


@dataclass(frozen=True)
class Result:
    outcome: Outcome
    grasps: tuple = ()  # 시도한 파지점
    record: ToolRecord = None

    @property
    def needs_human(self):
        return self.outcome not in (Outcome.REGISTERED, Outcome.ALREADY_REGISTERED)


def register_new_tool(robot, vision, store, hook, max_tries=3):
    """처음 잡은 것까지 max_tries번 안에 균형을 찾아 hook에 걸고 등록한다."""
    if max_tries < 1:
        raise ValueError('max_tries는 1 이상이어야 한다')
    tried = []

    def finish(outcome, record=None):
        return Result(outcome, tuple(tried), record)

    def put_down_then(outcome):
        return finish(outcome if robot.put_down() else Outcome.PUT_DOWN_FAILED)

    shape = vision.find_tool()
    if shape is None:
        return finish(Outcome.NOT_FOUND)
    if store.get(shape.name) is not None:
        return finish(Outcome.ALREADY_REGISTERED)
    if not store.is_free(hook):
        return finish(Outcome.HOOK_NOT_FREE)

    adjuster = GraspAdjuster(shape.s_min, shape.s_max)
    s = adjuster.clamp(shape.first_grasp)

    while True:
        tried.append(s)
        if not robot.pick(shape.name, s, shape.width):
            return finish(Outcome.PICK_FAILED)
        if not robot.lift():
            return put_down_then(Outcome.SLIPPED)
        tilt = vision.measure_tilt()
        if tilt is None:
            return put_down_then(Outcome.TILT_UNKNOWN)
        if adjuster.is_level(tilt):
            break

        s = adjuster.next_grasp(s, tilt)
        if s is None or len(tried) >= max_tries:
            return put_down_then(Outcome.STILL_TILTED)
        if not robot.put_down():
            return finish(Outcome.PUT_DOWN_FAILED)

    if not robot.hang(hook):
        return put_down_then(Outcome.HANG_FAILED)
    if not vision.is_hung(shape.name, hook):
        return finish(Outcome.HANG_NOT_CONFIRMED)

    record = ToolRecord(shape.name, hook, s, shape.width)
    store.save(record)
    return finish(Outcome.REGISTERED, record)
