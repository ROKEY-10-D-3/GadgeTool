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
from dataclasses import dataclass
from enum import Enum

from gt_task.grasp_adjust import GraspAdjuster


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
