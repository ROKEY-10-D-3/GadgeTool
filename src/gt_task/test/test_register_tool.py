import math

import pytest

from gt_task.register_tool import Tilt
from gt_task.register_tool import Outcome, ToolShape, register_new_tool


class FakeWorld:
    """robot, vision, store를 겸한다. 무게중심에서 15 mm 넘게 벗어나면 기운다고 가정한다."""

    def __init__(self, center=0.20, first=0.15, fail=(), used_hooks=()):
        self.center = center
        self.shape = ToolShape('hammer', first, 0.05, 0.28, 0.03)
        self.fail = set(fail)
        self.used_hooks = set(used_hooks)
        self.saved = {}
        self.calls = []
        self.holding = False
        self.s = None

    def _do(self, name):
        self.calls.append(name)
        return name not in self.fail

    def pick(self, name, s, width):
        assert not self.holding
        self.s = s
        self.holding = self._do('pick')
        return self.holding

    def lift(self):
        assert self.holding
        return self._do('lift')

    def put_down(self):
        assert self.holding
        ok = self._do('put_down')
        self.holding = not ok
        return ok

    def hang(self, hook):
        assert self.holding
        ok = self._do('hang')
        self.holding = not ok
        return ok

    def find_tool(self):
        return self.shape if self._do('find') else None

    def measure_tilt(self):
        if not self._do('tilt'):
            return None
        offset = self.center - self.s
        angle = math.radians(5 if abs(offset) <= 0.015 else 25)
        return Tilt(angle, 1 if offset >= 0 else -1)

    def is_hung(self, name, hook):
        return self._do('check_hung')

    def get(self, name):
        return self.saved.get(name)

    def is_free(self, hook):
        return hook not in self.used_hooks

    def save(self, record):
        self.saved[record.name] = record


def run(world):
    return register_new_tool(world, world, world, 'A3')


@pytest.mark.parametrize('center, tries', [(0.15, 1), (0.18, 2), (0.12, 2), (0.21, 3), (0.09, 3)])
def test_registers_after_adjusting(center, tries):
    world = FakeWorld(center=center)
    result = run(world)
    assert result.outcome is Outcome.REGISTERED
    assert not result.needs_human
    assert len(result.grasps) == tries
    assert abs(result.record.grasp - center) <= 0.015
    assert not world.holding


def test_registered_tool_can_be_looked_up_next():
    world = FakeWorld()
    result = run(world)
    assert world.get('hammer') == result.record
    assert result.record.hook == 'A3'
    world.calls.clear()
    assert run(world).outcome is Outcome.ALREADY_REGISTERED
    assert world.calls == ['find']


def test_asks_human_after_three_tries():
    world = FakeWorld(center=0.27)
    result = run(world)
    assert result.outcome is Outcome.STILL_TILTED
    assert result.needs_human
    assert result.grasps == pytest.approx((0.15, 0.18, 0.21))
    assert world.calls.count('put_down') == 3
    assert not world.holding
    assert not world.saved


@pytest.mark.parametrize('step, outcome, holding', [
    ('find', Outcome.NOT_FOUND, False),
    ('pick', Outcome.PICK_FAILED, False),
    ('lift', Outcome.SLIPPED, False),
    ('tilt', Outcome.TILT_UNKNOWN, False),
    ('hang', Outcome.HANG_FAILED, False),
    ('check_hung', Outcome.HANG_NOT_CONFIRMED, False),
    ('put_down', Outcome.PUT_DOWN_FAILED, True),
])
def test_failure_is_never_registered(step, outcome, holding):
    world = FakeWorld(fail=[step])
    result = run(world)
    assert result.outcome is outcome
    assert result.needs_human
    assert world.holding is holding
    assert not world.saved


def test_does_not_move_when_hook_is_used():
    world = FakeWorld(used_hooks=['A3'])
    assert run(world).outcome is Outcome.HOOK_NOT_FREE
    assert 'pick' not in world.calls
