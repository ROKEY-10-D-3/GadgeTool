from types import SimpleNamespace
from unittest.mock import Mock, mock_open

import numpy as np
import pytest

from gt_task import ruler_task as task, voice_ears


@pytest.mark.parametrize('stage', ['출발', '카운트', '직전', '이동', '누름'])
@pytest.mark.parametrize('action', ['stop', 'cancel'])
def test_자_멈춤(monkeypatch, stage, action):
    moves = []
    robot = Mock(busy=lambda: False, posx=lambda: [0] * 6)
    robot.call.side_effect = lambda name, **kw: moves.append(kw['pos'][2])

    class Fake(task.rl.Hold):
        def __init__(self):
            self.ros = SimpleNamespace(node=node)
            self.robot, self.gripper = robot, Mock()
            self.table_z = 0
            self.goal, self.above, self.start = ([0, 0, z, 0, 0, 0] for z in (10, 20, 30))

        def show(self, note):
            if (stage, note) in [('카운트', 'STARTING SOON'), ('이동', 'MOVING'), ('누름', 'HOLDING')]:
                self.ears.put(SimpleNamespace(action=action))

        def go(self):
            self.move(self.goal, 'MOVING')

        def move(self, pose, note):
            if stage == '직전':
                self.ears.put(SimpleNamespace(action=action))
            try:
                self.robot.call('motion/move_line', pos=pose)
                self.show(note)
            except task.rh.Stop:
                self.robot.stop()
                raise

        def press(self, still):
            self.key = False
            self.look('HOLDING')
            assert self.key
            return []

        make_plan = clear = close = lambda self: None
        tip = lambda self, width: 0
        lower = lambda *a: True
        rest = lambda *a: np.zeros((10, 3))
        let_go = lambda self: stage != '누름'

    def accepted(*tones):
        if stage == '출발' and tones == (880, 1175):
            node.create_subscription.call_args.args[2](SimpleNamespace(action=action))

    node = Mock()
    monkeypatch.setattr(voice_ears, 'typed', Mock(side_effect=['자 잡아줘', 'q']))
    monkeypatch.setattr(voice_ears, 'beep', accepted)
    monkeypatch.setattr(task.rh, 'WAIT', task.rh.WAIT)
    monkeypatch.setattr(task.rl, 'Hold', Fake)
    monkeypatch.setattr(task.rl, 'open', mock_open(), raising=False)
    monkeypatch.setattr(task.rh, 'note', Mock())
    monkeypatch.setattr(task.cv2, 'namedWindow', Mock())
    monkeypatch.setattr(task, 'COUNT', 1)
    monkeypatch.setattr(task, 'time', Mock(time=Mock(side_effect=[0, .1, 1])))
    monkeypatch.setattr(task, 'beep', Mock())
    monkeypatch.setattr(task.sys, 'stdin', Mock(isatty=lambda: False))
    monkeypatch.setattr(task.sys, 'argv', ['ruler_task', 'run'])
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    if stage in ('직전', '이동') or (stage == '누름' and action == 'stop'):
        with pytest.raises(task.rh.Stop):
            task.run()
        robot.stop.assert_called()
        assert moves == ([] if stage == '직전' else [10])
    else:
        task.run()
        assert moves == ([10, 10, 20, 30] if stage == '누름' else [])
