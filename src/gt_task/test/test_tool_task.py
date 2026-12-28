"""ROS, 로봇, DB 없이 voice_command 콜백과 작업 스레드를 확인한다."""
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gt_task import tool_task as tt
from gt_task.places import EMPTY, FULL, PlaceError, understand

STRAIGHT, LEFT, RIGHT = "r3c10-11", "r3c16-17", "r3c18-19"


class FakeReturn(tt.VoiceReturn):
    def __init__(self):
        self.ros, self.robot = Mock(), Mock()
        self.ros.node.get_node_names.return_value = ["gt_control"]
        self.run, self.close = Mock(return_value=True), Mock()
        self.setup = Mock(wraps=self.setup)


@pytest.fixture
def task(monkeypatch):
    db, node, move = Mock(), Mock(), FakeReturn()
    db.ready.return_value = [1, 2]                 # 1번과 3번을 바꿨다
    db.state.return_value = dict(homes={"hammer": [RIGHT, LEFT]}, hooks=[
        dict(id=RIGHT, no=1, state=EMPTY, tools=[]),
        dict(id=LEFT, no=2, state=EMPTY, tools=[]),
        dict(id=STRAIGHT, no=3, state=FULL, tools=[dict(tool="wrench")])])
    node.get_node_names.return_value = []
    monkeypatch.setattr(tt, "Places", Mock(return_value=db))
    monkeypatch.setattr(tt, "VoiceReturn", Mock(return_value=move))
    monkeypatch.setattr(tt.settings, "load", dict)
    monkeypatch.setattr(tt.grip, "robot_lock", Mock(side_effect=nullcontext))
    monkeypatch.setattr(tt, "log", Mock())
    task = tt.ToolTask(node)
    _, topic, put, _ = node.create_subscription.call_args.args
    assert topic == "voice_command"
    task.send = lambda action, tool="hammer": put(SimpleNamespace(action=action, tool=tool))
    task.db, task.move = db, move
    yield task
    task.close()


def test_번호를_바꿔도_같은_후크에_걸고_기록(task):
    action, tool, _ = understand("망치 갖다 놔", {"망치": {"hammer"}}, {1, 2, 3})
    task.send(action, tool)
    task.job.result(3)
    task.db.ready.assert_called_once_with("hammer")
    task.move.setup.assert_called_once_with("hammer", [RIGHT, LEFT], tt.SCENE, [("wrench", [STRAIGHT])])
    assert [h[0] for h in task.move.hooks] == ["3행 16-17열", "3행 18-19열"]
    task.move.run.assert_called_once()
    task.move.close.assert_called_once()
    task.db.hung.assert_called_once_with("hammer", [RIGHT, LEFT], "tool_task")


@pytest.mark.parametrize("result", [False, None, tt.Stop("놓쳤습니다"), RuntimeError("오류")])
def test_실패하거나_그만두면_기록하지_않음(task, result):
    task.move.run.side_effect = [result]
    task.send("return")
    task.job.result(3)
    task.move.close.assert_called_once()
    task.db.hung.assert_not_called()
    assert tt.log.warning.called or tt.log.error.called


def test_끝나기_직전_취소는_기록하지_않고_다음_명령은_받음(task):
    task.move.run.side_effect = lambda: task.cancel.set() or True
    task.send("return")
    task.job.result(3)
    task.db.hung.assert_not_called()
    task.move.run.side_effect = None
    task.send("return")
    task.job.result(3)
    task.db.hung.assert_called_once()


def test_걸고_나서_DB가_끊기면_기록_실패를_알림(task):
    task.db.hung.side_effect = PlaceError("연결 끊김")
    task.send("return")
    task.job.result(3)
    assert "DB 기록" in tt.log.error.call_args.args[0]
    task.move.run.assert_called_once()


@pytest.mark.parametrize("why", ["자리 없음", "DB 끊김", "번호 변경", "잠금", "자 고정"])
def test_시작할_수_없으면_연결하지_않음(task, why):
    if why == "자리 없음":
        task.db.ready.side_effect = PlaceError(why)
    elif why == "DB 끊김":
        task.db.state.side_effect = PlaceError(why)
    elif why == "번호 변경":
        task.db.ready.return_value = [2, 3]
    elif why == "잠금":
        tt.grip.robot_lock.side_effect = tt.grip.GripError(why)
    else:
        task.node.get_node_names.return_value = ["gt_control"]
    task.send("return")
    task.job.result(3)
    tt.VoiceReturn.assert_not_called()
    task.db.hung.assert_not_called()
    tt.log.warning.assert_called_once()


def test_자_명령은_무시하고_전달은_안_된다고_알림(task):
    task.send("hold")
    task.send("release")
    assert not tt.log.mock_calls
    task.send("deliver")
    assert "빼는 동작" in tt.log.warning.call_args.args[0]
    assert task.job is None
    tt.Places.assert_not_called()
    tt.VoiceReturn.assert_not_called()


def test_작업_중_거절하고_이동_중_정지(task):
    move, started = task.move, threading.Event()

    def start():
        started.set()
        assert task.cancel.wait(3)

    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    task.send("return")
    assert started.wait(3)
    task.send("return")
    task.send("deliver")
    assert tt.log.warning.call_count == 2
    task.send("stop")
    task.job.result(3)
    move.robot.stop.assert_called_once()
    move.run.assert_called_once()
    task.db.hung.assert_not_called()


def test_이동_직전_취소하면_출발하지_않음(task):
    move, start = task.move, Mock()
    move.robot.push.side_effect = task.cancel.set
    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    task.send("return")
    task.job.result(3)
    move.robot.push.assert_called_once()
    start.assert_not_called()
    task.db.hung.assert_not_called()


@pytest.mark.parametrize("eof", [True, False])
def test_입력이_끊기거나_확인_중_취소하면_끝남(task, monkeypatch, eof):
    waiting = threading.Event()
    monkeypatch.setattr(tt.sys, "stdin", Mock(isatty=lambda: True, readline=lambda: ""))
    monkeypatch.setattr(tt.termios, "tcflush", lambda *_: None)
    monkeypatch.setattr(tt.Return, "show", lambda *_: waiting.set())
    monkeypatch.setattr(tt.select, "select", lambda *_: ([eof] if eof else [], [], []))
    task.move.run.side_effect = lambda: task.move.ask("Enter", "확인") == ""
    task.send("return")
    assert waiting.wait(3)
    if not eof:
        task.send("cancel")
    task.job.result(3)
    task.move.close.assert_called_once()
    task.db.hung.assert_not_called()
    assert ("입력" if eof else "정지 요청") in tt.log.warning.call_args.args[0]
