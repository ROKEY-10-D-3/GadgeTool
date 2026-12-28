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
    task.db, task.fake = db, move
    yield task
    task.close()


def test_번호를_바꿔도_같은_후크에_걸고_기록(task):
    action, tool, _ = understand("망치 갖다 놔", {"망치": {"hammer"}}, {1, 2, 3})
    task.send(action, tool)
    task.job.result(3)
    task.db.ready.assert_called_once_with("hammer")
    task.fake.setup.assert_called_once_with("hammer", [RIGHT, LEFT], tt.SCENE, [("wrench", [STRAIGHT])])
    assert [h[0] for h in task.fake.hooks] == ["3행 16-17열", "3행 18-19열"]
    task.fake.run.assert_called_once()
    task.fake.close.assert_called_once()
    task.db.hung.assert_called_once_with("hammer", [RIGHT, LEFT], "tool_task")


@pytest.mark.parametrize("result", [False, None, tt.Stop("놓쳤습니다"), RuntimeError("오류")])
def test_실패하거나_그만두면_기록하지_않음(task, result):
    task.fake.run.side_effect = [result]
    task.send("return")
    task.job.result(3)
    task.fake.close.assert_called_once()
    task.db.hung.assert_not_called()
    assert tt.log.warning.called or tt.log.error.called


def test_다_걸고_온_뒤의_취소는_걸린_것으로_기록(task):
    task.fake.run.side_effect = lambda: task.cancel.set() or True
    task.send("return")
    task.job.result(3)
    task.db.hung.assert_called_once()
    assert not task.stuck


def test_걸고_나서_DB가_끊기면_기록_실패를_알림(task):
    task.db.hung.side_effect = PlaceError("연결 끊김")
    task.send("return")
    task.job.result(3)
    assert "남기지 못했습니다" in tt.log.error.call_args.args[0]
    task.send("return")                          # 같은 후크로 또 가지 않는다
    task.fake.run.assert_called_once()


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
    move, started = task.fake, threading.Event()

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
    move, start = task.fake, Mock()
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
    task.fake.run.side_effect = lambda: task.fake.ask("Enter", "확인") == ""
    task.send("return")
    assert waiting.wait(3)
    if not eof:
        task.send("cancel")
    task.job.result(3)
    task.fake.close.assert_called_once()
    task.db.hung.assert_not_called()
    assert ("입력" if eof else "정지 요청") in tt.log.warning.call_args.args[0]


def grab(move, gripped=True):
    """진짜 fingers를 가짜 그리퍼로 돌린다. 앞의 것은 오므릴 폭, 60은 벌릴 폭"""
    move.found = SimpleNamespace(grasp=SimpleNamespace(close_to=8, open_to=60))
    move.connect_gripper()
    move.rg.wait.return_value = tt.grip.GRIPPED if gripped else 0


@pytest.fixture
def gripper(monkeypatch):
    rg = Mock()
    rg.width.return_value = 14
    raw = rg.move

    def connect(self):
        rg.move, self.rg = raw, rg
    monkeypatch.setattr(tt.Return, "connect_gripper", connect)
    rg.sent = raw
    return rg


def test_이동_중_취소하면_화면이_멈춰_있어도_바로_정지(task):
    move, started, free = task.fake, threading.Event(), threading.Event()
    stopped = threading.Event()                 # 이동 명령이 정지보다 늦게 닿을 수 있어 두 번 넘게 보낸다
    move.robot.halt.side_effect = lambda: move.robot.halt.call_count > 1 and stopped.set()

    def start():
        started.set()
        assert free.wait(3)                     # 로봇 응답을 기다리느라 다음 확인을 못 하는 때
    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    task.send("return")
    assert started.wait(3)
    task.send("cancel")
    assert stopped.wait(1)
    free.set()
    task.job.result(3)
    assert not move.moving and task.move is None and not task.halter.is_alive()


def test_쥔_채_실패하면_다음_명령을_받지_않음(task, gripper):
    def run():
        grab(task.fake)
        task.fake.fingers(8)
        raise tt.Stop("놓쳤습니다")
    task.fake.run.side_effect = run
    task.send("return")
    task.job.result(3)
    task.db.lost.assert_called_once_with("hammer", [RIGHT, LEFT])
    task.db.hung.assert_not_called()
    job = task.job
    task.send("return")
    assert task.job is job and "다시 켜세요" in tt.log.warning.call_args.args[0]


def test_못_잡아_다시_벌렸으면_다음_명령을_받음(task, gripper):
    def run():
        grab(task.fake, gripped=False)
        task.fake.fingers(8)
        gripper.width.return_value = 60
        task.fake.fingers(60)
        raise tt.Stop("잡지 못했습니다")
    task.fake.run.side_effect = run
    task.send("return")
    task.job.result(3)
    assert not task.stuck
    task.db.lost.assert_not_called()


@pytest.mark.parametrize("fails", [True, False])
def test_놓은_뒤에도_돌아와야_끝난_것(task, gripper, monkeypatch, fails):
    def hang_up(self):
        gripper.width.return_value = 60
        self.fingers(60)
        if fails:
            raise tt.Stop("빠지다 멈춤")
    monkeypatch.setattr(tt.Return, "hang_up", hang_up)

    def run():
        grab(task.fake)
        task.fake.fingers(8)
        task.fake.hang_up()
        return True
    task.fake.run.side_effect = run
    task.send("return")
    task.job.result(3)
    assert bool(task.stuck) == fails and task.db.hung.called != fails


def test_그리퍼_준비를_보는_사이_취소하면_보내지_않음(task, gripper):
    gripper.check_ready.side_effect = task.cancel.set

    def run():
        grab(task.fake)
        task.fake.fingers(60)
    task.fake.run.side_effect = run
    task.send("return")
    task.job.result(3)
    gripper.check_ready.assert_called_once()
    gripper.sent.assert_not_called()


def test_모르는_후크는_묻고_모르는_물건은_거절(task):
    hooks = task.db.state.return_value["hooks"]
    hooks[0]["state"] = "확인 못 함"
    assert tt.hooks(task.db, "hammer")[2] == ["1번 비어 있음"]
    hooks[2]["state"] = "확인 못 함"             # 예전 기록이 남아 있어도 묻는다
    assert tt.hooks(task.db, "hammer")[2] == ["1번 비어 있음", "3번 렌치"]
    hooks[2]["state"] = FULL
    hooks[2]["tools"] = []
    with pytest.raises(PlaceError, match="모르는 물건"):
        tt.hooks(task.db, "hammer")


def test_비었는지_먼저_묻고_아니라면_그만둠(task, monkeypatch):
    asked, answers = [], iter(["\n", "\n"])
    monkeypatch.setattr(tt.sys, "stdin", Mock(isatty=lambda: True, readline=lambda: next(answers)))
    monkeypatch.setattr(tt.termios, "tcflush", lambda *_: None)
    monkeypatch.setattr(tt.Return, "show", lambda self, note: asked.append(note))
    monkeypatch.setattr(tt.select, "select", lambda *_: ([1], [], []))
    task.fake.cancel, task.fake.unsure = task.cancel, ["1번 비어 있음"]
    assert task.fake.ask("Enter", "둘레") == "" and asked == ["후크를 확인하세요", "둘레"]
    answers = iter(["n\n"])                     # Enter만 승인이다
    task.fake.unsure = ["1번 비어 있음"]
    with pytest.raises(tt.Stop, match="기록과 달라"):
        task.fake.ask("Enter", "둘레")


def test_오므리라고_보내기_전에_멈추면_쥔_것이_아님(task, gripper):
    gripper.check_ready.side_effect = tt.grip.GripError("안전 스위치")

    def run():
        grab(task.fake)
        task.fake.fingers(8)
    task.fake.run.side_effect = run
    task.send("return")
    task.job.result(3)
    assert not task.stuck
    task.db.lost.assert_not_called()


@pytest.mark.parametrize("where", ["닫기", "DB"])
def test_걸고_난_뒤의_오류로_같은_후크에_또_가지_않음(task, where):
    (task.fake.close if where == "닫기" else task.db.hung).side_effect = RuntimeError("오류")
    task.send("return")
    task.job.result(3)
    task.db.hung.assert_called_once()
    assert bool(task.stuck) == (where == "DB")
