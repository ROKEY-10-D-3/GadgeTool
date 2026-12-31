"""ROS, 로봇, DB 없이 voice_command 콜백과 작업 스레드를 확인한다."""
import time
import threading
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from std_msgs.msg import String

from gt_control.rack import board_return as br
from gt_control.rack import hang
from gt_task import task_state as ts
from gt_task import tool_task as tt
from gt_task.places import EMPTY, FULL, PlaceError, understand

STRAIGHT, LEFT, RIGHT = "r2c9-10", "r2c15-16", "r2c17-18"


class FakeReturn(tt.VoiceReturn):
    def __init__(self):
        self.cfg = dict(table_z=42.639, table_width=1.0)
        self.ros, self.robot = Mock(), Mock()
        self.robot.clients = {}
        self.ros.node.get_node_names.return_value = ["gt_control"]
        self.run, self.close = Mock(return_value=True), Mock()
        self.setup = Mock(wraps=self.setup)


class FakeTake(tt.VoiceTake):
    def __init__(self):
        self.ros, self.robot, self.rg, self.expected, self.wide = Mock(), Mock(), Mock(), 17.0, 29.0
        self.robot.clients = {}
        self.ros.node.get_node_names.return_value = ["gt_control"]
        self.run, self.close, self.setup = Mock(return_value=True), Mock(), Mock()


@pytest.fixture
def task(monkeypatch):
    monkeypatch.setattr(tt, "SCENE", Path(__file__).resolve().parents[2] / "gt_control/test/scene")
    db, node, move, take = Mock(), Mock(), FakeReturn(), FakeTake()
    db.take_plan.side_effect = lambda tool: [{"tool": tool, "from": [STRAIGHT], "to": "table"}]
    db.ready.return_value = [1, 2]                 # 1번과 3번을 바꿨다
    db.state.return_value = dict(homes={"hammer": [RIGHT, LEFT]}, hooks=[
        dict(id=RIGHT, no=1, state=EMPTY, tools=[]),
        dict(id=LEFT, no=2, state=EMPTY, tools=[]),
        dict(id=STRAIGHT, no=3, state=FULL, tools=[dict(tool="wrench")])])
    node.get_node_names.return_value = []
    node.get_parameter.return_value.value = True
    monkeypatch.setattr(tt, "Places", Mock(return_value=db))
    monkeypatch.setattr(tt, "VoiceReturn", Mock(return_value=move))
    monkeypatch.setattr(tt, "VoiceTake", Mock(return_value=take))
    monkeypatch.setattr(tt.board_take, "blocking", Mock(return_value=[]))
    monkeypatch.setattr(tt.settings, "load", dict)
    monkeypatch.setattr(tt.grip, "robot_lock", Mock(side_effect=nullcontext))
    monkeypatch.setattr(tt, "log", Mock())
    task = tt.ToolTask(node)
    _, topic, put, _ = node.create_subscription.call_args.args
    assert topic == "voice_command"
    task.send = lambda action, tool="hammer": put(SimpleNamespace(action=action, tool=tool))
    task.db, task.fake, task.take, task.task = db, move, take, task
    yield task
    task.close()


def test_YOLO가_없고_물을_수도_없으면_출발하지_않음(task, monkeypatch):
    move = task.fake
    monkeypatch.setattr(tt, "ToolEyes", Mock(side_effect=tt.NoEyes("꺼짐")))
    move.confirm = False
    with pytest.raises(tt.Stop, match="확인 없이"):
        move.setup("wrench", [STRAIGHT], tt.SCENE)


def test_끝나면_YOLO를_닫음():
    move = object.__new__(tt.VoiceReturn)
    move.eyes, move.rg = Mock(), Mock()
    with pytest.raises(AttributeError):          # 연결한 적이 없어 ROS 쪽은 닫을 것이 없다
        move.close()
    move.eyes.close.assert_called_once()


def test_사람이_걸린_것을_봤으면_걸림으로_적음(task):
    task.fake.run.side_effect = lambda: setattr(task.fake, "seen", True) or True
    task.send("return")
    task.job.result(3)
    task.db.hung.assert_called_once_with("hammer", [RIGHT, LEFT], "tool_task")
    task.db.lost.assert_not_called()


def test_반납할_때_얇은_렌치만_낮게_솟은_것도_찾음(task, monkeypatch):
    eyes = Mock(side_effect=[tt.NoEyes("꺼짐"), Mock()])
    monkeypatch.setattr(tt, "ToolEyes", eyes)
    move = task.fake
    rack, tools = hang.load(tt.SCENE)
    monkeypatch.setattr(hang, "load", lambda scene: (rack, tools))
    move.setup("wrench", [STRAIGHT], tt.SCENE)
    assert (move.clear, move.min_rise) == (0.5, 4)
    move.setup("hammer", [RIGHT, LEFT], tt.SCENE)
    assert (move.clear, move.min_rise) == (0.5, 8)
    tools["wrench"]["thick"] = 12
    move.setup("wrench", [STRAIGHT], tt.SCENE)
    assert (move.clear, move.min_rise) == (0.5, 8)


def test_반납_후_걸림은_미확인(task):
    action, tool, _ = understand("망치 갖다 놔", {"망치": {"hammer"}}, {1, 2, 3})
    task.send(action, tool)
    task.job.result(3)
    task.db.ready.assert_called_once_with("hammer")
    task.fake.setup.assert_called_once_with("hammer", [RIGHT, LEFT], tt.SCENE, [("wrench", [STRAIGHT])])
    assert [h[0] for h in task.fake.hooks] == ["2행 15-16열", "2행 17-18열"]
    task.fake.run.assert_called_once()
    task.fake.close.assert_called_once()
    task.db.hung.assert_not_called()
    task.db.lost.assert_not_called()
    task.db.hung_unseen.assert_called_once_with("hammer", [RIGHT, LEFT], "tool_task")
    assert "확인하지 못" in task.state.current()[1] and "확인하지 못" in tt.log.info.call_args.args[0]


@pytest.mark.parametrize("result", [False, None, tt.Stop("놓쳤습니다"), RuntimeError("오류")])
def test_실패하거나_그만두면_기록하지_않음(task, result):
    task.fake.run.side_effect = [result]
    task.send("return")
    task.job.result(3)
    task.fake.close.assert_called_once()
    task.db.hung.assert_not_called()
    task.db.lost.assert_not_called()
    task.db.hung_unseen.assert_not_called()
    assert tt.log.warning.called or tt.log.error.called


def test_돌아온_뒤의_취소도_걸림은_미확인(task):
    task.fake.run.side_effect = lambda: task.cancel.set() or True
    task.send("return")
    task.job.result(3)
    task.db.hung_unseen.assert_called_once()
    assert not task.stuck


def test_걸고_나서_DB가_끊기면_기록_실패를_알림(task):
    task.db.hung_unseen.side_effect = PlaceError("연결 끊김")
    task.send("return")
    task.job.result(3)
    assert task.state.current()[0] == "잠김" and "저장" in task.state.current()[1]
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


def test_다른_노드의_명령은_무시함(task):
    for action in ("hold", "release", "register", "stop"):
        task.send(action)
    assert not tt.log.mock_calls and task.job is None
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
    monkeypatch.setattr(br.sys, "stdin", Mock(isatty=lambda: True, readline=lambda: ""))
    monkeypatch.setattr(tt.Return, "show", lambda *_: waiting.set())
    monkeypatch.setattr(br.select, "select", lambda *_: ([eof] if eof and waiting.is_set() else [], [], []))
    start = Mock()
    task.fake.run.side_effect = lambda: task.fake.ready_for("시작", np.zeros(6)) and start()
    task.send("return")
    assert waiting.wait(3)
    if not eof:
        task.send("cancel")
    task.job.result(3)
    task.fake.close.assert_called_once()
    task.db.hung.assert_not_called()
    task.db.lost.assert_not_called()
    start.assert_not_called()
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
    monkeypatch.setattr(br.Pick, "connect_gripper", connect)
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
    assert bool(task.stuck) == fails and (task.db.lost if fails else task.db.hung_unseen).called and not task.db.hung.called
    assert "후크에 걸렸는지는 확인하지 못" in task.state.current()[1]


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
    monkeypatch.setattr(br.sys, "stdin", Mock(isatty=lambda: True, readline=lambda: next(answers)))
    monkeypatch.setattr(tt.Return, "show", lambda self, note: asked.append(note))
    ready = iter([False, True] * 3)
    monkeypatch.setattr(br.select, "select", lambda *_: ([1] if next(ready) else [], [], []))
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
    (task.fake.close if where == "닫기" else task.db.hung_unseen).side_effect = RuntimeError("오류")
    task.send("return")
    task.job.result(3)
    task.db.hung_unseen.assert_called_once()
    assert bool(task.stuck) == (where == "DB")


@pytest.mark.parametrize("action, x", [("deliver", 450), ("deliver_left", 550), ("deliver_right", 350)])
def test_말한_쪽에_놓고_기록(task, action, x):
    task.send(action, "wrench")
    task.job.result(3)
    tt.board_take.blocking.assert_called_once_with({}, "wrench", [STRAIGHT], tt.SCENE, [], (x, 0, -90))
    task.take.setup.assert_called_once_with("wrench", [STRAIGHT], tt.SCENE, [], (x, 0, -90))
    kind, text = task.state.current()
    assert kind == "완료" and {450: "가운데", 550: "왼쪽", 350: "오른쪽"}[x] in text and "렌치를" in text
    assert f"x {x}" in task.take.plan_text and not task.take.unsure
    task.db.hung.assert_not_called()
    task.db.lies.assert_called_once_with("wrench", "책상", "tool_task", left=EMPTY)
    tt.VoiceReturn.assert_not_called()
    assert not task.stuck


@pytest.mark.parametrize("plan, why", [
    ([{"tool": "hammer", "from": [STRAIGHT]}, {"tool": "wrench", "from": [STRAIGHT]}], "망치에 가려"), ([{"tool": "wrench", "from": []}], "이미 책상")])
def test_뺄_수_없으면_움직이지_않음(task, plan, why):
    task.db.take_plan.side_effect = lambda tool: plan
    task.send("deliver", "wrench")
    task.job.result(3)
    assert task.state.current()[0] == "거절"
    assert why in tt.log.warning.call_args.args[0]
    tt.VoiceTake.assert_not_called()


def test_오래된_기록은_움직이기_전에_물음(task):
    task.db.take_plan.side_effect = lambda tool: [{"tool": tool, "from": [STRAIGHT], "recheck": True}]
    assert tt.taking(task.db, "wrench") == ([STRAIGHT], [], ["3번에 렌치"])


@pytest.mark.parametrize("stage, stuck, lost, desk", [("앞", False, 0, 0), ("후크", True, 0, 0), ("쥠", True, 1, 0), ("놓음", True, 0, 1)])
def test_빼다가_멈춘_곳에_따라_기록(task, monkeypatch, stage, stuck, lost, desk):
    take, widths = task.take, []
    raw = take.rg.move
    monkeypatch.setattr(br.Pick, "connect_gripper", lambda self: setattr(self.rg, "move", raw))
    monkeypatch.setattr(tt.board_take.Take, "follow", lambda *a: None)
    monkeypatch.setattr(tt.board_take.Take, "open_hand", lambda self: self.rg.move(self.wide, 30))

    def run():
        take.connect_gripper()
        take.open_hand()                                 # 가기 전에 벌리는 것은 놓은 것이 아니다
        if stage != "앞":
            take.follow([], "자루 감싸기")
        if stage in ("쥠", "놓음"):
            take.rg.move(7, 30)
        if stage == "놓음":
            take.open_hand()
        raise tt.Stop("멈춤")
    take.run.side_effect = run
    task.send("deliver", "wrench")
    task.job.result(3)
    assert task.state.current()[0] == ("잠김" if stuck else "중단")
    assert bool(task.stuck) == stuck and task.db.lost.call_count == lost and task.db.lies.call_count == desk
    task.send("return")
    task.job.result(3)
    assert tt.VoiceReturn.called != stuck


def test_진짜_순서로_끝까지_가면_풀림(monkeypatch):
    take = FakeTake()
    take.engaged = True
    del take.run
    monkeypatch.setattr(tt.Look, "run", lambda self: False)
    assert take.run() is False and take.engaged
    monkeypatch.setattr(tt.Look, "run", lambda self: True)
    assert take.run() is True and not take.engaged


def test_빼러_가는_중에도_취소하면_바로_정지(task):
    move, started, stopped = task.take, threading.Event(), threading.Event()
    move.robot.halt.side_effect = stopped.set

    def start():
        started.set()
        assert stopped.wait(3)
    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    task.send("deliver", "wrench")
    assert started.wait(3)
    task.send("cancel")
    task.job.result(3)
    assert stopped.is_set() and not move.moving
    task.db.lies.assert_not_called()


def test_확인하는_사이에_옮겨졌으면_빼지_않음(task):
    task.db.state.return_value["hooks"][2].update(state=EMPTY, tools=[])
    with pytest.raises(PlaceError, match="바뀌었습니다"):
        tt.taking(task.db, "wrench")


def test_노드를_찾는_사이에_취소해도_그리퍼를_움직이지_않음(task, gripper):
    def names():
        task.cancel.set()
        return ["gt_control"]

    def run():
        grab(task.fake)
        task.fake.ros.node.get_node_names.side_effect = names
        task.fake.fingers(8)
    task.fake.run.side_effect = run
    task.send("return")
    task.job.result(3)
    gripper.sent.assert_not_called()


def test_정지에_답이_없어도_멈출_때까지_다시_보냄(task):
    move, started, tries, enough = task.take, threading.Event(), [], threading.Event()

    def halt():
        tries.append(1)
        if len(tries) >= 3:
            enough.set()
        raise RuntimeError("답 없음")
    move.robot.halt.side_effect = halt

    def start():
        started.set()
        assert enough.wait(3)
    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    move.close.side_effect = lambda: tries.append("닫음") or (not task.halter.is_alive() or tries.append("너무 이름"))
    task.send("deliver", "wrench")
    assert started.wait(3)
    task.send("stop")
    task.job.result(3)
    assert len(tries) >= 4 and tries[-1] == "닫음"


@pytest.mark.parametrize("answers", [True, False])
def test_답이_없던_정지가_다음_작업을_멈추지_않음(task, monkeypatch, answers):
    """답을 못 받은 정지가 드라이버에 밀려 있으면 다음 이동 중에 닿는다. 뒤에 보낸 정지의 답을 받아야 다 처리된 것이다."""
    monkeypatch.setattr(tt, "HEARD", 0.3)
    move, started, sent, first = task.take, threading.Event(), [], threading.Event()

    def halt():
        sent.append(move.moving)
        first.set()
        if move.moving or not answers:
            raise tt.Stop("답 없음")
    move.robot.halt.side_effect = halt

    def start():
        started.set()
        assert first.wait(3)
        raise tt.Stop("멈춤")
    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    task.send("deliver", "wrench")
    assert started.wait(3)
    task.send("stop")
    task.job.result(5)
    assert sent[0] and not sent[-1] and not task.halter.is_alive()
    assert bool(task.stuck) is not answers
    assert task.state.current()[0] == ("취소" if answers else "잠김")
    move.run.reset_mock(side_effect=True)
    task.send("deliver", "wrench")
    task.job.result(3)
    assert move.run.called is answers


@pytest.mark.parametrize("first, later, locked", [("없음", "없음", True), ("없음", "받음", False), ("거부", "없음", False), ("받음", "없음", False)])
def test_이상으로_멈출_때_정지에_답이_없으면_잠금(task, monkeypatch, first, later, locked):
    """취소하지 않았어도 밀린 정지가 다음 이동에 닿을 수 있다. 거부는 답을 받은 것이다."""
    from gt_control.common.robot import Robot
    monkeypatch.setattr(tt, "HEARD", 0.2)
    robot, answers = object.__new__(Robot), iter([first])

    def call(name, /, timeout=None, check=True, **kw):
        assert name == "motion/move_stop"
        answer = next(answers, later)
        if answer == "없음":
            raise tt.Stop("로봇 응답이 없습니다")
        if check and answer == "거부":
            raise tt.Stop("로봇이 명령을 거부했습니다")
        return SimpleNamespace(success=answer == "받음")
    robot.call, robot.push = call, lambda: np.zeros(3)
    move = task.take
    move.robot = robot

    def start():
        raise tt.Stop("큰 힘")
    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    task.send("deliver", "wrench")
    task.job.result(5)
    assert not task.cancel.is_set() and bool(task.stuck) is locked
    assert task.state.current()[0] == ("잠김" if locked else "중단")


def test_벌렸는데도_잡음_신호가_있으면_쥔_것으로_봄(task, gripper):
    def run():
        grab(task.fake)
        task.fake.fingers(8)
        gripper.width.return_value = 60
        gripper.wait.return_value = tt.grip.GRIPPED
        task.fake.fingers(60)
        raise tt.Stop("멈춤")
    task.fake.run.side_effect = run
    task.send("return")
    task.job.result(3)
    assert task.stuck


def test_이동_중에_노드를_끄면_정지하고_끝남(task):
    move, started, stopped = task.take, threading.Event(), threading.Event()
    move.robot.halt.side_effect = stopped.set

    def start():
        started.set()
        assert stopped.wait(3)
    move.run.side_effect = lambda: move.watch(start, lambda: (1, 0), 5, "이동")
    task.send("deliver", "wrench")
    assert started.wait(3)
    task.close()
    assert stopped.is_set() and task.job.done()
    move.close.assert_called_once()


def test_발행이_막혀도_정지하고_기록함(task):
    blocked, free, started, stopped = (threading.Event() for _ in range(4))

    def publish(message):
        blocked.set()
        free.wait(4)
        raise RuntimeError("발행 실패")

    def start():
        started.set()
        assert stopped.wait(2)

    task.state.pub.publish.side_effect = publish
    task.fake.robot.halt.side_effect = stopped.set
    task.fake.run.side_effect = lambda: task.fake.watch(start, lambda: (1, 0), 5, "이동: 내려가기")
    try:
        task.send("return")
        assert started.wait(1) and blocked.wait(1)
        task.send("deliver")
        kind, words = task.state.current()
        assert kind == "이동 중" and "내려가기" in words and "새 요청" in words
        task.send("stop")
        task.job.result(2)
        assert stopped.is_set() and task.state.current()[0] == "취소"
        task.send("deliver_left", "wrench")
        task.job.result(1)
        task.db.lies.assert_called_once()
        assert task.state.current()[0] == "완료"
    finally:
        free.set()


def test_터미널이_없으면_중단(task, monkeypatch):
    monkeypatch.setattr(br.sys, "stdin", Mock(isatty=lambda: False))
    task.fake.run.side_effect = lambda: task.fake.ask("Enter", "확인")
    task.send("return")
    task.job.result(3)
    assert task.state.current()[0] == "중단" and "터미널" in task.state.current()[1]


def test_확인_중_q로_취소(task, monkeypatch):
    monkeypatch.setattr(br.sys, "stdin", Mock(isatty=lambda: True, readline=lambda: "q\n"))
    monkeypatch.setattr(br.select, "select", lambda *_: ([1] if shown else [], [], []))
    shown = []
    monkeypatch.setattr(tt.Return, "show", lambda *_: shown.append(task.state.current()))
    task.fake.run.side_effect = lambda: task.fake.ask("팔 둘레를 비우고 Enter (끝내기 q): ", "확인") == ""
    task.send("return")
    task.job.result(3)
    assert shown[0][0] == "확인 대기" and "팔 둘레" in shown[0][1]
    assert task.state.current()[0] == "취소"
    task.db.hung.assert_not_called()


@pytest.mark.parametrize("text, keep", [
    ("  움직이기 전에 확인하세요(2번 비어 있음; 놓을 자리 x 550, y 0 둘레가 비어 있음). 실제로도 그러면 Enter, 다르면 q: ", "2번 비어 있음; 놓을 자리 x 550"),
    ("  팔 둘레를 비우고 Enter (홈포즈로 갑니다, 끝내기 q): ", "팔 둘레"),
    ("  Enter = 자루 감싸기, q = 여기서 멈춤: ", "자루 감싸기"),
    ("  치운 뒤 Enter = 이어서, q = 끝내기: ", "치워"),
    ("  공구를 다시 놓고 Enter = 다시 찾기, q = 끝내기: ", "다시 찾"),
    ("  파란 막대가 잡을 곳, 빨간 화살표가 머리 쪽입니다. Enter = 맞음, r = 다시 찾기, q = 끝내기: ", "빨간 화살표"),
    ("  머리 밑면이 두 후크보다 높고, 손잡이가 후크 사이에 있는지 보세요. 맞으면 Enter = 걸기, q = 멈춤: ", "손잡이가 후크 사이"),
    ("  망치가 걸렸는지 보세요. Enter = 뒤로 빠지기, q = 멈춤: ", "망치가 걸렸는지"),
])
def test_터미널_안내(text, keep):
    words = ts.question(text, "확인")
    assert keep in words and words.endswith(ts.ENTER)
    assert "=" not in words and "q" not in words and words.count("Enter") == 1


@pytest.mark.parametrize("kind, seconds", [("거절", 10), ("중단", 10), ("취소", 5), ("완료", 5)])
def test_대기로_돌아가기(monkeypatch, kind, seconds):
    clock = SimpleNamespace(monotonic=Mock(return_value=100))
    monkeypatch.setattr(ts, "time", clock)
    state = ts.TaskState(Mock())
    try:
        state.tell(kind, "결과")
        clock.monotonic.return_value += seconds - 0.1
        assert state.current() == (kind, "결과")
        clock.monotonic.return_value = 100 + seconds
        assert state.current()[0] == "대기"
    finally:
        state.close()


def test_바로_보내고_다시_보냄():
    node, sent = Mock(), Queue()
    node.create_publisher.return_value.publish.side_effect = lambda msg: sent.put(msg.data)
    state = ts.TaskState(node)
    try:
        node.create_publisher.assert_called_once_with(String, "task_state", 10)
        assert sent.get(timeout=1).startswith("[tool_task] 대기 · ")
        state.tell("확인 대기", "후크 확인")
        assert sent.get(timeout=0.5) == "[tool_task] 확인 대기 · 후크 확인"
        assert sent.get(timeout=1.5) == "[tool_task] 확인 대기 · 후크 확인"
        state.notice(stopping=True)
        assert "멈춤 요청" in sent.get(timeout=0.5)
        state.tell("잠김", "멈춤")
        state.tell("취소", "끝")
        assert state.current() == ("잠김", "멈춤")
    finally:
        state.close()


@pytest.fixture
def covered(task):
    """다른 후크의 렌치가 망치를 가린다. 책상에 놓으면 다음 조회에 반영한다."""
    db, state = task.db, task.db.state.return_value
    state.update(lying=[], blocks=[])
    for h in state["hooks"][:2]:
        h.update(state=FULL, tools=[dict(tool="hammer")])
    task.second = FakeTake()
    tt.VoiceTake.side_effect = [task.take, task.second]
    task.state.tell = Mock(wraps=task.state.tell)

    def plan(tool):
        ids = [h["id"] for h in state["hooks"] if any(t["tool"] == tool for t in h["tools"])]
        return [{"tool": tool, "from": ids}]

    def lies(tool, place, by, left):
        for h in state["hooks"]:
            if h["tools"] == [dict(tool=tool)]:
                h.update(state=left, tools=[])
        state["lying"].append(dict(tool=tool, place=place))
        state["blocks"].clear()

    db.take_plan.side_effect, db.lies.side_effect = plan, lies
    tt.board_take.blocking.side_effect = lambda cfg, tool, ids, scene, hung, spot, placed=(): ["wrench"] if tool == "hammer" and "wrench" in dict(hung) else []
    return task


@pytest.mark.parametrize("action, x, side", [("deliver", 450, 350), ("deliver_left", 550, 350), ("deliver_right", 350, 550)])
def test_가리면_먼저_옆에_놓고_다시_읽음(covered, action, x, side):
    task = covered
    events = Mock()
    for name, fn in [("plan", task.db.take_plan), ("lies", task.db.lies), ("first", task.take.run), ("second", task.second.run)]:
        events.attach_mock(fn, name)
    task.send(action)
    task.job.result(3)
    assert [(name, *args[:1]) for name, args, _ in events.mock_calls] == [
        ("plan", "hammer"), ("plan", "wrench"), ("first",), ("lies", "wrench"),
        ("plan", "hammer"), ("second",), ("lies", "hammer")]
    tt.grip.robot_lock.assert_called_once()
    spot, at = (x, 0, -90), (side, 0, -90)
    target = call({}, "hammer", [RIGHT, LEFT], tt.SCENE, [], spot, placed=[("wrench", at)])
    assert tt.board_take.blocking.call_args_list == [
        call({}, "hammer", [RIGHT, LEFT], tt.SCENE, [("wrench", [STRAIGHT])], spot),
        call({}, "wrench", [STRAIGHT], tt.SCENE, [("hammer", [RIGHT, LEFT])], at),
        target, target]
    assert task.take.cancel is task.second.cancel is task.cancel
    task.take.setup.assert_called_once_with("wrench", [STRAIGHT], tt.SCENE, [("hammer", [RIGHT, LEFT])], (side, 0, -90))
    task.second.setup.assert_called_once_with("hammer", [RIGHT, LEFT], tt.SCENE, [], (x, 0, -90), placed=[("wrench", (side, 0, -90))])
    told = task.take.plan_text
    assert all(s in told for s in ("렌치", "망치", f"x {x}", f"x {side}"))
    assert [c.args[0] for c in task.state.tell.call_args_list].count("완료") == 1
    assert task.state.current()[0] == "완료"


def test_옆에_놓은_렌치에_막히면_렌치도_빼지_않음(covered):
    def blocking(cfg, tool, ids, scene, hung, spot, placed=()):
        if placed == [("wrench", (350, 0, -90))] and not hung and spot == (550, 0, -90):
            raise tt.Stop("놓은 렌치와 여유가 없습니다.")
        return ["wrench"] if "wrench" in dict(hung) else []

    tt.board_take.blocking.side_effect = blocking
    covered.send("deliver_left")
    covered.job.result(3)
    assert covered.state.current() == ("거절", "놓은 렌치와 여유가 없습니다.")
    tt.VoiceTake.assert_not_called()
    covered.db.lies.assert_not_called()


@pytest.mark.parametrize("calculated", [[], ["wrench"], ["pliers"]])
def test_사람이_남긴_가림과_계산을_합침(covered, calculated):
    task = covered
    task.db.state.return_value["blocks"].append(dict(front="wrench", back="hammer", how="front"))
    task.db.take_plan.side_effect = [[{"tool": "wrench", "from": [STRAIGHT]}, {"tool": "hammer", "from": [RIGHT, LEFT]}],
                                     [{"tool": "hammer", "from": [RIGHT, LEFT]}]]
    tt.board_take.blocking.side_effect = [calculated, [], [], []]
    task.send("deliver")
    task.job.result(3)
    if calculated == ["pliers"]:
        tt.VoiceTake.assert_not_called()
        assert "둘 이상" in task.state.current()[1]
    else:
        assert task.state.current()[0] == "완료"
        task.second.run.assert_called_once()


@pytest.mark.parametrize("when", ["저장", "연결 닫기", "재조회"])
def test_사이에_취소하면_첫_기록만_남김(covered, when):
    task = covered
    db, reached = task.db, threading.Event()
    save = db.lies.side_effect

    def pause(*args, **kw):
        reached.set()
        assert task.cancel.wait(3)
        if when == "저장":
            save(*args, **kw)
        return db.state.return_value

    if when == "저장":
        db.lies.side_effect = pause
    elif when == "연결 닫기":
        task.take.close.side_effect = pause
    else:
        db.state.side_effect = lambda: pause() if db.lies.called else db.state.return_value
    task.send("deliver")
    assert reached.wait(3) and task.move is None
    task.send("stop" if when == "연결 닫기" else "cancel")
    task.job.result(3)
    assert task.cancel.is_set() and task.state.current()[0] == "취소"
    assert "렌치는 책상 오른쪽" in task.state.current()[1]
    db.lies.assert_called_once_with("wrench", "책상", "tool_task", left=EMPTY)
    tt.VoiceTake.assert_called_once()


@pytest.mark.parametrize("change", ["후크", "앞 공구", "다른 공구", "책상", "계산", "DB"])
def test_다시_읽은_계획이_다르면_멈춤(covered, change):
    task = covered
    state = task.db.state.return_value

    def change_plan():
        if change == "후크":
            state["hooks"][0].update(state=EMPTY, tools=[])
        elif change == "앞 공구":
            task.db.take_plan.side_effect = lambda tool: [{"tool": "pliers"}, {"tool": tool}]
        elif change == "다른 공구":
            state["hooks"][2].update(state=FULL, tools=[dict(tool="pliers")])
        elif change == "책상":
            state["lying"].clear()
        elif change == "계산":
            tt.board_take.blocking.side_effect = [["pliers"]]
        else:
            task.db.state.side_effect = PlaceError("DB 끊김")

    task.take.close.side_effect = change_plan
    task.send("deliver")
    task.job.result(3)
    tt.VoiceTake.assert_called_once()
    assert task.state.current()[0] == "중단" and "렌치는 책상 오른쪽" in task.state.current()[1]
    assert not task.stuck


@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("stage", ["준비", "취소", "후크", "손", "책상", "저장", "닫기"])
def test_두_공구_단계별_실패(covered, second, stage):
    task = covered
    move = task.second if second else task.take
    if stage == "준비":
        move.setup.side_effect = tt.Stop("길이 없습니다.")
    elif stage == "취소":
        move.run.return_value = False
    elif stage == "저장":
        save = task.db.lies.side_effect
        def fail(tool, *args, **kw):
            if tool == ("hammer" if second else "wrench"):
                raise PlaceError("DB 끊김")
            save(tool, *args, **kw)
        task.db.lies.side_effect = fail
    elif stage == "닫기":
        move.close.side_effect = RuntimeError("닫기 실패")
    else:
        move.engaged, move.where = True, "걸이" if stage == "후크" else stage
        move.run.side_effect = tt.Stop("중단")

    task.send("deliver")
    task.job.result(3)
    kind, text = task.state.current()
    locked = stage in ("후크", "손", "책상", "저장")
    assert bool(task.stuck) == locked and (kind == "잠김") == locked
    assert (kind == "취소") == (stage == "취소")
    assert ("렌치는 책상 오른쪽" in text) == (second or stage in ("책상", "저장", "닫기"))
    assert task.db.lost.call_count == (stage == "손")
    assert task.db.lies.call_count == second + (stage in ("책상", "저장", "닫기"))
    assert tt.VoiceTake.call_count == 1 + second
    assert all(c.args[0] != "완료" for c in task.state.tell.call_args_list)


def test_같은_후크에_뒤_공구가_있어도_거절(covered):
    task = covered
    task.db.state.return_value["hooks"][0]["tools"].append(dict(tool="pliers"))
    task.send("deliver")
    task.job.result(3)
    assert "같은 후크" in task.state.current()[1]
    tt.VoiceTake.assert_not_called()


@pytest.mark.parametrize("args, confirm, count", [([], True, 1), (["--go"], True, 1), (["--step"], True, 4), ([], False, 0)])
def test_앞_공구까지_한번에_확인(covered, args, confirm, count):
    task, ask = covered, Mock(return_value="")
    parser = tt.argparse.ArgumentParser()
    tt.step_option(parser)
    task.go = not parser.parse_args(args).step
    task.node.get_parameter.return_value.value = confirm
    for move in (task.take, task.second):
        move.ask = ask
        move.robot.posj.return_value = np.zeros(6)
        move.run.side_effect = lambda m=move: m.ready_for("출발", np.zeros(6)) and m.ready_for("잡기", np.zeros(6))
    task.send("deliver")
    task.job.result(3)
    assert task.state.current()[0] == "완료" and ask.call_count == count
    plan = task.take.plan_text
    assert "렌치: 3번 후크 → 책상 오른쪽" in plan and "망치: 1, 2번 후크 → 책상 가운데" in plan
    assert call("확인 중", plan) in task.state.tell.call_args_list and call(plan) in tt.log.info.call_args_list
    if count:
        assert plan in ask.call_args_list[0].args[0]


def test_답이_필요하면_앞_공구도_빼지_않음(covered):
    covered.node.get_parameter.return_value.value = False
    covered.db.state.return_value["hooks"][0]["state"] = "확인 못 함"
    covered.send("deliver")
    covered.job.result(3)
    assert "1번" in covered.state.current()[1]
    tt.VoiceTake.assert_not_called()
    covered.db.lies.assert_not_called()


def test_다음_명령부터_confirm_변경_반영(task):
    move = task.fake
    move.ask = Mock(return_value="")
    move.robot.posj.return_value = np.zeros(6)
    move.run.side_effect = lambda: move.ready_for("시작", np.zeros(6))
    for confirm in (False, True):
        task.node.get_parameter.return_value.value = confirm
        task.send("return")
        task.job.result(3)
        assert task.state.current()[0] == "완료" and move.ask.call_count == int(confirm)


@pytest.mark.parametrize("confirm", [True, False])
@pytest.mark.parametrize("second", [False, True])
def test_길을_계산하며_후크가_미확인으로_바뀌면_출발하지_않음(covered, confirm, second):
    covered.node.get_parameter.return_value.value = confirm
    hook = covered.db.state.return_value["hooks"][0]
    blocking = tt.board_take.blocking.side_effect

    def change(*args, **kw):
        if covered.db.lies.called == second:
            hook["state"] = "확인 못 함"
        return blocking(*args, **kw)

    tt.board_take.blocking.side_effect = change
    covered.send("deliver")
    covered.job.result(3)
    kind, text = covered.state.current()
    assert kind == ("중단" if second else "거절") and tt.CHANGED in text
    assert tt.VoiceTake.call_count == int(second)


@pytest.mark.parametrize("key", ["stop", "cancel", "q", "ㅂ"])
@pytest.mark.parametrize("stage", ["힘", "준비", "팔", "손", "순응"])
def test_단계_사이_정지_뒤_명령을_보내지_않음(task, gripper, monkeypatch, key, stage):
    move, start, pending = task.fake, Mock(), []
    task.node.get_parameter.return_value.value = False
    monkeypatch.setattr(br.sys, "stdin", Mock(isatty=lambda: True, readline=lambda: pending.pop()))
    monkeypatch.setattr(br.select, "select", lambda *_: (pending, [], []))

    def interrupt():
        if key in ("stop", "cancel"):
            task.send(key)
        else:
            pending.append(key + "\n")

    def run():
        from dsr_msgs2 import srv
        from gt_control.common.robot import Robot
        while task.job is None:                  # 실제로는 한 스레드가 명령을 차례로 받아, 등록된 뒤에만 정지가 온다
            time.sleep(0.001)
        client = Mock(call_async=start)
        move.robot.clients = {"motion/move_joint": (client, srv.MoveJoint),
                              "force/task_compliance_ctrl": (Mock(call_async=start), srv.TaskComplianceCtrl)}
        grab(move)
        move.robot.posj.return_value = np.zeros(6)
        assert move.ready_for("처음", np.zeros(6))
        if stage == "순응":
            move.robot.busy.side_effect = [False, False]
            assert not move.robot.busy()
            move.check_stop()
            move.robot.busy.side_effect = lambda: interrupt() or False
            move.robot.call = partial(Robot.call, move.robot)
            Robot.compliance(move.robot, tt.board_take.STIFFNESS)
        elif stage == "팔":
            def prepare():
                interrupt()
                client.call_async(None)
            move.watch(prepare, lambda: (0, 0), 1, "이동")
        elif stage == "힘":
            move.robot.push.side_effect = interrupt
            move.watch(start, lambda: (0, 0), 1, "이동")
        else:
            if stage == "손":
                move.sending = lambda width: interrupt() or dict(engaged=True)
            else:
                gripper.check_ready.side_effect = interrupt
            move.fingers(8)
    move.run.side_effect = run
    task.send("return")
    task.job.result(3)
    start.assert_not_called()
    gripper.sent.assert_not_called()
    task.db.lost.assert_not_called()
    assert "정지" in tt.log.warning.call_args.args[0]

@pytest.mark.parametrize("outcome", ["성공", "실패", "중단", "취소", "변경"])
def test_음성으로_잰_뒤에만_인출(task, monkeypatch, outcome):
    from gt_voice.command import parse

    move = task.take
    del move.run
    events = []
    measuring, resume = threading.Event(), threading.Event()

    def inspect(self, measure):
        events.append("측정")
        if outcome == "실패":
            raise tt.Stop("사진에 깊이가 없습니다.")
        if outcome == "취소":
            measuring.set()
            assert resume.wait(3)
        if outcome == "변경":
            task.db.state.return_value["hooks"][0]["state"] = FULL
        self.shift = (3, 2)
        return outcome != "중단"

    def pull(self):
        events.append(("인출", self.shift))
        return True

    monkeypatch.setattr(tt.Look, "inspect", inspect)
    monkeypatch.setattr(tt.board_take.Take, "run", pull)
    result = parse("렌치 왼쪽에 줘", {"렌치": {"wrench"}})
    assert result.action == "deliver_left" and result.tool == "wrench"
    task.put(tt.VoiceCommand(action=result.action, tool=result.tool))
    if outcome == "취소":
        assert measuring.wait(3)
        task.send("cancel")
        resume.set()
    task.job.result(3)
    assert events == (["측정", ("인출", (3, 2))] if outcome == "성공" else ["측정"])
    assert task.db.lies.call_count == int(outcome == "성공")
    assert task.state.current()[0] == {"성공": "완료", "중단": "취소", "취소": "취소"}.get(outcome, "중단")


def test_망치_앞의_렌치도_각각_재고_빼기(covered, monkeypatch):
    from gt_voice.command import parse

    events = []
    for move in (covered.take, covered.second):
        del move.run

    def inspect(self, measure):
        events.append(("측정", self.setup.call_args.args[0]))
        return True

    def pull(self):
        events.append(("인출", self.setup.call_args.args[0]))
        return True

    monkeypatch.setattr(tt.Look, "inspect", inspect)
    monkeypatch.setattr(tt.board_take.Take, "run", pull)
    result = parse("망치 줘", {"망치": {"hammer"}})
    covered.put(tt.VoiceCommand(action=result.action, tool=result.tool))
    covered.job.result(3)
    assert events == [("측정", "wrench"), ("인출", "wrench"), ("측정", "hammer"), ("인출", "hammer")]
    assert covered.state.current()[0] == "완료"


def lay(task, *rows):
    task.db.state.return_value["lying"] = [dict(tool=t, place="책상", by=by) for t, by in rows]


@pytest.mark.parametrize("action, x", [("deliver", 550), ("deliver_left", 550), ("deliver_right", 350)])
def test_앞에_놓은_공구를_피해_놓음(task, action, x):
    lay(task, ("hammer", "tool_task"))
    task.task.spots["hammer"] = tt.SPOT
    task.send(action, "wrench")
    task.job.result(3)
    task.take.setup.assert_called_once_with("wrench", [STRAIGHT], tt.SCENE, [], (x, 0, -90), placed=[("hammer", tt.SPOT)])
    assert task.state.current()[0] == "완료" and not task.take.begun and task.task.spots["wrench"] == (x, 0, -90)


def test_옆_공구에_닿으면_다음_자리(task):
    lay(task, ("hammer", "tool_task"))
    task.task.spots["hammer"] = tt.SPOT
    tt.board_take.blocking.side_effect = lambda *a, **k: (_ for _ in ()).throw(tt.Stop("좁음")) if a[5][0] == 550 else []
    task.send("deliver", "wrench")
    task.job.result(3)
    assert task.take.setup.call_args.args[4] == (350, 0, -90)


@pytest.mark.parametrize("action, used", [("deliver_left", ["deliver_left"]), ("deliver", list(tt.SPOTS))])
def test_자리가_차면_움직이지_않고_치우라고_함(task, action, used):
    names = ["hammer", "pliers", "saw"][:len(used)]
    lay(task, *((n, "tool_task") for n in names))
    task.task.spots.update(zip(names, (tt.SPOTS[u] for u in used)))
    task.send(action, "wrench")
    task.job.result(3)
    assert task.state.current()[0] == "거절" and "망치 치웠어" in task.state.current()[1]
    tt.VoiceTake.assert_not_called()


def test_어디_놓였는지_모르는_공구는_출발_전에_물음(task):
    lay(task, ("hammer", "사람"))
    task.task.spots["hammer"] = tt.SPOTS["deliver_left"]        # 사람이 옮겼으면 놓았던 자리를 믿지 않는다
    task.send("deliver", "wrench")
    task.job.result(3)
    assert task.take.unsure == ["책상의 망치: 놓을 자리에 없음"]
    assert "placed" not in task.take.setup.call_args.kwargs


def test_말로_건_공구도_다시_뺄_수_있음(task):
    """걸린 것을 못 봤으면 후크는 확인 못 함이고, 뺄 때 사람에게 묻는다."""
    task.db.state.return_value["hooks"][2]["state"] = "확인 못 함"
    task.send("deliver", "wrench")
    task.job.result(3)
    assert task.take.unsure == ["3번 렌치"] and task.state.current()[0] == "완료"


def test_앞_공구를_놓을_곳도_찬_자리를_피함(covered):
    lay(covered, ("saw", "tool_task"))
    covered.task.spots["saw"] = tt.SPOTS["deliver_right"]
    covered.send("deliver")
    covered.job.result(3)
    assert covered.take.setup.call_args.args[4] == tt.SPOTS["deliver_left"]
    assert covered.second.setup.call_args.kwargs["placed"] == [("saw", tt.SPOTS["deliver_right"]), ("wrench", tt.SPOTS["deliver_left"])]


def test_옮기는_사이_책상에_더_놓이면_멈춤(covered):
    covered.take.run.side_effect = lambda: covered.db.state.return_value["lying"].append(dict(tool="saw", place="책상", by="사람")) or True
    covered.send("deliver")
    covered.job.result(3)
    covered.second.run.assert_not_called()
    assert covered.state.current()[0] == "중단"
