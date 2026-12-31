"""자 누르기, 든 자 잡기, 새 공구 등록, 너트 맞추기를 말로 시켰을 때. 가짜 팔, 카메라, DB를 쓴다. 저장소 루트에서 pytest로 실행."""
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gt_task import give_task as gt
from gt_task import side_jobs as sj
from gt_task import tool_task as tt
from gt_task.tools import new_tool, tool_form
from gt_voice.command import parse

WARN = sj.Warned.warn
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/gt_control/test"), str(ROOT / "src/gt_task/test")]
try:
    import test_ruler_catch as ruler_sim
    from test_tool_grab import FakeSide, SideGrab, quick  # noqa: F401
    from test_tool_store import World
finally:
    del sys.path[:2]


@pytest.fixture
def world(monkeypatch):
    node = Mock()
    node.get_node_names.return_value = []
    node.get_parameter.return_value.value = True
    monkeypatch.setattr(gt.grip, "robot_lock", nullcontext)
    monkeypatch.setattr(sj, "COUNT", 0.0)
    monkeypatch.setattr(sj, "no_window", lambda: False)
    keys = []                                                    # 터미널에 친 줄들
    monkeypatch.setattr(sj, "sys", SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True, readline=lambda: keys.pop(0))))
    monkeypatch.setattr(sj, "select", SimpleNamespace(select=lambda r, *_: (r if keys else [], [], [])))
    task = gt.GiveTask(node)
    task.quiet = task.record_db = True
    states, tell, rest = [], task.state.tell, threading.Event()
    task.state.tell = lambda kind, text: (states.append((kind, text)), tell(kind, text))

    def send(action, tool=""):
        task.put(tt.VoiceCommand(action=action, tool=tool))

    def say(text):
        said = parse(text, {})
        send(said.action, said.tool)
        task.job.result(60)
        return states[-1]

    def until(ready, seconds=20):
        end = time.monotonic() + seconds
        while not ready():
            assert time.monotonic() < end, states
            rest.wait(0.005)                                     # 시험이 time.sleep을 바꿔 두기도 한다
    yield SimpleNamespace(task=task, send=send, say=say, states=states, until=until, node=node, keys=keys)
    task.close()


# 말 ------------------------------------------------------------------------------
@pytest.mark.parametrize("text, want", [
    ("자 좀 잡아줘", ("hold", "")), ("들고 있는 자 잡아 줘", ("catch", "")), ("자 받아 줘", ("catch", "")), ("너트에 맞춰 줘", ("nut", "")),
    ("새 공구 등록해 줘", ("register", "")), ("다시 재서 등록해 줘", ("register", "")), ("이거 등록해 줘", ("register", "|")),
    ("이거 빨간 망치야, 등록해 줘", ("register", "빨간 망치|")), ("두께 5.5밀리로 등록해 줘", ("register", "|5.5")),
    ("두께는 십이 밀리고 파란 펜치라고 등록해 주세요", ("register", "파란 펜치|12")),
    ("망치 등록하지 마", ("", "")), ("망치 등록해?", ("", "")), ("망치 3번 자리 등록해 줘", ("", "")), ("너트 조여 줘", ("", "")), ("두께 얇은 거로 등록해 줘", ("", ""))])
def test_말을_알아듣는다(text, want):
    assert parse(text, {"망치": {"hammer"}})[:2] == want


# 자 누르기 ------------------------------------------------------------------------
class Ruler(sj.VoiceHold):
    """내려가고 올라가는 순서만 흉내 내는 자 누르기. hold와 press는 진짜다."""
    pushing = False

    def __init__(self):
        self.did, self.key = [], False
        self.ros = SimpleNamespace(node=Mock())
        self.ros.node.get_node_names.return_value = []
        self.robot = Mock(busy=lambda: False, posx=lambda: [0, 0, 100.0, 0, 0, 0], unheard=False)
        self.robot.call.side_effect = lambda name, **kw: self.did.append("고침")
        self.gripper, self.table_z = Mock(), 0.0
        self.goal, self.above, self.start = [0] * 6, [1] * 6, [2] * 6
        self.setup()

    def move(self, pose, note):
        self.check_stop()
        self.did.append(note)

    def settle(self, seconds, still):
        self.pushing = True
        time.sleep(0.01)
        self.look("HOLDING (ESC OR ENTER = RELEASE)")
        return None if self.key else self.pushed

    def lower(self, *a, **k):
        self.check_stop()
        self.did.append("LOWERING")
        return True

    pushed = 10.0
    let_go = lambda self: self.freed
    make_plan = clear = close = lambda self: None
    go = lambda self: self.move(self.goal, "MOVING")
    tip = lambda self, width: 0.0
    rest = lambda self, *a: np.zeros((60, 6))


@pytest.fixture
def ruler(world, monkeypatch, tmp_path):
    arm = Ruler()
    monkeypatch.setattr(sj, "VoiceHold", lambda: arm)
    monkeypatch.setattr("gt_control.ruler.ruler_hold.HERE", str(tmp_path))
    monkeypatch.setattr("gt_control.ruler.ruler_hover.HERE", str(tmp_path))
    monkeypatch.setattr("gt_control.ruler.ruler_hover.Hover.show", lambda self, note: None)
    return arm


@pytest.mark.parametrize("word", ["release", "cancel"])
def test_자를_누르다가_놓으라고_하면_올라와서_돌아간다(world, ruler, word):
    world.send("hold")
    world.until(lambda: ruler.holding and ruler.pushing)
    world.send(word)
    world.task.job.result(20)
    assert world.states[-1] == ("완료", "자를 놓고 돌아왔어요.") and not world.task.stuck
    assert ruler.did[-3:] == ["GOING UP"] * 2 + ["GOING BACK"]
    ruler.robot.halt.assert_not_called()


def test_자를_누르다가_멈추라고_하면_그_자리에_서고_잠근다(world, ruler):
    world.send("hold")
    world.until(lambda: ruler.holding and ruler.pushing)
    world.send("stop")
    world.task.job.result(20)
    assert world.states[-1][0] == "취소" or world.states[-1][0] == "잠김"
    assert "잠김" in [k for k, _ in world.states] and world.task.stuck and "GOING UP" not in ruler.did
    assert ruler.robot.stop.called


@pytest.mark.parametrize("line, kept", [("멈춰\n", True), ("q\n", True), ("\n", False), ("놔줘\n", False), ("취소\n", False)])
def test_누르는_중에_터미널에_친_말도_같은_뜻이다(world, ruler, line, kept):
    world.send("hold")
    world.until(lambda: ruler.holding and ruler.pushing)
    world.keys.append(line)
    world.task.job.result(20)
    assert bool(world.task.stuck) == kept and ("GOING UP" in ruler.did) != kept


def test_입력이_끊긴_것은_놓으라는_말이_아니다(world, ruler):
    world.send("hold")
    world.until(lambda: ruler.holding and ruler.pushing)
    world.keys.append("")
    world.until(lambda: not world.keys)
    assert not ruler.freed and not world.task.job.done()
    world.send("release")
    world.task.job.result(20)


def test_자에_닿지_않고_돌아왔으면_완료라고_하지_않는다(world, ruler):
    ruler.lower = lambda *a, **k: False
    world.send("hold")
    world.task.job.result(20)
    assert world.states[-1][0] == "중단" and "GOING BACK" in ruler.did and not world.task.stuck


def test_힘을_고치기_직전에_놓으라고_하면_더_누르지_않는다(world, ruler):
    ruler.pushed = 2.0                                    # 힘이 모자라 더 누르려고 한다
    settle = Ruler.settle
    ruler.settle = lambda *a: (settle(ruler, *a), ruler.release())[0]
    world.send("hold")
    world.task.job.result(20)
    assert "고침" not in ruler.did and world.states[-1][0] == "완료"


def test_쥔_자가_없을_때의_놔줘는_움직이지_않는다(world):
    world.send("release")
    assert world.task.job is None and world.states[-1] == ("거절", "지금 누르거나 잡고 있는 자가 없어요.")


def test_다른_일을_하는_중에는_자를_잡지_않는다(world, ruler):
    world.send("hold")
    world.until(lambda: ruler.holding)
    first = world.task.job
    world.send("hold")
    world.send("nut")
    assert world.task.job is first and "작업 중이라" in world.task.state.current()[1]
    world.send("release")
    first.result(20)


def test_다른_제어_프로그램이_켜져_있으면_거절한다(world, ruler):
    world.node.get_node_names.return_value = ["gt_control"]
    assert world.say("자 좀 잡아줘")[0] == "거절" and not ruler.did


@pytest.mark.parametrize("text", ["자 좀 잡아줘", "들고 있는 자 잡아 줘", "너트에 맞춰 줘"])
def test_움직이기_전에_묻도록_켰으면_움직이지_않는다(world, ruler, text):
    world.task.quiet = False
    assert world.say(text)[0] == "거절" and not ruler.did


# 든 자 잡기 -----------------------------------------------------------------------
@pytest.fixture
def held(world, monkeypatch):
    c, robot = ruler_sim.rig(monkeypatch)
    monkeypatch.setattr(sj.Warned, "warn", lambda self, *a: self.check_stop())
    c.__class__ = sj.VoiceCatch
    for name in ("state", "pulled", "tcp_ok"):
        c.__dict__.pop(name, None)
    robot.q, robot.state, robot.unheard = ruler_sim.HOME.copy(), lambda: 1, False
    robot.halt = lambda: robot.did.append(("halt", 0))
    c.tcp_ok, c.close, c.hold = lambda: None, lambda: None, 0.0
    c.ros = SimpleNamespace(node=Mock())
    c.ros.node.get_node_names.return_value = []
    monkeypatch.setattr(sj, "VoiceCatch", lambda: c)
    return SimpleNamespace(arm=c, robot=robot)


def test_든_자를_잡았다가_놔줘라고_하면_놓고_홈으로(world, held):
    world.send("catch")
    world.until(lambda: held.arm.holding)
    assert held.arm.engaged and world.states[-1][0] == "확인 대기"
    world.send("release")
    world.task.job.result(20)
    assert world.states[-1] == ("완료", "자를 돌려드리고 돌아왔어요.") and not world.task.stuck
    assert np.allclose(held.robot.q, ruler_sim.HOME) and held.robot.w == ruler_sim.rc.OPEN


def test_든_자를_쥔_채_멈추면_벌리지_않고_잠근다(world, held):
    world.send("catch")
    world.until(lambda: held.arm.holding)
    before = len([d for d in held.robot.did if d[0] == "fingers"])
    world.send("stop")
    world.task.job.result(20)
    assert world.task.stuck.startswith("자를 누르거나 쥔 채") and len([d for d in held.robot.did if d[0] == "fingers"]) == before


def test_출발_전에_멈추라고_하면_움직이지_않는다(world, held, monkeypatch):
    monkeypatch.setattr(sj.Warned, "warn", lambda self, *a: (world.task.halt(), self.check_stop()))
    assert world.say("들고 있는 자 잡아 줘")[0] == "취소" and not held.robot.did and not world.task.stuck


def test_문_것을_확인하는_중의_취소도_놓고_돌아간다(world, held):
    held.arm.felt = lambda: (world.send("cancel") if held.arm.engaged else None, (False, held.robot.w))[1]
    kind, _ = world.say("들고 있는 자 잡아 줘")
    assert kind == "완료" and not world.task.stuck and np.allclose(held.robot.q, ruler_sim.HOME) and held.robot.w == ruler_sim.rc.OPEN


@pytest.mark.parametrize("watching", [True, False])
def test_창이_없으면_화면을_보는_사람이_있어야_움직인다(world, held, monkeypatch, watching):
    monkeypatch.setattr(sj, "no_window", lambda: True)
    monkeypatch.setattr(sj, "Web", lambda node: SimpleNamespace(show=lambda img: None, lost=lambda: not watching))
    monkeypatch.setattr(sj.Warned, "warn", WARN)
    held.arm.ros.frame = lambda: (0, np.zeros((4, 4, 3), np.uint8), None)
    world.send("catch")
    if watching:
        world.until(lambda: held.arm.gripped)
        world.send("release")
    world.task.job.result(20)
    assert (world.states[-1][0] == "완료") == watching and bool(held.robot.did) == watching


def test_잡으러_가다가_멈추면_정지를_보낸다(world, held):
    start = held.robot.start_joint
    held.robot.start_joint = lambda *a: (start(*a), world.send("stop"))
    assert world.say("들고 있는 자 잡아 줘")[0] == "취소"
    assert ("stop", 0) in held.robot.did and [d[0] for d in held.robot.did].count("joint") == 1 and not world.task.stuck


# 새 공구 등록 ---------------------------------------------------------------------
class Grab(sj.VoiceGrab, SideGrab):
    connect_gripper = SideGrab.connect_gripper
    close = setup = lambda self: None


@pytest.fixture
def desk(world, monkeypatch, tmp_path):
    arm = Grab(30)
    arm.side_eye = FakeSide(arm, 1.0)
    arm.ros = SimpleNamespace(node=Mock())
    arm.ros.node.get_node_names.return_value = []
    monkeypatch.setattr(gt.settings, "load", lambda: {})
    monkeypatch.setattr(sj, "VoiceGrab", lambda cfg: arm)
    store = World()
    run = store.graph.run                                        # 가짜 DB는 이름이 겹치는지 찾는 문장을 모른다
    store.graph.run = lambda *s: [[]] if "(x)" in s[0][0] else run(*s)
    monkeypatch.setattr(new_tool, "Graph", Mock)
    monkeypatch.setattr(new_tool, "ToolStore", lambda graph: store.store)
    monkeypatch.setattr(tool_form, "settle", lambda store, tool: [])
    return SimpleNamespace(arm=arm, store=store)


def test_새_공구를_재고_이름을_물은_뒤_응이라고_해야_저장한다(world, desk):
    before = desk.store.both()
    kind, said = world.say("새 공구 등록해 줘")
    assert kind == "완료" and "무슨 공구인지 모르겠어요" in said and not world.task.stuck      # 가짜 카메라에는 YOLO가 없다
    assert np.abs(desk.arm.q - sj.HOME).max() < 0.1 and not desk.arm.engaged
    moved = len(desk.arm.log)
    kind, said = world.say("빨간 몽키로 등록해 줘")
    assert kind == "완료" and said.startswith("빨간 몽키:") and said.endswith(new_tool.SURE) and desk.store.both() == before
    kind, said = world.say("등록해 줘")
    assert kind == "완료" and "빨간 몽키를 등록했어요." in said and len(desk.arm.log) == moved
    doc = next(d for d in desk.store.docs.values() if d["ko"] == "빨간 몽키")
    assert doc["kind"] == "monkey_wrench" and doc["store"] == "desk" and not doc["verified"] and doc["record"]
    assert world.task.draft is None


def test_잡은_채_멈추면_잠근다(world, desk):
    measure = desk.arm.measure
    desk.arm.measure = lambda text: (world.task.halt(), measure(text))[1]
    world.say("새 공구 등록해 줘")
    assert world.task.stuck and world.task.draft is None


def test_가까이_보러_가다_멈추면_되돌아오는_이동도_보내지_않는다(world, desk):
    sent, start = [], desk.arm.watch
    monkey = desk.arm.robot.start_joint

    def go(*a):
        sent.append(desk.arm.moving)
        if len(sent) == 2:
            world.task.cancel.set()
        return monkey(*a)
    desk.arm.robot.start_joint = go
    kind, _ = world.say("새 공구 등록해 줘")
    assert kind == "취소" and sent == [True, True] and not desk.arm.moving


def test_공구를_못_찾으면_묻지_않고_그만둔다(world, desk):
    desk.arm.aim = Mock(side_effect=sj.Stop("안 보임"))
    kind, said = world.say("새 공구 등록해 줘")
    assert kind == "중단" and "찾지 못했어요" in said and not world.task.stuck


def draft(**more):
    return new_tool.Draft("monkey_wrench", "빨간 몽키", "monkey_wrench_red", "red", {"hang.way": "hole", "hang.hole": 13.0, "hang.grip": 110.0, "hang.width": 17.0, **more})


def test_두께는_짐작하지_않고_묻고_들은_값을_되짚는다(world, desk):
    world.task.draft = draft()
    assert "두께는 제가 재지 못해요" in world.say("등록해 줘")[1]
    assert "두께 5mm" in world.say("두께 5밀리로 등록해 줘")[1] and "monkey_wrench_red" not in desk.store.docs
    assert "등록했어요" in world.say("등록해 줘")[1]
    hang = desk.store.docs["monkey_wrench_red"]["hang"]
    assert hang["thick"] == 5.0 and hang["hole"] == 13.0 and desk.store.docs["monkey_wrench_red"]["look"] == {"color": "red"}


@pytest.mark.parametrize("words", ["두께 90밀리로 등록해 줘", "검은 몽키로 등록해 줘"])
def test_맞지_않는_값은_저장하지_않고_잰_것은_둔다(world, desk, words):
    world.task.draft = draft()
    assert world.say(words)[0] == "거절" and world.task.draft and "monkey_wrench_red" not in desk.store.docs


def test_다른_일을_시키면_등록하려던_것을_잊는다(world, desk, ruler):
    for word in ("cancel", "stop", "release"):
        world.task.draft = draft(**{"hang.thick": 5.0})
        world.send(word)
        assert world.task.draft is None


def test_오래된_것과_새_공구라는_말은_다시_잰다(world, desk):
    did = []
    world.task.do_register = lambda words: did.append(words) or "잼"
    world.task.draft = draft(**{"hang.thick": 5.0})
    world.say("새 공구 등록해 줘")
    world.task.draft = draft(**{"hang.thick": 5.0})
    world.task.draft.at -= new_tool.FRESH + 1
    world.say("등록해 줘")
    assert did == ["", "|"] and "monkey_wrench_red" not in desk.store.docs


def test_응이라는_대답은_잊은_뒤에는_로봇을_움직이지_않는다(world, desk):
    log = len(desk.arm.log)
    for old in (None, draft(**{"hang.thick": 5.0})):
        world.task.draft = old
        if old:
            old.at -= new_tool.FRESH + 1
        world.send("register", "|응")
        world.task.job.result(10)
        assert world.states[-1][0] == "거절" and len(desk.arm.log) == log
    world.task.draft = draft(**{"hang.thick": 5.0})
    world.send("register", "|응")
    world.task.job.result(10)
    assert "monkey_wrench_red" in desk.store.docs


def test_자를_누르라는_말은_DB가_꺼져도_알아듣는다(monkeypatch):
    monkeypatch.setattr(gt, "ToolDB", Mock(side_effect=gt.ToolDBError("꺼짐")))
    assert gt.heard("자 잡아줘").action == "hold" and gt.heard("놔줘").action == "release"


def test_DB에_적지_않게_켰으면_저장하지_않는다(world, desk):
    world.task.record_db = False
    world.task.draft = draft(**{"hang.thick": 5.0})
    assert "등록하지 않았어요" in world.say("등록해 줘")[1] and "monkey_wrench_red" not in desk.store.docs


# 너트 ----------------------------------------------------------------------------
class NutArm(sj.VoiceNut):
    def __init__(self):
        self.pose, self.goal, self.gone = [400.0, 0, 300, 0, 180, 0], None, threading.Event()
        self.ros = SimpleNamespace(node=Mock())
        self.ros.node.get_node_names.return_value = []
        self.robot = Mock(posx=lambda: list(self.pose), push=lambda: np.zeros(3), busy=lambda: self.goal is not None, unheard=False)
        self.robot.start_line.side_effect = lambda goal, *a: (setattr(self, "goal", goal), self.gone.set())
        self.robot.halt.side_effect = self.robot.stop.side_effect = lambda: setattr(self, "goal", None)

    Stop = sj.Stop
    close = ready = lambda self: None


def test_너트로_가다가_멈추면_바로_정지한다(world, monkeypatch):
    arm = NutArm()
    monkeypatch.setattr(sj, "VoiceNut", lambda: arm)
    monkeypatch.setattr(sj, "cam_number", lambda: 0)
    monkeypatch.setattr(sj.nut_drive, "aim_at", lambda a, args: a.move([450.0, 0, 300, 0, 180, 0], "웹캠으로 찾은 자리 위로"))
    world.send("nut")
    assert arm.gone.wait(10)
    world.send("stop")
    world.task.job.result(10)
    assert world.states[-1][0] == "취소" and (arm.robot.stop.called or arm.robot.halt.called) and not arm.moving and not world.task.stuck


def test_웹캠을_못_열면_움직이지_않고_알린다(world, monkeypatch):
    arm = NutArm()
    monkeypatch.setattr(sj, "VoiceNut", lambda: arm)
    monkeypatch.setattr(sj, "cam_number", lambda: 0)
    monkeypatch.setattr(sj.nut_drive, "aim_at", Mock(side_effect=SystemExit("못 염")))
    kind, said = world.say("너트에 맞춰 줘")
    assert kind == "중단" and "웹캠" in said and not arm.robot.start_line.called


# 화면 ----------------------------------------------------------------------------
def test_화면은_등록할까요_다음의_응만_등록하라는_말로_듣는다():
    from gt_ui.server import Desk
    from gt_ui.voice import Voice
    desk = Desk.__new__(Desk)
    desk.say, desk.turn, desk.failed = Mock(), Mock(), None
    desk.voice = voice = Voice(desk)
    assert voice.side_job("응") is None
    desk.task_news("완료", "빨간 몽키: 구멍 13mm. 이 이름으로 등록할까요?", "이동 중", 3)
    assert desk.turn.call_args.args[2] == "ask"
    assert voice.side_job("응") == ("register", "|응") and voice.side_job("응") is None
    desk.task_news("완료", "빨간 몽키: 구멍 13mm. 이 이름으로 등록할까요?", "이동 중", 3)
    assert voice.side_job("아니") == ("cancel", "")
    desk.task_news("완료", "빨간 몽키: 구멍 13mm. 이 이름으로 등록할까요?", "이동 중", 3)
    assert voice.side_job("망치 줘") is None and voice.side_job("응") is None
    desk.task_news("완료", "이 이름으로 등록할까요?", "이동 중", 3)
    assert voice.side_job("가져다줘") is None
    desk.task_news("완료", "이 이름으로 등록할까요?", "이동 중", 3)
    voice.special("글", "멈춰")
    assert voice.side_job("응") is None


def test_화면_없이_듣는_노드도_응을_알아듣는다():
    from gt_voice.listen_node import ListenNode
    node = SimpleNamespace()
    ask = SimpleNamespace(data="[tool_task] 완료 · 빨간 몽키: 구멍 13mm. 이 이름으로 등록할까요?")
    ListenNode.watch(node, ask)
    assert ListenNode.decide(node, "응", None, 0)[0][:2] == ("register", "|응")
    ListenNode.watch(node, ask)                                  # 같은 상태가 1초마다 온다. 다시 묻는 것이 아니다
    assert not node._enroll
