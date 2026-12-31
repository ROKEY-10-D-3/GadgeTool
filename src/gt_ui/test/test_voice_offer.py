"""노드와 서버를 켜지 않고 화면 글 입력부터 가림 확인까지 본다."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gt_ui.server import Desk, ShelfDesk
from gt_ui.shelf import Shelf
from gt_task.places import understand
from gt_ui.voice import TOOLS, Voice
from gt_voice.command import parse
from gt_voice.listen_node import ListenNode
from gt_voice.tool_db import ToolDB, ToolDBError

BOLT = "볼트 조이려면 뭐 써?"


def test_DB_없이_몽키_구별(monkeypatch):
    monkeypatch.setattr(ToolDB, "tool_aliases", Mock(side_effect=ToolDBError))
    aliases = Voice(Mock()).names()
    result = parse("몽키 줘", aliases)
    assert not result.action and "검은 몽키" in result.ask and "파란 몽키" in result.ask
    assert parse("파란 몽키 줘", aliases).tool == "monkey_wrench_blue"


def test_몽키_버튼_전달과_걸기(monkeypatch):
    black, blue = "monkey_wrench", "monkey_wrench_blue"
    old = {"몽키": {black}}
    new = {"몽키": {black, blue}, "검은몽키": {black}, "파란몽키": {blue}}
    for db in (old, new):
        monkeypatch.setattr(ToolDB, "tool_aliases", Mock(return_value=db))
        aliases = Voice(Mock()).names()
        for tool in db["몽키"]:
            label = TOOLS[tool]
            assert parse(f"{label} 가져다줘", aliases)[:2] == ("deliver", tool)
            assert understand(f"{label} 걸어 놔", aliases, set()) == ("return", tool, [])


@pytest.fixture(params=[False, True], ids=["글", "음성노드"])
def screen(request, monkeypatch):
    desk = Desk.__new__(Desk)
    desk.robot, desk.say, desk.turn = None, Mock(), Mock()
    desk.sent = []
    desk.link = SimpleNamespace(send=lambda *args: desk.sent.append(args) or 1, ready=lambda action: True)
    desk.voice = voice = Voice(desk)
    desk.shelf = shelf = Shelf(ShelfDesk(desk), Mock())
    desk.hook = dict(no=4, state="있음")
    desk.other, desk.front = [], []
    rows = [["wrench", None, None, [desk.hook], None, desk.front, 12, None],
            ["monkey_wrench", None, None, desk.other, None, [], None, None]]
    monkeypatch.setattr(ToolDB, "_query", Mock(return_value=rows))
    monkeypatch.setattr(ToolDB, "tool_aliases", lambda self: {"렌치": {"wrench"}, "몽키": {"monkey_wrench"}})
    shelf.now = dict(ok=True, hooks=[dict(id="a", no=4, tools=[dict(tool="wrench")])])
    shelf.places.state.return_value = shelf.now
    shelf.places.take_plan.return_value = [{"tool": "wrench", "from": ["a"]}]
    if request.param:
        voice.state = "waiting"
        node = voice.node = SimpleNamespace(_button=voice.keys, _dialog=None, _work=None, _db=ToolDB(), _judge_model="", _client=Mock(),
                                            _executor_voice=Mock(), _publisher=Mock(), _notify=voice.event,
                                            get_logger=Mock(), check_front=True)
        node.forget = lambda: ListenNode.forget(node)
        node.interpret = lambda text: ListenNode.interpret(node, text)
        node.decide = lambda *args: ListenNode.decide(node, *args)
        node._publisher.publish.side_effect = lambda msg: desk.sent.append((msg.action, msg.tool))
        desk.accepted = Mock()

    def write(text):
        voice.write(text)
        if voice.node and (typed := voice.keys.read()):
            ListenNode.take_typed(node, typed)
            if node._work:
                node._work[0].result(timeout=2)
            ListenNode.poll(node)
        return desk.turn.call_args.args[3] if desk.turn.called else ""

    desk.write = write
    return desk


@pytest.mark.parametrize("how", ["글", "말", "단추", "멈춰"])
def test_취소한_권유(screen, how):
    assert "4번 렌치예요. 드릴까요?" in screen.write(BOLT)
    if how == "단추":
        screen.stop("사용자")
    elif how == "말":
        assert screen.voice.event("text", "취소")
    else:
        screen.write("멈춰" if how == "멈춰" else "취소")
    screen.write("네")
    assert screen.sent == [("stop" if how in ("단추", "멈춰") else "cancel", "")]


@pytest.mark.parametrize("reply", ["네", "4번", "4번 거", "렌치"])
def test_앞_공구를_옮겨도_되는지_다시_묻는다(screen, reply):
    shelf = screen.shelf
    screen.front.append("hammer")
    shelf.now["hooks"].append(dict(id="b", no=2, tools=[dict(tool="hammer")]))
    shelf.hanging = {"wrench": ["a"], "hammer": ["b"]}
    shelf.paths = {"wrench": []}
    shelf.places.take_plan.return_value.insert(0, {"tool": "hammer", "from": ["b"]})
    if reply != "네":
        screen.other.append(dict(no=7, state="있음"))
    question = screen.write(BOLT)
    assert "4번 렌치" in question and ("드릴까요" if reply == "네" else "7번 몽키") in question
    assert "망치를 책상 오른쪽에 먼저 놓고" in screen.write(reply)
    assert not screen.sent
    screen.write("네")
    assert screen.sent == [("deliver", "wrench")]


@pytest.mark.parametrize("later", [False, True])
def test_확인하지_못한_후크(screen, later):
    if later:
        assert "드릴까요" in screen.write(BOLT)
    screen.hook["state"] = "확인 못 함"
    assert "기록에는 4번인데 확인하지 못했어요" in screen.write("네" if later else BOLT)
    screen.write("네")
    assert not screen.sent


def test_고른_공구가_옮겨짐(screen):
    screen.other.append(dict(no=7, state="있음"))
    assert "어느 것" in screen.write(BOLT)
    screen.hook["no"] = 5
    assert "바뀌" in screen.write("4번")
    assert not screen.sent


def test_가림_조회_도중_멈춤(screen):
    screen.write(BOLT)
    places = screen.shelf.places
    places.take_plan.side_effect = lambda tool: screen.stop("사용자") or places.take_plan.return_value
    screen.write("네")
    screen.write("네")
    assert screen.sent == [("stop", "")]


def test_앞이_비면_한번만_보낸다(screen):
    assert "드릴까요" in screen.write(BOLT)
    screen.write("네")
    screen.shelf.places.take_plan.assert_called_once_with("wrench")
    assert screen.sent == [("deliver", "wrench")]


def test_권유_조회_중_취소(screen, monkeypatch):
    from threading import Event, Thread

    started, finish = Event(), Event()
    query = ToolDB._query

    def slow(*args, **kwargs):
        started.set()
        assert finish.wait(2)
        return query(*args, **kwargs)

    monkeypatch.setattr(ToolDB, "_query", slow)
    thread = Thread(target=screen.write, args=(BOLT,))
    thread.start()
    try:
        assert started.wait(1)
        screen.write("취소")
    finally:
        finish.set()
        thread.join(3)
    assert not thread.is_alive()
    assert screen.turn.call_count == 1
    screen.write("네")
    assert screen.sent == [("cancel", "")]


def test_대화를_못_지워도_먼저_멈춘다(screen, monkeypatch):
    monkeypatch.setattr("gt_ui.server.log", Mock())
    screen.voice.forget = Mock(side_effect=RuntimeError)
    screen.stop("사용자")
    assert screen.sent == [("stop", "")]


@pytest.mark.parametrize("how", ["단추", "취소"])
def test_걸기_조회_도중_멈추면_뒤늦게_걸지_않는다(screen, how):
    """멈춤이나 취소를 보내는 바로 그때 DB 답이 와도 걸기 명령은 나가지 않는다."""
    shelf, old = screen.shelf, screen.shelf.stops
    shelf.places.ready.return_value = [4]

    def send(*args):
        screen.sent.append(args)
        if args[0] in ("stop", "cancel"):
            shelf.hang("글", "렌치 걸어 줘", "wrench", old)
        return 1

    screen.link.send = send
    screen.stop("사용자") if how == "단추" else screen.write("취소")
    assert [a[0] for a in screen.sent] == ["stop" if how == "단추" else "cancel"]


@pytest.mark.parametrize("screen", [True], indirect=True, ids=["음성노드"])
@pytest.mark.parametrize("action", ["stop", "cancel"])
def test_인식_중_멈추면_다음_말만_보낸다(screen, action, monkeypatch):
    import sys
    import numpy as np

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAIError=ConnectionError))
    node = screen.voice.node
    node._stt_model = "test"

    def hear(text, interrupt=False):
        def recognize(**kwargs):
            if interrupt:
                screen.stop("사용자") if action == "stop" else screen.voice.write("취소")
            return SimpleNamespace(text=text)

        node._client.audio.transcriptions.create.side_effect = recognize
        result = ListenNode.transcribe(node, np.zeros(320, np.int16))
        if result and not node._taken:
            node.interpret(result)
            if node._work:
                node._work[0].result(2)
                ListenNode.poll(node)

    hear("렌치 줘", True)
    assert screen.sent == [(action, "")]
    hear("멈춰", True)
    hear("렌치 줘")
    assert screen.sent == [(action, ""), (action, ""), ("stop", ""), ("deliver", "wrench")]


def test_직접_정지_응답_전에_작업도_멈춘다(screen):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    waiting, halted, sent, finish = Event(), Event(), Event(), Event()
    screen.robot, screen.pendant = object(), Mock()

    def plan(tool):
        waiting.set()
        assert halted.wait(2)
        return [{"tool": tool, "from": ["a"]}]

    def halt():
        halted.set()
        return finish.wait(3)

    def send(action, tool):
        screen.sent.append((action, tool))
        if action == "stop":
            sent.set()
        return 1

    screen.shelf.places.take_plan.side_effect = plan
    screen.pendant.halt.side_effect = halt
    screen.link.send = send
    with ThreadPoolExecutor(2) as pool:
        command = pool.submit(screen.write, "렌치 줘")
        assert waiting.wait(1)
        stop = pool.submit(screen.stop, "관리자")
        try:
            command.result(2)
            assert sent.wait(1) and screen.sent == [("stop", "")]
        finally:
            finish.set()
        stop.result(2)


def test_직접_정지_예외에도_작업_멈춤(screen):
    from gt_ui.moves import Refused

    screen.robot, screen.pendant = object(), Mock()
    screen.pendant.halt.side_effect = RuntimeError("서비스 오류")
    with pytest.raises(Refused, match="비상정지"):
        screen.stop("사용자")
    assert screen.sent == [("stop", "")]


@pytest.mark.parametrize("screen", [False], indirect=True, ids=["글"])
def test_발행_직전에_관리자가_멈추면_보내지_않는다(screen):
    send = screen.say_command

    def pause(*args):
        screen.command("stop", "", "관리자")
        send(*args)

    screen.say_command = pause
    screen.write("렌치 줘")
    assert screen.sent == [("stop", "")]


@pytest.mark.parametrize("screen", [False], indirect=True, ids=["글"])
def test_걸기_발행_직전_멈춤(screen):
    shelf = screen.shelf
    screen.mode = "real"
    shelf.places.ready.return_value = [4]
    shelf.places.board.sizes = {"wrench": {"way": "hole"}}
    shelf.places.state.return_value = {"hooks": [], "homes": {"wrench": ["r2c10-11"]}}
    stopped = shelf.stopped

    def pause(*args):
        result = stopped(*args)
        screen.stop("사용자")
        return result

    shelf.stopped = pause
    screen.write("렌치 걸어 줘")
    assert screen.sent == [("stop", "")]


@pytest.mark.parametrize("screen", [True], indirect=True, ids=["음성노드"])
def test_대기열에서_꺼낸_글도_멈추면_버린다(screen):
    screen.shelf.places = None
    screen.voice.write("렌치 줘")
    text = screen.voice.keys.read()
    screen.stop("사용자")
    node = screen.voice.node
    ListenNode.take_typed(node, text)
    assert node._work is None
    assert screen.sent == [("stop", "")]


@pytest.mark.parametrize("screen", [False], indirect=True, ids=["글"])
def test_질문_잠금과_작업_정지_예외에도_직접_정지(screen):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from gt_ui.moves import Refused

    halted, sent = Event(), Event()
    screen.robot, screen.pendant = object(), Mock()
    screen.pendant.halt.side_effect = lambda: halted.set() or True

    def fail(action, tool):
        sent.set()
        raise RuntimeError("전송 오류")

    screen.link.send = fail
    with ThreadPoolExecutor(1) as pool:
        with screen.shelf.questions:
            stop = pool.submit(screen.stop, "사용자")
            assert halted.wait(1) and sent.wait(1)
        with pytest.raises(Refused, match="작업 노드"):
            stop.result(2)


def test_대답을_소리로도_말함():
    from collections import deque
    from types import SimpleNamespace
    from unittest.mock import Mock
    from gt_ui.server import Desk
    desk = SimpleNamespace(number=0, turns=deque(), voice=SimpleNamespace(speaker=Mock()))
    say = desk.voice.speaker.say
    Desk.turn(desk, "말", "망치 줘", "command", "망치 가져다 달라는 말로 이해했어요.", "deliver", "hammer")
    assert say.call_args.args == ("네, 망치를 가져올게요.",)
    Desk.turn(desk, "말", "몽키 줘", "ask", "검은 몽키, 파란 몽키 중 어느 것을 드릴까요?")
    assert say.call_args.args == ("검은 몽키, 파란 몽키 중 어느 것을 드릴까요?",) and say.call_count == 2
    Desk.turn(desk, "다른 화면", "", "command", "망치 가져다 달라는 말로 이해했어요.", "deliver", "hammer")
    Desk.turn(desk, "말", "", "miss", "말소리를 듣지 못했어요.")
    assert say.call_count == 2


# 마이크 없이 친 글을 GPT-4o로 푼다 ---------------------------------------------------
class Now:
    """따로 도는 풀이를 그 자리에서 끝낸다."""
    def __init__(self, target, args=(), **_):
        self.start = lambda: target(*args)


def reads(monkeypatch, screen, *answers):
    """GPT-4o의 답을 정해 둔다. (도구, 인자)"""
    import json
    from gt_ui import voice
    from gt_voice.agent import Agent
    client = Mock()
    client.chat.completions.create.side_effect = [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[
        SimpleNamespace(id="1", function=SimpleNamespace(name=name, arguments=json.dumps(args)))]))]) for name, args in answers]
    db = Mock()
    db.list_known.return_value = dict(tools=["wrench", "hammer"], materials=[], actions=[])
    db.tool_aliases.return_value = {"렌치": {"wrench"}, "망치": {"hammer"}}
    screen.voice.agent = Agent(db, client)
    monkeypatch.setattr(voice, "threading", SimpleNamespace(Thread=Now))
    return client


@pytest.fixture
def typed(screen):
    if screen.voice.node:
        pytest.skip("음성 노드는 자기 Agent를 쓴다")
    screen.mode = "remote"
    screen.shelf.now["blocks"] = []
    return screen


@pytest.mark.parametrize("answer, text, sent", [
    (("tidy_desk", {}), "여기 너무 지저분하다", ("return", "")),
    (("check_rack", {}), "벽 쪽은 요즘 어떤 모양이려나", ("check", "")),
    (("propose", dict(action="deliver", tool="wrench", reason="볼트")), "저 은색 길쭉한 거 필요한데", ("deliver", "wrench"))])
def test_모르는_글은_풀어서_묻고_응이면_보낸다(typed, monkeypatch, answer, text, sent):
    reads(monkeypatch, typed, answer)
    assert "까요?" in typed.write(text) and not typed.sent
    said = typed.write("응")
    if sent == ("return", ""):                               # 두 번 묻지 않는다
        assert "정리할게요" in said
    assert typed.sent == [sent]
    typed.write("응")
    assert typed.sent == [sent]


@pytest.mark.parametrize("between", ["아니", "취소", "멈춰", "렌치 어디 있어?"])
def test_다른_말이_끼면_풀이를_잊는다(typed, monkeypatch, between):
    reads(monkeypatch, typed, ("check_rack", {}))
    typed.write("벽 쪽은 요즘 어떤 모양이려나")
    typed.write(between)
    typed.sent.clear()
    typed.write("응")
    assert not typed.sent


@pytest.mark.parametrize("between", ["멈춰", "취소", "렌치 어디 있어?"])
def test_늦게_온_풀이는_버린다(typed, monkeypatch, between):
    from gt_ui import voice
    client = reads(monkeypatch, typed, ("check_rack", {}))
    late = []
    monkeypatch.setattr(voice, "threading", SimpleNamespace(
        Thread=lambda target, args, **_: SimpleNamespace(start=lambda: late.append((target, args)))))
    typed.write("벽 쪽은 요즘 어떤 모양이려나")
    typed.write(between)                                     # 풀이를 기다리는 동안에도 받는다
    typed.sent.clear()
    said = typed.turn.call_count
    late[0][0](*late[0][1])
    assert client.chat.completions.create.called and typed.turn.call_count == said
    typed.write("응")
    assert not typed.sent


def test_키가_없으면_다시_말해_달라고_한다(typed, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert "다시 말해" in typed.write("벽 쪽은 요즘 어떤 모양이려나") and not typed.sent


def test_음성_노드도_바꾼_문장을_화면에_넘긴다(screen):
    import time
    from concurrent.futures import Future
    from gt_voice.command import Result
    if not screen.voice.node:
        pytest.skip("음성 노드만 본다")
    node, done = screen.voice.node, Future()
    done.set_result((Result(again="걸이대 확인해 줘"), None))
    screen.mode = "remote"
    node._work, node._work_request = (done, time.monotonic() + 9), screen.voice.keys.generation
    ListenNode.poll(node)
    assert screen.sent == [("check", "")]
    ListenNode.poll(node)
    assert len(screen.sent) == 1


@pytest.mark.parametrize("text, part", [("새 공구 어떻게 등록해", "저장해요"), ("자 고정하는 법 알려줘", "눌러서 고정"), ("명령어 알려줘", "책상 정리해 줘"), ("공구 어떻게 받아", "당기세요")])
def test_쓰는_법을_물으면_보내지_않고_알려_준다(screen, text, part):
    assert part in screen.write(text) and not screen.sent
