"""노드와 서버를 켜지 않고 화면 글 입력부터 가림 확인까지 본다."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gt_ui.server import Desk
from gt_ui.shelf import Shelf
from gt_ui.voice import Voice
from gt_voice.listen_node import ListenNode
from gt_voice.tool_db import ToolDB

BOLT = "볼트 조이려면 뭐 써?"


@pytest.fixture(params=[False, True], ids=["글", "음성노드"])
def screen(request, monkeypatch):
    desk = Desk.__new__(Desk)
    desk.robot, desk.say, desk.turn = None, Mock(), Mock()
    desk.sent = []
    desk.link = SimpleNamespace(send=lambda *args: desk.sent.append(args) or 1)
    desk.voice = voice = Voice(desk)
    desk.shelf = shelf = Shelf(desk, Mock())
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
        node = voice.node = SimpleNamespace(_dialog=None, _work=None, _db=ToolDB(), _judge_model="", _client=Mock(),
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
