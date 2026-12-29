"""노드와 서버를 켜지 않고 늦은 명령과 멈춤을 확인한다."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gt_ui import server
from gt_voice.listen_node import ListenNode


@pytest.fixture
def desk(monkeypatch):
    monkeypatch.setattr("gt_ui.voice.ToolDB", Mock())
    link = server.RosLink(Mock())
    link.listeners = lambda: 1
    desk = server.Desk(None, link, "remote", None, None)
    desk.say = Mock()
    desk.voice.names = Mock(return_value={"망치": {"hammer"}})
    return desk


@pytest.mark.parametrize("text, action", [("멈춰", "stop"), ("취소", "cancel")])
def test_단독_듣기(text, action):
    node = SimpleNamespace(_dialog=True, _work=True, _publisher=Mock(), get_logger=Mock(),
                           _notify=Mock(return_value=False), _db=Mock(), _client=Mock())
    node.interpret = lambda words: ListenNode.interpret(node, words)
    ListenNode.take_typed(node, text)
    node._notify.return_value = True
    ListenNode.take_typed(node, text)
    node._publisher.publish.assert_called_once()
    assert node._publisher.publish.call_args.args[0].action == action


@pytest.mark.parametrize("action", ["stop", "cancel"])
def test_다른_화면에서_조회_중_중지(desk, action):
    voice = desk.voice
    node = voice.node = SimpleNamespace(_button=voice.keys, _work=True, _dialog=True)
    node.forget = lambda: ListenNode.forget(node)
    message = SimpleNamespace(action=action, tool="")
    voice.names.side_effect = lambda: desk.link.hear(message) or {"망치": {"hammer"}}
    voice.write("망치 줘")
    desk.link.pub.publish.assert_not_called()
    assert node._work is node._dialog is None
    desk.link.send(action, "")
    request = voice.keys.generation
    desk.link.hear(message)
    assert request is voice.keys.generation


@pytest.mark.parametrize("text, action", [("하이 가제툴, 멈춰!", "stop"), ("하이 가제툴 취소", "cancel")])
def test_시동어(desk, text, action):
    desk.voice.write(text)
    desk.link.pub.publish.assert_called_once()
    assert desk.link.pub.publish.call_args.args[0].action == action
    desk.voice.names.assert_not_called()


def test_글을_받고_처리하기_전_멈춤(desk, monkeypatch):
    socket = AsyncMock(headers={}, client=None)
    socket.receive_text.side_effect = ['{"type":"write","text":"망치 줘"}', server.WebSocketDisconnect()]
    desk.user = Mock(return_value={"turns": []})

    async def late(handle, message):
        desk.stop("관리자")
        handle(message)

    monkeypatch.setattr(asyncio, "to_thread", late)
    user = next(route.endpoint for route in server.make_app(desk).routes if route.path == "/ws/user")
    asyncio.run(user(socket))
    assert [call.args[0].action for call in desk.link.pub.publish.call_args_list] == ["stop"]


def test_작업_멈춤_시간_초과(desk, monkeypatch):
    worker = Mock()
    worker.is_alive.return_value = True
    monkeypatch.setattr(server.threading, "Thread", Mock(return_value=worker))
    with pytest.raises(server.Refused, match="확인"):
        desk.stop("사용자")
    worker.join.assert_called_once_with(timeout=2.0)


def test_스레드_실패해도_먼저_발행(desk, monkeypatch):
    monkeypatch.setattr(server.threading, "Thread", Mock(side_effect=RuntimeError))
    desk.robot = object()
    desk.pendant.halt = lambda: desk.link.pub.publish.called
    desk.stop("사용자")


def test_발행_실패_뒤_다른_화면의_멈춤(desk):
    desk.link.pub.publish.side_effect = RuntimeError
    with pytest.raises(RuntimeError):
        desk.link.send("stop", "")
    request = desk.voice.keys.generation
    desk.link.hear(SimpleNamespace(action="stop", tool=""))
    assert request is not desk.voice.keys.generation


@pytest.mark.parametrize("message", [
    '{"type":"command","action":"deliver","tool":"hammer"}',
    '{"type":"grip","width":30,"force":10}',
    '{"type":"move"}',
    '{"type":"recover"}',
])
def test_관리자_명령을_받고_실행하기_전_멈춤(desk, monkeypatch, message):
    socket = AsyncMock(headers={"host": "localhost"}, client=SimpleNamespace(host="127.0.0.1"))
    socket.receive_text.side_effect = [message, server.WebSocketDisconnect()]
    desk.robot, desk.pendant = Mock(), Mock()
    desk.robot.other_program.return_value = None
    desk.full = Mock(return_value={"events": []})
    handled = []

    async def late(handle, data):
        if isinstance(data, dict):
            desk.stop("사용자")
            handle(data)
            handled.append(data["type"])

    monkeypatch.setattr(asyncio, "to_thread", late)
    admin = next(r.endpoint for r in server.make_app(desk).routes if r.path == "/ws/admin")
    asyncio.run(admin(socket))
    assert handled
    assert [c.args[0].action for c in desk.link.pub.publish.call_args_list] == ["stop"]
    desk.robot.gripper.move.assert_not_called()
    desk.robot.recover.assert_not_called()
    desk.pendant.start.assert_not_called()
