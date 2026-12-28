"""실제 노드 없이 작업 상태와 늦은 음성 응답을 확인한다."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from openai import APIConnectionError

from gt_ui import links, server, voice
from gt_voice.agent import Agent, RETRY
from gt_voice.listen_node import ListenNode


@pytest.fixture
def desk(monkeypatch):
    clock = SimpleNamespace(monotonic=Mock(return_value=10), strftime=lambda _: "")
    for module in (links, server, voice):
        monkeypatch.setattr(module, "time", clock)
    link = links.RosLink(Mock())
    link.listeners = lambda: 1
    desk = server.Desk(None, link, "remote", None, None)
    desk.say = Mock()
    desk.at = clock.monotonic
    desk.receive = lambda text: link.state(SimpleNamespace(data=text))
    return desk


@pytest.mark.parametrize("action", ["deliver", "return"])
def test_접수_없음(desk, action):
    desk.receive("[tool_task] 완료 · 이전 작업")
    desk.say_command("글", "망치", action, "hammer")
    desk.at.return_value = 12
    desk.receive("[tool_task] 완료 · 이전 작업")
    desk.receive("[ruler_task] 확인 중 · 자")
    desk.receive("[tool_task] 대기 · 준비")
    desk.check_reply()
    assert len(desk.turns) == 1
    desk.at.return_value = 13
    desk.check_reply()
    desk.check_reply()
    assert len(desk.turns) == 2
    assert desk.turns[-1]["answer"] == "작업 노드가 받지 않았어요. 담당자를 불러 주세요."
    desk.link.pub.publish.assert_called_once()


@pytest.mark.parametrize("reply", ["확인 중 · 망치", "거절 · 없음", "잠김 · 확인", "이동 중 · 작업 중이라 새 요청을 받지 않았어요."])
def test_접수(desk, reply):
    desk.link.pub.publish.side_effect = lambda msg: desk.receive("[tool_task] " + reply)
    desk.send("deliver", "hammer")
    desk.at.return_value = 11
    desk.receive("[tool_task] 대기 · 준비")
    desk.at.return_value = 14
    desk.check_reply()
    assert not desk.turns


@pytest.mark.parametrize("text", ["멈춰", "취소"])
def test_접수_전_멈춤(desk, text):
    desk.send("return", "hammer")
    desk.at.return_value = 11
    desk.voice.write(text)
    desk.at.return_value = 14
    desk.check_reply()
    assert len(desk.turns) == 1 and desk.turns[0]["action"] in ("stop", "cancel")


def test_인식_중_글과_멈춤(desk):
    started, finish, sent = Event(), Event(), Event()

    def slow(**kwargs):
        started.set()
        assert finish.wait(3)
        return SimpleNamespace(text="렌치 줘")

    node = desk.voice.node = SimpleNamespace(
        _button=desk.voice.keys, _notify=desk.voice.event, _client=Mock(), _stt_model="test",
        _executor_voice=Mock(), _publisher=Mock(), get_logger=Mock(), _db=Mock(), _dialog=None, _work=None)
    node._client.audio.transcriptions.create.side_effect = slow
    node._db.tool_aliases.return_value = {"망치": {"hammer"}}
    node._publisher.publish.side_effect = lambda msg: sent.set()
    node.forget = lambda: ListenNode.forget(node)
    node.poll = lambda: ListenNode.poll(node)
    node.take_typed = lambda text: ListenNode.take_typed(node, text)
    node.interpret = lambda text: ListenNode.interpret(node, text)
    node.decide = lambda *args: ListenNode.decide(node, *args)
    with ThreadPoolExecutor(1) as pool:
        result = pool.submit(ListenNode.transcribe, node, np.zeros(320, np.int16))
        try:
            assert started.wait(1)
            desk.voice.write("망치 줘")
            assert sent.wait(1)
            desk.voice.write("멈춰")
            assert desk.link.pub.publish.call_args.args[0].action == "stop"
            assert not result.done()
        finally:
            finish.set()
        assert result.result(2) is None
    node._publisher.publish.assert_called_once()
    assert node._publisher.publish.call_args.args[0].tool == "hammer"
    assert len(desk.link.pending) == 1


def test_통신_실패():
    client = Mock()
    client.chat.completions.create.side_effect = [APIConnectionError(request=Mock()), TimeoutError(), ValueError()]
    agent = Agent(Mock(), client)
    for _ in range(2):
        result = agent.hear("도와줘")
        assert not result.action and "인터넷 연결이 불안정해" in result.ask
    assert agent.hear("도와줘").ask == RETRY
