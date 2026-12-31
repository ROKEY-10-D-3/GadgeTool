import io
from types import SimpleNamespace

import numpy as np
import pytest

from gt_voice.listen_node import Button, ListenNode
from gt_voice.utterance import FRAME

LOUD = np.full(FRAME, 3000, dtype=np.int16)


class Keys:
    """프레임마다 하나씩 나오는 키보드 입력"""

    def __init__(self, *inputs, muted=False):
        self._inputs, self.muted = list(inputs), muted

    def read(self):
        return self._inputs.pop(0) if self._inputs else None


def listen(keys, wake=None, monkeypatch=None):
    monkeypatch.setattr('gt_voice.listen_node.rclpy.ok', lambda: True)
    node = SimpleNamespace(
        _button=keys, _wake=wake, _notify=lambda *a: None,
        get_logger=lambda: SimpleNamespace(info=lambda text: None))
    return ListenNode.listen_once(node, lambda: LOUD)


def test_대기_중에_친_글(monkeypatch):
    assert listen(Keys(None, '망치 줘'), monkeypatch=monkeypatch) == '망치 줘'


def test_녹음_중에_친_글이_먼저다(monkeypatch):
    assert listen(Keys('', None, None, '놔줘'), monkeypatch=monkeypatch) == '놔줘'


def test_마이크를_끄면_시동어와_버튼을_무시(monkeypatch):
    def fail(*_):
        raise AssertionError('마이크를 껐는데 들었음')
    wake = SimpleNamespace(phrase='', score=None, reset=lambda: None, feed=fail)
    keys = Keys(None, '', None, '자 잡아줘', muted=True)
    assert listen(keys, wake, monkeypatch) == '자 잡아줘'


def test_화면이_처리한_말은_다시_해석하지_않는다():
    for taken in (True, False, None):
        seen = []
        node = SimpleNamespace(_notify=lambda *a: taken, interpret=seen.append, get_logger=lambda: SimpleNamespace(info=lambda text: None))
        ListenNode.take_typed(node, '멈춰')
        assert seen == ([] if taken else ['멈춰'])


class Mic:
    __enter__ = __exit__ = stop = start = lambda *_: None


def test_화면이_처리한_음성은_다시_해석하지_않는다(monkeypatch):
    reply = SimpleNamespace(text='멈춰')
    client = SimpleNamespace(audio=SimpleNamespace(transcriptions=SimpleNamespace(create=lambda **_: reply)))
    for taken in (True, None):
        turns, seen = [LOUD], []
        monkeypatch.setattr('gt_voice.listen_node.rclpy.ok', lambda: bool(turns))
        node = SimpleNamespace(
            _client=client, _stt_model='', open_mic=Mic, interpret=seen.append,
            _notify=lambda kind, value=None: taken if kind == 'text' else None,
            get_logger=lambda: SimpleNamespace(info=lambda text: None))
        node.listen_once = lambda read, called: LOUD
        node.transcribe = lambda audio: (ListenNode.transcribe(node, audio), turns.pop())[0]
        ListenNode.run(node)
        assert seen == ([] if taken else ['멈춰'])


def test_poll이_답을_꺼내는_동안_취소():
    import time
    from threading import Event, Thread
    from unittest.mock import Mock

    from gt_voice.command import Result

    started, resume = Event(), Event()

    def answer():
        started.set()
        assert resume.wait(2)
        return Result(ask='4번 렌치예요. 드릴까요?'), (('job', {}), 20, None)

    future = Mock(result=answer, exception=lambda: None)
    node = SimpleNamespace(_work=(future, time.monotonic() + 10), _dialog=None, _executor_voice=Mock(),
                           _notify=Mock(), get_logger=Mock())
    thread = Thread(target=ListenNode.poll, args=(node,))
    thread.start()
    try:
        assert started.wait(1)
        ListenNode.forget(node)
    finally:
        resume.set()
        thread.join(3)
    assert not thread.is_alive() and node._work is node._dialog is None
    node._notify.assert_not_called()


def test_녹음부터_해석까지_취소(monkeypatch):
    import sys
    from unittest.mock import Mock

    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAIError=ConnectionError))
    monkeypatch.setattr('gt_voice.listen_node.rclpy.ok', lambda: True)
    node = SimpleNamespace(_button=Keys(''), _wake=None, _client=Mock(), _stt_model='',
                           get_logger=Mock(), _notify=Mock(return_value=False), decide=Mock())
    node._client.audio.transcriptions.create.return_value.text = '망치 줘'
    frames = iter([np.zeros_like(LOUD)] + [LOUD] * 10 + [np.zeros_like(LOUD)] * 60)

    def notify(kind, value=None):
        if kind == 'listening':
            ListenNode.forget(node)
        return False

    node._notify.side_effect = notify
    audio = ListenNode.listen_once(node, lambda: next(frames))
    assert audio is not None
    assert ListenNode.transcribe(node, audio) is None
    text = ListenNode.transcribe(node, audio)
    assert text == '망치 줘'
    ListenNode.forget(node)
    ListenNode.interpret(node, text)
    assert node._work is None


def test_단독_조회_중_다른_화면의_멈춤(monkeypatch):
    import sys
    import time
    from unittest.mock import Mock

    from gt_voice import listen_node as listen
    from gt_voice.command import Result

    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAI=Mock()))
    monkeypatch.setattr(listen, 'ToolDB', Mock())
    monkeypatch.setattr(listen, 'SingleThreadedExecutor', Mock())
    monkeypatch.setattr(listen.Node, '__init__', lambda *_: None)
    for name in ('declare_parameter', 'make_wake', 'create_publisher', 'create_subscription', 'get_logger'):
        monkeypatch.setattr(ListenNode, name, Mock())
    node = ListenNode()
    subscriptions = [c.args[2] for c in node.create_subscription.call_args_list if c.args[1] == 'voice_command']
    assert len(subscriptions) == 1
    hear, = subscriptions
    stamp = []
    node._publisher.publish.side_effect = lambda msg: stamp.append(time.time_ns())
    node.decide = Mock(return_value=(Result(action='deliver', tool='hammer'), None))
    for text in ('정지', '취소'):
        node.take_typed(text)
        msg = node._publisher.publish.call_args.args[0]
        node.take_typed('망치 줘')
        work = node._work
        hear(msg, {'source_timestamp': stamp[-1]})
        assert node._work is work
        hear(msg, {'source_timestamp': time.time_ns()})
        work[0].result(1)
        node.poll()
        assert node._work is node._dialog is None
        node._publisher.publish.assert_called_once()
        node._publisher.publish.reset_mock()
    node.create_subscription.reset_mock()
    ListenNode(button=Keys(), on_event=Mock())
    assert all(c.args[1] != 'voice_command' for c in node.create_subscription.call_args_list)


def test_단독_인식_중_글을_쳐도_정지와_취소(monkeypatch):
    import sys
    from threading import Event
    from unittest.mock import Mock

    monkeypatch.setitem(sys.modules, 'openai', SimpleNamespace(OpenAIError=ConnectionError))
    for text in ('정지', '취소'):
        typed = Event()
        node = SimpleNamespace(_button=Keys('망치 줘'), _client=Mock(), _stt_model='', get_logger=Mock(),
                               _notify=Mock(return_value=False), poll=Mock(), take_typed=lambda _: typed.set())

        def recognize(**kwargs):
            assert typed.wait(1)
            return SimpleNamespace(text=text)

        node._client.audio.transcriptions.create.side_effect = recognize
        assert ListenNode.transcribe(node, LOUD) == text


@pytest.mark.parametrize('line, expected', [
    ('파란 몽키 줘\n', '파란 몽키 줘'),
    ('\n', ''),
    ('망치\udcea파란몽키가져와\n', None),        # 지운 말이 섞여 있을 수 있다
    ('\udcec멈춰\n', '멈춰'),                     # 멈추라는 말은 깨져도 받는다
])
def test_한글을_지우다_깨진_글에_죽지_않는다(monkeypatch, line, expected):
    """12-30 17:47: 깨진 글자를 로그에 쓰다 듣기가 꺼졌다."""
    monkeypatch.setattr('sys.stdin', io.StringIO(line))
    monkeypatch.setattr('gt_voice.listen_node.select.select', lambda *a: ([1], [], []))
    assert Button().read() == expected
