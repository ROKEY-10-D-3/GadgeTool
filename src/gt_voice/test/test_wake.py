import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from gt_voice.command import WAKE
from gt_voice.utterance import FRAME, FRAME_SEC
from gt_voice.wake import BothWake, Heard, SpeechWake

QUIET = np.full(FRAME, 10, dtype=np.int16)
LOUD = np.full(FRAME, 3000, dtype=np.int16)


def say(wake, seconds=1.0):
    """말하고 조용해질 때까지 넣고, 처음 나온 결과를 돌려준다."""
    for frame in [QUIET] * 5 + [LOUD] * round(seconds / FRAME_SEC) + [QUIET] * 10:
        heard = wake.feed(frame, 200)
        if heard:
            return heard
    for _ in range(20):                                     # 글로 바꾸는 것은 따로 돈다
        time.sleep(0.005)
        if heard := wake.feed(QUIET, 200):
            return heard
    return None


@pytest.mark.parametrize('text, called, more', [
    ('하이 가제툴', True, False),
    ('하이, 가재툴!', True, False),
    ('하이 가제툴 자 좀 잡아줘', True, True),
    ('가제툴', True, False),
    ('가제툴, 망치 좀 줘', True, True),
    ('가제 툴 망치 좀 줘', True, True),
    ('우리 가제툴 발표 준비하자', False, False),
    ('우리 아이 가제툴 좋아해', False, False),
    ('가제툴, 응', True, True),
    ('가지 마 그거 좀 줘', False, False),
    ('망치 줘', False, False),
])
def test_시동어(text, called, more):
    heard = say(SpeechWake(lambda audio: text))
    assert bool(heard) is called
    if called:
        assert (heard.audio is not None) is more


def test_짧은_소리는_받아쓰지_않음():
    heard = []
    say(SpeechWake(lambda audio: heard.append(audio) or ''), seconds=0.2)
    assert not heard


def test_부른_뒤_바로_이어_말하면_그_말까지_넘김():
    wake = SpeechWake(lambda audio: '가제툴')
    for frame in [QUIET] * 5 + [LOUD] * 8 + [QUIET] * 8 + [LOUD] * 3:
        assert wake.feed(frame, 200) is None or pytest.fail('이어 하던 말을 잘랐다')
    time.sleep(0.05)
    heard = say(wake)
    assert heard.name == '가제툴' and len(heard.audio) > 12 * FRAME


def test_다시_듣기_시작하면_앞의_말은_버림():
    wake = SpeechWake(lambda audio: time.sleep(0.05) or '가제툴 망치 줘')
    for frame in [LOUD] * 8 + [QUIET] * 9:
        wake.feed(frame, 200)
    wake.reset()
    time.sleep(0.1)
    assert wake.feed(QUIET, 200) is None


def test_부른_뒤_이어_한_말이_먼저_끝나_있어도_넘김():
    gate = threading.Event()
    wake = SpeechWake(lambda audio: gate.wait(2) and '가제툴')
    for frame in ([LOUD] * 8 + [QUIET] * 9) * 2:
        assert wake.feed(frame, 200) is None
    gate.set()
    heard = say(wake, seconds=0)
    assert heard.name == '가제툴' and heard.audio is not None


@pytest.mark.parametrize('dead', [0, 1])
def test_시동어_하나가_꺼져도_나머지를_들음(dead):
    speech = SpeechWake(Mock(side_effect=RuntimeError('꺼짐') if dead == 0 else lambda audio: '가제툴', spec=['__call__']))
    model, warn = Mock(phrase='헬로 로키', threshold=0.3, score=0.1), Mock()
    model.feed.side_effect = RuntimeError('꺼짐') if dead else None
    model.feed.return_value = None
    both = BothWake([speech, model], warn)
    assert both.phrase == '가제툴' and both.threshold == 0.3
    heard = say(both)
    assert warn.call_count == 1 and both.phrase == ('가제툴' if dead else '헬로 로키') and bool(heard) is bool(dead)


def test_모두_꺼져도_듣기는_이어감():
    both = BothWake([SpeechWake(Mock(side_effect=RuntimeError('꺼짐'), spec=['__call__']))], Mock())
    assert say(both) is None and both.phrase is None
    both.reset()
    assert say(both) is None
    both.close()


@pytest.mark.parametrize('text, left', [('가제툴, 아니', '아니'), ('가제툴, 아뇨', '아뇨'), ('가제툴 야', ''), ('가제툴아 망치 줘', '망치 줘'), ('야, 가제툴! 정리해', '정리해'), ('하이 가제툴 야 멈춰', '멈춰')])
def test_부른_말만_뗌(text, left):
    assert WAKE.sub('', text).strip() == left
