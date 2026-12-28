import numpy as np
import pytest

from gt_voice.utterance import FRAME, FRAME_SEC
from gt_voice.wake import SpeechWake

QUIET = np.full(FRAME, 10, dtype=np.int16)
LOUD = np.full(FRAME, 3000, dtype=np.int16)


def say(wake, seconds=1.0):
    """말하고 조용해질 때까지 넣고, 처음 나온 결과를 돌려준다."""
    for frame in [QUIET] * 5 + [LOUD] * round(seconds / FRAME_SEC) + [QUIET] * 10:
        heard = wake.feed(frame, 200)
        if heard:
            return heard
    return None


@pytest.mark.parametrize('text, called, more', [
    ('하이 가제툴', True, False),
    ('하이, 가재툴!', True, False),
    ('하이 가제툴 자 좀 잡아줘', True, True),
    ('가제툴', False, False),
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
