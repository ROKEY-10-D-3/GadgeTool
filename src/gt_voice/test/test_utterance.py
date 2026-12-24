import numpy as np

from gt_voice.utterance import (
    DONE, FRAME, FRAME_SEC, NO_SPEECH, RECORDING, NoiseFloor, Utterance)

QUIET = np.full(FRAME, 10, dtype=np.int16)
LOUD = np.full(FRAME, 3000, dtype=np.int16)


def feed(utterance, frame, seconds):
    state = RECORDING
    for _ in range(round(seconds / FRAME_SEC)):
        state = utterance.feed(frame)
        if state != RECORDING:
            break
    return state


def test_말이_끝나고_조용하면_완료():
    u = Utterance(200)
    assert feed(u, QUIET, 1.0) == RECORDING
    assert feed(u, LOUD, 1.0) == RECORDING
    assert feed(u, QUIET, 1.2) == DONE


def test_문장_중간의_짧은_쉼은_이어서_녹음():
    u = Utterance(200)
    feed(u, LOUD, 1.0)
    assert feed(u, QUIET, 0.6) == RECORDING
    assert feed(u, LOUD, 0.5) == RECORDING


def test_말이_없으면_대기로():
    assert feed(Utterance(200), QUIET, 6.0) == NO_SPEECH


def test_시동어_끝소리는_명령으로_보지_않음():
    u = Utterance(200, ignore_sec=0.3)
    feed(u, LOUD, 0.24)
    assert feed(u, QUIET, 1.5) == RECORDING


def test_계속_시끄러우면_최대_길이에서_끝냄():
    assert feed(Utterance(200), LOUD, 11.0) == DONE


def test_기준값은_주변_소음에_맞춤():
    noise = NoiseFloor()
    assert noise.threshold == 200
    for _ in range(60):
        noise.add(np.full(FRAME, 500, dtype=np.int16))
    assert noise.threshold == 1500
