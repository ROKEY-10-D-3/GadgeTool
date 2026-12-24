"""마이크 프레임을 받아 한 문장의 시작과 끝을 판단한다. 마이크와 ROS에 의존하지 않는다."""

from collections import deque

import numpy as np

SAMPLE_RATE = 16000
FRAME = 1280  # 80 ms. openWakeWord 입력 단위
FRAME_SEC = FRAME / SAMPLE_RATE

RECORDING = 'recording'
DONE = 'done'
NO_SPEECH = 'no_speech'


def rms(frame):
    return float(np.sqrt(np.mean(np.square(frame.astype(np.float64)))))


class NoiseFloor:
    """대기 중 최근 5초의 조용한 구간으로 말소리 기준값을 정한다."""

    def __init__(self, ratio=3.0, minimum=200.0):
        self._levels = deque(maxlen=int(5.0 / FRAME_SEC))
        self._ratio = ratio
        self._minimum = minimum

    def add(self, frame):
        self._levels.append(rms(frame))

    @property
    def threshold(self):
        if not self._levels:
            return self._minimum
        return max(self._minimum, self._ratio * float(np.percentile(self._levels, 20)))


class Utterance:
    """말이 시작된 뒤 조용해지면 끝낸다. ignore_sec 동안의 소리는 시작으로 보지 않는다."""

    def __init__(self, threshold, ignore_sec=0.0, wait_sec=5.0, silence_sec=1.0,
                 min_speech_sec=0.24, max_sec=10.0):
        self._threshold = threshold
        self._ignore_sec = ignore_sec
        self._wait_sec = wait_sec
        self._silence_sec = silence_sec
        self._min_speech_sec = min_speech_sec
        self._max_sec = max_sec
        self._frames = []
        self._speech_sec = 0.0
        self._quiet_sec = 0.0

    def feed(self, frame):
        self._frames.append(frame)
        elapsed = len(self._frames) * FRAME_SEC
        loud = rms(frame) >= self._threshold
        if loud and elapsed > self._ignore_sec:
            self._speech_sec += FRAME_SEC
            self._quiet_sec = 0.0
        else:
            self._quiet_sec += FRAME_SEC

        started = self._speech_sec >= self._min_speech_sec - 1e-6
        if not started:
            return NO_SPEECH if elapsed >= self._wait_sec else RECORDING
        if self._quiet_sec >= self._silence_sec or elapsed >= self._max_sec:
            return DONE
        return RECORDING

    @property
    def audio(self):
        return np.concatenate(self._frames)
