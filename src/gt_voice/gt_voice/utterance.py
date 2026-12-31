"""마이크 프레임을 받아 한 문장의 시작과 끝을 판단한다. 마이크와 ROS에 의존하지 않는다."""

import threading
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


class StopEar:
    """로봇이 움직이는 동안 시동어 없이 한마디씩 모아 글로 바꾼다. 바꾸는 동안에도 다음 말을 모은다."""

    def __init__(self, hear, pause_sec=0.4, min_sec=0.24, max_sec=2.5, busy=2):
        """hear(소리)는 따로 돈다. busy는 한꺼번에 바꿀 수 있는 수. 더 밀리면 오래된 말이라 버린다."""
        self._hear, self._slots = hear, threading.Semaphore(busy)
        self._pause_sec, self._min_sec, self._max_sec = pause_sec, min_sec, max_sec
        self.reset()

    def reset(self):
        self._before = deque(maxlen=4)
        self._frames, self._loud_sec, self._quiet_sec = [], 0.0, 0.0

    def feed(self, frame, threshold):
        loud = rms(frame) >= threshold
        if not self._frames and not loud:
            self._before.append(frame)
            return
        self._frames.append(frame)
        self._loud_sec += FRAME_SEC if loud else 0.0
        self._quiet_sec = 0.0 if loud else self._quiet_sec + FRAME_SEC
        if self._quiet_sec < self._pause_sec and len(self._frames) * FRAME_SEC < self._max_sec:
            return
        audio, enough = np.concatenate([*self._before, *self._frames]), self._loud_sec >= self._min_sec - 1e-6
        self.reset()
        if enough and self._slots.acquire(blocking=False):
            threading.Thread(target=self._run, args=(audio,), daemon=True).start()

    def _run(self, audio):
        try:
            self._hear(audio)
        finally:
            self._slots.release()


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
