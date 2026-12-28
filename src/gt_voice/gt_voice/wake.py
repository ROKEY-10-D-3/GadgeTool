"""시동어를 기다린다. 수업 모델("헬로 로키")과 노트북용 받아쓰기("하이 가제툴") 중 하나를 쓴다."""

import json
import os
import re
import struct
import subprocess
from collections import deque
from typing import NamedTuple

import numpy as np

from gt_voice.ruler_voice import EARS_ENV, HERE, WAKE
from gt_voice.utterance import FRAME_SEC, rms


class Heard(NamedTuple):
    name: str
    audio: object = None  # 부르면서 명령까지 말했으면 그 소리


class ModelWake:
    """openWakeWord 모델로 듣는다."""

    def __init__(self, paths, threshold, phrase):
        from openwakeword.model import Model
        self._model = Model(wakeword_models=paths)
        self.threshold, self.phrase, self.score = threshold, phrase, None

    def feed(self, frame, _loud):
        name, score = max(self._model.predict(frame).items(), key=lambda item: item[1])
        self.score = float(score)
        return Heard(f'{name} ({self.score:.2f})') if self.score >= self.threshold else None

    def reset(self):
        self._model.reset()

    def close(self):
        pass


class LocalEar:
    """wake_ear.py를 따로 켜고 소리를 글로 바꾼다. 인터넷을 쓰지 않는다."""

    def __init__(self, env=EARS_ENV):
        self._process = subprocess.Popen(
            ['nice', '-n', '5', os.path.join(env, 'bin/python'), '-B',
             os.path.join(HERE, 'wake_ear.py'), env],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            self.device = self._answer().split()[-1]  # gpu 또는 cpu
        except RuntimeError:
            self.close()
            raise

    def _answer(self):
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError('노트북용 음성 인식기가 꺼졌습니다')
        return json.loads(line)

    def __call__(self, audio):
        data = audio.tobytes()
        try:
            self._process.stdin.write(struct.pack('<I', len(data)) + data)
            self._process.stdin.flush()
        except OSError as error:
            raise RuntimeError('노트북용 음성 인식기가 꺼졌습니다') from error
        return self._answer()

    def close(self):
        self._process.terminate()
        self._process.wait(timeout=3.0)


class SpeechWake:
    """말 한마디가 끝날 때마다 글로 바꿔 "하이 가제툴"이 있는지 본다."""

    phrase, score, threshold = '하이 가제툴', None, None

    def __init__(self, hear, pause_sec=0.6, min_sec=0.4, max_sec=8.0):
        self._hear = hear
        self._pause_sec, self._min_sec, self._max_sec = pause_sec, min_sec, max_sec
        self.reset()

    def reset(self):
        self._before = deque(maxlen=5)  # 첫소리가 잘리지 않게 말 앞의 0.4초를 붙인다
        self._frames, self._loud_sec, self._quiet_sec = [], 0.0, 0.0

    def feed(self, frame, loud):
        if not self._frames and rms(frame) < loud:
            self._before.append(frame)
            return None
        self._frames.append(frame)
        if rms(frame) >= loud:
            self._loud_sec += FRAME_SEC
            self._quiet_sec = 0.0
        else:
            self._quiet_sec += FRAME_SEC
        if self._quiet_sec < self._pause_sec and len(self._frames) * FRAME_SEC < self._max_sec:
            return None
        audio, enough = np.concatenate([*self._before, *self._frames]), self._loud_sec >= self._min_sec
        self.reset()
        if not enough:
            return None
        text = self._hear(audio)
        called = WAKE.search(text)
        if not called:
            return None
        more = len(re.findall('[가-힣]', text[called.end():])) >= 2
        return Heard(called.group().strip(), audio if more else None)

    def close(self):
        if hasattr(self._hear, 'close'):
            self._hear.close()
