"""시동어를 기다린다. 수업 모델("헬로 로키")과 노트북용 받아쓰기("가제툴")를 함께 쓴다."""

import json
import os
import queue
import re
import struct
import subprocess
import threading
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
    """말 한마디가 끝날 때마다 글로 바꿔 "가제툴"이라고 불렀는지 본다. 글로 바꾸는 동안에도 마이크를 계속 읽는다."""

    phrase, score, threshold = '가제툴', None, None

    def __init__(self, hear, pause_sec=0.6, min_sec=0.4, max_sec=8.0):
        self._hear = hear
        self._pause_sec, self._min_sec, self._max_sec = pause_sec, min_sec, max_sec
        self._jobs, self._results = queue.Queue(maxsize=2), queue.Queue()
        self.reset()
        threading.Thread(target=self._run, daemon=True).start()

    def reset(self):
        self._turn = object()           # 그 전의 말은 결과가 와도 버린다
        self._called, self._left = None, 0  # 부르기만 한 이름(이어서 하던 말이 끝나면 함께 넘긴다), 글로 바꾸는 중인 말의 수
        self._clear()

    def _clear(self):
        self._before = deque(maxlen=5)  # 첫소리가 잘리지 않게 말 앞의 0.4초를 붙인다
        self._frames, self._loud_sec, self._quiet_sec = [], 0.0, 0.0

    def _run(self):
        while (job := self._jobs.get()) is not None:
            turn, audio = job
            try:
                self._results.put((turn, audio, self._hear(audio)))
            except Exception as error:
                self._results.put((turn, audio, error))

    def _check(self):
        """글로 바꾼 말 가운데 부른 것이 있으면 Heard"""
        while not self._results.empty():
            turn, audio, text = self._results.get()
            if isinstance(text, Exception):
                raise text
            if turn is not self._turn:
                continue
            self._left -= 1
            if self._called:            # 부른 뒤 이어 한 말이 그새 끝나 있었다
                return Heard(self._called, audio)
            called = WAKE.search(text)
            if not called:
                continue
            name = called.group().strip()
            rest = ''.join(re.findall('[가-힣]', text[called.end():]))
            if len(rest) >= 2 or rest in ('응', '네', '넵', '예', '어', '줘'):
                return Heard(name, audio)
            if not self._frames and not self._left:
                return Heard(name)
            self._called = name
        return None

    def feed(self, frame, loud):
        heard = self._check()
        if heard:
            return heard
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
        self._clear()
        if self._called and not self._left:
            return Heard(self._called, audio if enough else None)
        if enough:
            try:
                self._jobs.put_nowait((self._turn, audio))
                self._left += 1
            except queue.Full:          # 주변이 시끄러워 밀렸다
                pass
        return None

    def close(self):
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass
        if hasattr(self._hear, 'close'):
            self._hear.close()


class BothWake:
    """있는 시동어를 함께 듣는다. 하나가 꺼지면 나머지로 계속하고, 모두 꺼져도 듣기(버튼, 멈춤)는 이어 간다."""

    def __init__(self, wakes, warn):
        self._wakes, self._warn = list(wakes), warn          # 앞의 것이 화면에 보이는 시동어

    def _has(self, name):
        return next((v for w in self._wakes if (v := getattr(w, name)) is not None), None)

    phrase = property(lambda self: self._has('phrase'))
    score = property(lambda self: self._has('score'))
    threshold = property(lambda self: self._has('threshold'))

    def _each(self, work):
        for wake in list(self._wakes):
            try:
                if heard := work(wake):
                    return heard
            except Exception as error:
                self._wakes.remove(wake)
                self._warn(f'시동어 "{wake.phrase}"를 더 듣지 못함. 남은 시동어: {self.phrase or "없음. 버튼을 쓰세요"} ({error})')
        return None

    def feed(self, frame, loud):
        return self._each(lambda wake: wake.feed(frame, loud))

    def reset(self):
        self._each(lambda wake: wake.reset())

    def close(self):
        self._each(lambda wake: wake.close())
