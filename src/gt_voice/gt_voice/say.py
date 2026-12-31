"""대답을 스피커로 말한다. 로봇에 연결하지 않는다. 마이크가 있는 노트북에서 give_voice와 gt_ui가 쓴다.

  python3 -m gt_voice.say 망치는 3, 4번에 걸칠게요.     한 문장을 들어 본다
  python3 -m gt_voice.say --prepare                     자주 쓰는 대답을 미리 만들어 둔다(소리는 내지 않는다)

글은 OpenAI로 보내 소리로 바꾸고 GT_DATA_DIR/voice에 남겨, 같은 말은 인터넷 없이 바로 나온다. OpenAI를 쓸 수 없으면 노트북의 espeak-ng로 말한다.
GT_SPEAK=0이면 말하지 않는다.
"""
import ctypes
import hashlib
import os
import queue
import re
import sys
import threading
import time
from collections import namedtuple

import numpy as np
from rclpy.logging import get_logger

from gt_voice.command import STOP_IN, WAKE
from gt_voice.tools import NAMES

log = get_logger("say")
MODEL, VOICE = "gpt-4o-mini-tts", "coral"
TONE = "한국어로 또렷하고 친절하게, 조금 빠르게 말한다. 작업을 돕는 로봇의 짧은 대답이다."
RATE = 24000                  # OpenAI가 pcm으로 주는 소리: 24kHz, 16비트, 한 채널
BLOCK = RATE // 20            # 0.05초씩 내보내 그만하라면 바로 그친다
LATE = 8.0                    # 이보다 오래 밀린 대답은 이미 지난 이야기라 버린다(초)
ECHO = 10.0                   # 말이 끝나고 이만큼(초)은 마이크에 내 목소리가 섞였을 수 있다. 녹음과 글로 바꾸는 시간을 더한 값
REST = 60.0                   # OpenAI가 안 되면 이만큼(초)은 다시 묻지 않는다
DONE = ("완료", "취소", "거절", "중단", "잠김")
Line = namedtuple("Line", "text at turn kind")
# kind: "결과"는 밀려도 버리지 않는다. "안내"는 움직이는 중에도 말하지만 멈추면 버린다. 나머지는 ""
MOVING = "지금 움직여요. 팔에서 떨어져 주세요."


def spoken(text):
    """소리로 읽을 문장만. 프로그램 이름이나 명령어가 든 문장, 마이크가 다시 들으면 안 되는 문장은 뺀다."""
    parts = re.split(r"(?<=[.!?])\s+|\n", text)
    return " ".join(p.strip() for p in parts if p.strip() and not re.search("[A-Za-z_]{3,}", p) and not WAKE.search(p)
                    and not STOP_IN.search(re.sub(r"[\W_]", "", p)))


def reply(action, tool=""):
    """명령을 알아들었다는 짧은 대답. 멈춤과 취소는 작업 노드가 결과를 알려 주므로 말하지 않는다."""
    name = NAMES.get(tool, tool) or "공구"
    name += "을" if (ord(name[-1]) - 0xAC00) % 28 else "를"
    return {"deliver": f"네, {name} 가져올게요.", "deliver_left": f"네, {name} 왼쪽에 가져올게요.", "deliver_right": f"네, {name} 오른쪽에 가져올게요.",
            "return": f"네, {name} 걸어 둘게요.", "hold": "네, 자를 눌러 줄게요.", "release": "네, 놓을게요.", "tidy": "네, 책상을 정리할게요.", "check": "네, 걸이판을 보고 올게요."}.get(action, "")


def news(kind, text):
    """작업 상태 가운데 소리로 알릴 말. 움직이는 단계마다 말하면 "멈춰"를 듣는 데 방해가 된다."""
    text = text.split("\n")[0]
    if kind == "확인 대기" or kind == "확인 중" and re.search(r"(?:걸칠게요|걸어둘게요)\.$", text):
        return spoken(text)
    if kind in DONE:
        return spoken(text) or {"완료": "", "취소": ""}.get(kind, "문제가 생겼어요. 화면을 봐 주세요.")
    return ""


class Espeak:
    """노트북 안의 espeak-ng. 기계 같은 소리지만 인터넷이 필요 없다."""

    def __init__(self):
        self.lib = ctypes.CDLL("libespeak-ng.so.1")
        self.rate = self.lib.espeak_Initialize(2, 0, None, 0)                    # 2: 스피커로 내지 않고 소리 값만 받는다
        if self.rate <= 0 or self.lib.espeak_SetVoiceByName(b"ko"):
            raise RuntimeError("espeak-ng의 한국어를 켜지 못했습니다")
        self.parts = []
        self.keep = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)(self.take)
        self.lib.espeak_SetSynthCallback(self.keep)

    def take(self, wav, count, events):
        if wav and count > 0:
            self.parts.append(np.ctypeslib.as_array(wav, (count,)).copy())
        return 0

    def make(self, text):
        self.parts.clear()
        data = text.encode() + b"\0"
        if self.lib.espeak_Synth(data, ctypes.c_size_t(len(data)), 0, 1, 0, 1, None, None) or not self.parts:      # 1: UTF-8
            raise RuntimeError("espeak-ng가 소리를 만들지 못했습니다")
        audio = np.concatenate(self.parts)
        at = np.arange(int(len(audio) * RATE / self.rate)) * self.rate / RATE
        return np.interp(at, np.arange(len(audio)), audio).astype(np.int16)


class Speaker:
    """말을 차례로 소리 낸다. 부르는 쪽은 기다리지 않는다. 소리를 못 내도 글로는 보이므로 오류를 던지지 않는다."""

    def __init__(self, make=None, play=None, folder=None, spare=None):
        self.make, self.play = make or self.ask, play or self.sound
        self.folder = folder or os.path.join(os.path.expanduser(os.getenv("GT_DATA_DIR", "~/gadgetool_data")), "voice")
        self.spare, self.rest = spare, float("-inf")         # OpenAI 대신 쓰는 소리, 이 시각까지는 OpenAI에 묻지 않는다
        self.on = os.getenv("GT_SPEAK", "1") != "0"
        self.lines, self.client = queue.Queue(), None
        self.turn, self.listening, self.talking, self.ended = 0, False, False, float("-inf")
        self.moved = float("-inf")                           # 로봇이 움직이기 시작한 시각
        self.warned = False                                  # 이번 작업에서 움직인다고 알렸는지
        self.told = {}                                       # 알린 상태 글과 시각
        self.state = None                                    # 마지막으로 받은 작업 상태. 같은 글이 1초마다 온다
        threading.Thread(target=self.run, daemon=True).start()

    def say(self, text, kind=""):
        text = spoken(text)
        if text and self.on:
            self.told[text] = time.monotonic()
            self.lines.put(Line(text, time.monotonic(), self.turn, kind))

    def task(self, kind, text):
        """작업 상태. 바뀔 때만 말하고, 방금 대답으로 말한 것은 되풀이하지 않는다."""
        old, self.state = self.state, (kind, text)
        if old == self.state or old is None and kind != "잠김":      # 켜기 전에 끝난 일은 알리지 않는다. 잠김은 지금도 그렇다
            return
        words = news(kind, text)
        if kind == "이동 중":
            self.moved = time.monotonic()
            if not self.warned:                              # 상태는 1초마다 최신 것만 와서 출발 안내를 못 받을 수 있다
                words = MOVING
        if words == MOVING or kind in DONE or kind == "대기":
            self.warned = words == MOVING
        notice = kind == "확인 대기" or words == MOVING
        if notice or kind in DONE:                           # 떨어지라거나 당기라는 말이 앞 대답에 밀리지 않고, 끝난 뒤 앞의 안내가 나오지 않게 한다
            self.cut()
        if words and not (kind == "확인 중" and time.monotonic() - self.told.get(words, float("-inf")) < 30):
            self.say(words, kind="결과" if kind in DONE else "안내" if notice else "")

    def hear(self, kind):
        """듣기의 상태(ListenNode의 알림). 사람이 말하면 하던 말과 밀린 말을 그친다."""
        if kind in ("listening", "transcribing", "text"):
            self.cut()
        if kind in ("listening", "transcribing", "waiting", "text", "ask", "command", "error", "no_speech", "no_mic"):
            self.listening = kind == "listening"

    def cut(self):
        self.turn += 1

    def echo(self):
        """지금 마이크로 들은 것에 내 목소리가 섞였을 수 있는지"""
        return self.talking or time.monotonic() - self.ended < ECHO

    def late(self, line):
        """지난 이야기이거나, 로봇이 움직이기 전에 못 한 말. 움직이는 동안은 "멈춰"를 듣는 것이 먼저다."""
        return line.kind != "결과" and (time.monotonic() - line.at > LATE or line.kind != "안내" and line.at < self.moved)

    def stale(self, line):
        return line.turn != self.turn and line.kind != "결과"

    def run(self):
        while True:
            line = self.lines.get()
            try:
                if self.stale(line):
                    continue
                audio = self.load(line.text)
                while self.listening and not self.stale(line):
                    time.sleep(0.05)
                turn = self.turn                             # 살피기 전에 적어야 그 사이의 멈춤을 놓치지 않는다
                if self.stale(line) or self.late(line):
                    continue
                self.talking = True
                self.play(audio, lambda: turn != self.turn or self.listening)
            except Exception as why:
                log.warning(f"대답을 소리로 내지 못했습니다. 글로는 보입니다: {why}")
            finally:
                if self.talking:
                    self.ended, self.talking = time.monotonic(), False

    def load(self, text):
        path = os.path.join(self.folder, hashlib.sha1("|".join((MODEL, VOICE, TONE, text)).encode()).hexdigest()[:20] + ".pcm")
        if os.path.exists(path):
            with open(path, "rb") as f:
                return np.frombuffer(f.read(), np.int16)
        if time.monotonic() < self.rest:
            return self.local(text)
        try:
            data = self.make(text)
        except Exception as why:
            self.rest = time.monotonic() + REST
            log.warning(f"OpenAI로 소리를 만들지 못해 노트북의 목소리로 말합니다: {why}")
            return self.local(text)
        data = data[:len(data) // 2 * 2]
        os.makedirs(self.folder, exist_ok=True)
        with open(f"{path}.{os.getpid()}", "wb") as f:       # 쓰다가 꺼져도 잘린 소리가 남지 않게 다 쓴 뒤 이름을 바꾼다
            f.write(data)
        os.replace(f"{path}.{os.getpid()}", path)
        return np.frombuffer(data, np.int16)

    def local(self, text):
        self.spare = self.spare or Espeak()
        return self.spare.make(text)

    def ask(self, text):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI(timeout=6.0, max_retries=0)  # OPENAI_API_KEY 환경 변수를 쓴다
        return self.client.audio.speech.create(model=MODEL, voice=VOICE, instructions=TONE, input=text, response_format="pcm").content

    def sound(self, audio, stop):
        import sounddevice as sd
        with sd.OutputStream(samplerate=RATE, channels=1, dtype="int16") as out:
            for k in range(0, len(audio), BLOCK):
                if stop():
                    out.abort()
                    return
                out.write(audio[k:k + BLOCK].reshape(-1, 1))


def common():
    """시연에서 자주 나올 대답"""
    tools = "hammer", "wrench", "monkey_wrench", "monkey_wrench_blue"
    return [reply(a) for a in ("tidy", "check", "hold", "release")] + [reply("deliver", t) for t in tools] + [
        MOVING, "손을 떼고 잠시 기다린 뒤, 공구를 잡고 옆으로 살짝 당겨 주세요.", "요청을 취소했어요.",
        "망치는 3, 4번에 걸칠게요.", *(f"{NAMES[t]}를 건넸어요." for t in tools)]


def main():
    words = sys.argv[1:]
    if not words:
        print(__doc__)
        return 2
    speaker = Speaker()
    try:
        if words == ["--prepare"]:
            for text in common():
                speaker.load(text)
                if time.monotonic() < speaker.rest:
                    log.error("미리 만들지 못했습니다. OpenAI 프로젝트에서 음성 모델을 쓸 수 있는지 확인하세요.")
                    return 1
                log.info(text)
        else:
            text = spoken(" ".join(words))
            if not text:
                log.warning("소리로 읽지 않는 문장입니다.")
                return 1
            speaker.sound(speaker.load(text), lambda: False)
    except Exception as why:
        log.error(f"소리를 만들거나 내지 못했습니다: {why}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
