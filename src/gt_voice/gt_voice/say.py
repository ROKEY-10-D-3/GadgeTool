"""대답을 스피커로 말한다. 로봇에 연결하지 않는다. 마이크가 있는 노트북에서 give_voice와 gt_ui가 쓴다.

  python3 -m gt_voice.say 망치는 3, 4번에 걸칠게요.     한 문장을 들어 본다
  python3 -m gt_voice.say --prepare                     자주 쓰는 대답을 미리 만들어 둔다(소리는 내지 않는다)

노트북 안의 Supertonic(say_ko.py)이 GT_SPEAK_VOICE(기본 F1) 목소리로 만들고, 안 되면 espeak-ng로 말한다. 인터넷이 필요 없다.
GT_SPEAK_KEY에 OpenAI 키를 넣으면 OpenAI 목소리를 먼저 쓴다. 만든 소리는 GT_DATA_DIR/voice에 남겨 같은 말은 바로 나온다.
GT_SPEAK=0이면 말하지 않는다.
"""
import atexit
import ctypes
import hashlib
import os
import queue
import re
import select
import struct
import subprocess
import sys
import threading
import time
from collections import namedtuple

import numpy as np
from rclpy.logging import get_logger

from gt_voice.command import ENDS, NAME, STOP_IN, WAKE
from gt_voice.tool_repo import data_dir
from gt_voice.tools import BUILT_IN, NAMES

log = get_logger("say")
DATA_DIR = data_dir()
MODEL, VOICE = "gpt-4o-mini-tts", "coral"
TONE = "한국어로 또렷하고 친절하게, 조금 빠르게 말한다. 작업을 돕는 로봇의 짧은 대답이다."
RATE = 44100                  # 내보내는 소리: 44.1kHz, 16비트, 한 채널
BLOCK = RATE // 20            # 0.05초씩 내보내 그만하라면 바로 그친다
LATE = 8.0                    # 이보다 오래 밀린 대답은 이미 지난 이야기라 버린다(초)
ECHO = 10.0                   # 말이 끝나고 이만큼(초)은 마이크에 내 목소리가 섞였을 수 있다. 녹음과 글로 바꾸는 시간을 더한 값
REST = 60.0                   # 목소리 하나가 안 되면 이만큼(초)은 다음 목소리를 쓴다
WAIT = 6.0                    # Supertonic이 한 문장을 만들 때까지 기다리는 시간(초). 넘으면 espeak-ng로 말한다. LATE보다 짧아야 한다
Line = namedtuple("Line", "text at turn kind")
# kind: "결과"는 밀려도 버리지 않는다. "안내"는 움직이는 중에도 말하지만 멈추면 버린다. 나머지는 ""
MOVING = "지금 움직여요. 팔에서 떨어져 주세요."


def spoken(text):
    """소리로 읽을 문장만. 프로그램 이름이나 명령어가 든 문장, 마이크가 다시 들으면 안 되는 문장은 뺀다."""
    parts = re.split(r"(?<=[.!?])\s+|\n", text)
    return " ".join(p.strip() for p in parts if p.strip() and not re.search("[A-Za-z_]{3,}", p) and not WAKE.search(p) and not NAME.search(p)
                    and not STOP_IN.search(re.sub(r"[\W_]", "", p)))


def count(n):
    """8 → 팔, 28 → 이십팔"""
    out = ""
    for unit, name in ((1000, "천"), (100, "백"), (10, "십"), (1, "")):
        d, n = divmod(n, unit)
        out += ("" if d == 1 and name else " 일이삼사오육칠팔구"[d]) + name if d else ""
    return out or "영"


def tally(n):
    """개수와 시각을 세는 말. 2 → 두, 19 → 열아홉"""
    if not 0 < n < 100:
        return count(n)
    ten, one = divmod(n, 10)
    if n == 20:
        return "스무"
    return ["", "열", "스물", "서른", "마흔", "쉰", "예순", "일흔", "여든", "아흔"][ten] + ["", "한", "두", "세", "네", "다섯", "여섯", "일곱", "여덟", "아홉"][one]


def aloud(text):
    """숫자를 한글로 바꾼다. 그대로 주면 목소리가 "8번"을 "팔 번"으로 읽지 않을 때가 있다."""
    text = re.sub(r"(?<!\d)(\d{1,2})-(\d{1,2})(?= \d{1,2}:)", r"\1월 \2일", text)
    text = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", lambda m: ("오전 " if int(m[1]) < 12 else "오후 ") + f"{(int(m[1]) - 1) % 12 + 1}시" + (f" {int(m[2])}분" if int(m[2]) else ""), text)
    text = re.sub(r"(?<=\d) ?mm(?![A-Za-z])", "밀리미터", re.sub(r"(?<=\d) ?cm(?![A-Za-z])", "센티미터", text))
    text = re.sub(r"\b1번째", "첫 번째", re.sub(r"\b6월", "유월", re.sub(r"\b10월", "시월", text)))
    text = re.sub(r"\d{1,2}(?= ?(?:개|시|명|가지|군데|번째))(?!\d)", lambda m: tally(int(m[0])) + " ", text)
    text = re.sub(r"(\d{1,4})\.(\d+)", lambda m: count(int(m[1])) + " 점 " + "".join("영일이삼사오육칠팔구"[int(d)] for d in m[2]), text)
    return re.sub(r"  +", " ", re.sub(r"(?<!\d)\d{1,4}(?!\d)", lambda m: count(int(m[0])), text))


def reply(action, tool=""):
    """명령을 알아들었다는 짧은 대답. 멈춤과 취소는 작업 노드가 결과를 알려 주므로 말하지 않는다."""
    name = NAMES.get(tool, tool) or "공구"
    name += "을" if (ord(name[-1]) - 0xAC00) % 28 else "를"
    return {"deliver": f"네, {name} 가져올게요.", "deliver_left": f"네, {name} 왼쪽에 가져올게요.", "deliver_right": f"네, {name} 오른쪽에 가져올게요.",
            "return": f"네, {name} 걸어 둘게요.", "hold": "네, 자를 눌러 줄게요.", "release": "네, 놓을게요.", "tidy": "네, 책상을 정리할게요.", "check": "네, 걸이판을 보고 올게요.",
            "catch": "네, 들고 있는 자를 잡아 줄게요.", "nut": "네, 너트에 맞출게요.", "register": "네, 등록할게요."}.get(action, "")


def news(kind, text):
    """작업 상태 가운데 소리로 알릴 말. 움직이는 단계마다 말하면 "멈춰"를 듣는 데 방해가 된다."""
    text = text.split("\n")[0]
    if kind == "확인 대기" or kind == "확인 중" and re.search(r"(?:걸칠게요|걸어둘게요)\.$", text):
        return spoken(text)
    if kind in ENDS:
        return spoken(text) or {"완료": "", "취소": ""}.get(kind, "문제가 생겼어요. 화면을 봐 주세요.")
    return ""


def fit(audio, rate):
    """소리를 내보내는 빠르기로 맞춘다."""
    at = np.arange(int(len(audio) * RATE / rate)) * rate / RATE
    return np.interp(at, np.arange(len(audio)), audio).astype(np.int16)


class OpenAIVoice:
    """OpenAI의 목소리. 말할 글이 인터넷으로 나간다."""
    name, client = "|".join((MODEL, VOICE, TONE)), None

    def make(self, text):
        if self.client is None:
            from openai import OpenAI
            self.client = OpenAI(api_key=os.environ["GT_SPEAK_KEY"], timeout=6.0, max_retries=0)
        data = self.client.audio.speech.create(model=MODEL, voice=VOICE, instructions=TONE, input=text, response_format="pcm").content
        return fit(np.frombuffer(data[:len(data) // 2 * 2], np.int16), 24000)      # 24kHz 16비트로 준다


class Supertonic:
    """노트북 안의 한국어 목소리. 따로 만든 파이썬 환경(GT_TTS_ENV)에서 돈다."""

    def __init__(self, wait=WAIT):
        self.voice, self.wait, self.work = os.getenv("GT_SPEAK_VOICE") or "F1", wait, None
        self.lock = threading.RLock()
        self.name = f"supertonic-3|{self.voice}"
        atexit.register(self.close)

    def close(self):
        if self.work is not None:
            self.work.kill()
            self.work.wait()
            self.work = None

    def start(self):
        with self.lock:
            if self.work is None or self.work.poll() is not None:
                self.launch()

    def launch(self):
        python = os.path.join(os.path.expanduser(os.getenv("GT_TTS_ENV") or os.path.join(DATA_DIR, "tts_env")), "bin/python")
        here = os.path.dirname(os.path.abspath(__file__))
        self.work = subprocess.Popen(["nice", "-n", "5", python, "-B", os.path.join(here, "say_ko.py"), self.voice],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)

    def make(self, text):
        self.start()
        try:
            self.work.stdin.write(" ".join(text.split()).encode() + b"\n")
            until = time.monotonic() + self.wait
            size = struct.unpack("<I", self.read(4, until))[0]
            if not size:
                raise RuntimeError("Supertonic이 소리를 만들지 못했습니다")
            return np.frombuffer(self.read(size, until), np.int16)
        except (OSError, TimeoutError, EOFError):            # 늦게 온 소리가 다음 말에 섞이지 않게 새로 켠다
            self.close()
            raise

    def read(self, size, until):
        data = b""
        while len(data) < size:
            if not select.select([self.work.stdout], [], [], max(0.0, until - time.monotonic()))[0]:
                raise TimeoutError("Supertonic이 답하지 않습니다")
            more = os.read(self.work.stdout.fileno(), size - len(data))
            if not more:
                raise EOFError("Supertonic이 꺼졌습니다. GT_TTS_ENV를 확인하세요(docs/setup.md)")
            data += more
        return data


class Espeak:
    """노트북 안의 espeak-ng. 기계 같은 소리지만 따로 준비할 것이 없다."""
    name, lib = "", None      # 이름이 없으면 저장하지 않는다. 제대로 된 목소리가 돌아오면 그것으로 말한다

    def start(self):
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
        if self.lib is None:
            self.start()
        self.parts.clear()
        data = text.encode() + b"\0"
        if self.lib.espeak_Synth(data, ctypes.c_size_t(len(data)), 0, 1, 0, 1, None, None) or not self.parts:      # 1: UTF-8
            raise RuntimeError("espeak-ng가 소리를 만들지 못했습니다")
        return fit(np.concatenate(self.parts), self.rate)


class Speaker:
    """말을 차례로 소리 낸다. 부르는 쪽은 기다리지 않는다. 소리를 못 내도 글로는 보이므로 오류를 던지지 않는다."""

    def __init__(self, voices=None, play=None, folder=None):
        self.voices = voices or [*([OpenAIVoice()] if os.getenv("GT_SPEAK_KEY") else []), Supertonic(), Espeak()]      # 앞의 것부터 쓴다
        self.rest = {}                                       # 안 된 목소리를 다시 써 볼 시각
        self.play = play or self.sound
        self.folder = folder or os.path.join(DATA_DIR, "voice")
        self.on = os.getenv("GT_SPEAK", "1") != "0"
        self.lines = queue.Queue()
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
        if words == MOVING or kind in ENDS or kind == "대기":
            self.warned = words == MOVING
        notice = kind == "확인 대기" or words == MOVING
        if notice or kind in ENDS:                           # 떨어지라거나 당기라는 말이 앞 대답에 밀리지 않고, 끝난 뒤 앞의 안내가 나오지 않게 한다
            self.cut()
        if words and not (kind == "확인 중" and time.monotonic() - self.told.get(words, float("-inf")) < 30):
            self.say(words, kind="결과" if kind in ENDS else "안내" if notice else "")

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
        for voice in self.voices:
            if self.on and isinstance(voice, Supertonic):    # 모델을 미리 켜 둬야 첫 대답이 늦지 않다
                try:
                    voice.start()
                except OSError:                              # 설치하지 않은 노트북. 말할 때 알린다
                    pass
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
        why, text = None, aloud(text)
        for voice in self.voices:
            path = os.path.join(self.folder, hashlib.sha1(f"{voice.name}|{RATE}|{text}".encode()).hexdigest()[:20] + ".pcm")
            if voice.name and os.path.exists(path):
                with open(path, "rb") as f:
                    return np.frombuffer(f.read(), np.int16)
            if time.monotonic() < self.rest.get(voice, 0.0):
                continue
            try:
                audio = voice.make(text)
            except Exception as error:
                why = error
                if voice is not self.voices[-1]:             # 마지막 목소리는 쉬면 아무 말도 못 한다
                    self.rest[voice] = time.monotonic() + REST
                log.warning(f"{type(voice).__name__} 목소리를 쓰지 못했습니다: {error}")
                continue
            if voice.name:
                self.save(path, audio)
            return audio
        raise RuntimeError(why or "쓸 수 있는 목소리가 없습니다")

    def save(self, path, audio):
        try:
            os.makedirs(self.folder, exist_ok=True)
            with open(f"{path}.{os.getpid()}", "wb") as f:   # 쓰다가 꺼져도 잘린 소리가 남지 않게 다 쓴 뒤 이름을 바꾼다
                f.write(bytes(audio))
            os.replace(f"{path}.{os.getpid()}", path)
        except OSError as error:
            log.warning(f"만든 소리를 저장하지 못했습니다: {error}")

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
    tools = [t for t in ("hammer", "wrench", "monkey_wrench", "monkey_wrench_blue") if t in NAMES] + [t for t in NAMES if t not in BUILT_IN]      # 등록한 공구도
    return [reply(a) for a in ("tidy", "check", "hold", "release")] + [reply("deliver", t) for t in tools] + [
        MOVING, "손을 떼고 잠시 기다린 뒤, 공구를 잡고 옆으로 살짝 당겨 주세요.", "요청을 취소했어요.",
        "검은 몽키, 파란 몽키 중 어느 것을 드릴까요?", "망치는 3, 4번에 걸칠게요.", *(f"{NAMES[t]}를 건넸어요." for t in tools)]


def main():
    words = sys.argv[1:]
    if not words:
        print(__doc__)
        return 2
    speaker = Speaker()
    for voice in speaker.voices:
        if isinstance(voice, Supertonic):
            voice.wait = 600.0                               # 처음에는 모델을 받는다
    try:
        if words == ["--prepare"]:
            for text in common():
                speaker.load(text)
                if speaker.rest:
                    log.error("미리 만들지 못했습니다. 위의 까닭과 docs/setup.md를 보세요.")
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
