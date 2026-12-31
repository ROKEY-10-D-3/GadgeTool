#!/usr/bin/env python3
"""
자를 고정해 달라는 말을 알아듣는다. 로봇은 움직이지 않는다. 로봇까지 움직이는 것은 gt_task의 ruler_task다.

  ros2 run gt_voice ruler_voice     말 알아듣기만 시험한다. 로봇과 카메라에 연결하지 않는다.

"하이 가제툴"이라고 부르고 삐 소리가 나면 말한다. 예: "자 좀 잡아줘", "이거 고정해줘" / "놔줘", "다 그었어"
"하이 가제툴, 자 좀 잡아줘"처럼 한 번에 말해도 된다. 말 대신 글로 쳐도 된다(기다리는 중에만).

"하이 가제툴"은 노트북 안에서 알아듣는다(wake_ear.py). "자 좀 잡아줘", "놔줘"처럼 뻔한 말도 그렇다.
그 밖의 말은 부른 말과 그 뒤에 한 말만 OpenAI로 보내 글로 바꾸고 뜻을 판단한다.
알아들은 글과 판단은 기록 폴더의 log.txt에 남는다.
"""
import collections
import io
import json
import os
import queue
import re
import select
import struct
import subprocess
import sys
import termios
import threading
import time
import wave

import numpy as np
from rclpy.logging import get_logger

from gt_voice.command import WAKE

log = get_logger("ruler_voice")

VOICE = os.path.expanduser(os.getenv("GT_VOICE_DIR", "~/corecode/VoiceProcessing"))      # 수업의 audio_device.py가 있는 곳
DATA_DIR = os.path.expanduser(os.getenv("GT_DATA_DIR", "~/gadgetool_data"))
EARS_ENV = os.path.expanduser(os.getenv("GT_EARS_ENV", "~/corecode/RulerHold/ears_env"))  # faster-whisper를 깐 가상환경
if "GT_EARS_ENV" not in os.environ and not os.path.exists(EARS_ENV):
    EARS_ENV = os.path.join(DATA_DIR, "ears_env")
RATE, FRAME = 16000, 1280     # 한 조각 0.08초
HERE = os.path.dirname(os.path.abspath(__file__))
LATE = 6.0                    # 이보다 오래 밀린 소리는 버린다(초)
PAUSE, SHORTEST = 0.6, 0.4    # 이만큼 조용하면 한마디가 끝난 것, 이보다 짧은 소리는 무시(초)
LONGEST, QUIET, PATIENCE = 6.0, 1.0, 4.0   # 말의 최대 길이, 이만큼 조용하면 끝, 말이 없으면 포기(초)
COUNT = 3                     # 알아듣고 나서 움직이기 전에 기다리는 시간(초). 이때 Esc를 누르면 취소

PROMPT = """너는 책상 위의 쇠자를 눌러 고정하는 로봇의 귀다. 사용자가 방금 한 말을 듣고 무엇을 원하는지 판단한다.
말은 음성 인식으로 옮긴 것이라 조금 틀렸을 수 있다. 특히 "자"가 "차", "짜", "좌", "저", "사"처럼 비슷한 소리로 자주 잘못 적힌다.
누르고 있을 때의 "놔줘"도 "나조", "나죠"처럼 잘못 적힐 수 있다.
이 책상에 자동차나 마시는 차는 없다. 그러니 "차 좀 잡아줘"는 "자 좀 잡아줘"로 본다.

지금 로봇의 상태: {state}

아래 낱말 중 하나만 출력한다.
hold: 자를 고정해 달라, 잡아 달라, 눌러 달라, 안 움직이게 해 달라는 부탁. "이거", "그거"라고 하거나 무엇인지 빼고 말해도 된다.
  예: 자 고정해줘 / 자 좀 잡아줘 / 이거 고정 좀 해줘 / 꽉 눌러줘 / 선 그을 거니까 잡고 있어 / 자가 자꾸 움직이네, 좀 도와줘
release: 이제 놓으라거나, 그만하라거나, 다 끝났다는 말. 예: 놔줘 / 이제 됐어 / 다 그었어 / 치워줘 / 그만 / 멈춰
cut: 칼로 자르겠다고 하면서 자를 고정해 달라는 부탁. 예: 칼로 자를 거니까 잡아줘
none: 그 밖의 모든 말. 하지 말라는 말, 잡담, 질문, 자가 아닌 다른 물건을 가져오거나 잡아 달라는 말, 뜻이 분명하지 않은 말.
  예: 잡지 마 / 아직 놓지 마 / 자, 시작하자 / 망치 잡아줘 / 자 어디 있어? / 시청해주셔서 감사합니다

로봇이 움직이므로 확실하지 않으면 none을 고른다."""
STATES = {"idle": "아무것도 누르고 있지 않다", "holding": "자를 누르고 있다"}
ANSWERS = ("hold", "release", "cut", "none")


def note(text):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "log.txt"), "a") as g:
        g.write(f"{time.strftime('%m-%d %H:%M:%S')} {' '.join([os.path.basename(sys.argv[0]), *sys.argv[1:]])} | {text}\n")


def mend(text, state):
    """비슷한 소리로 잘못 적힌 말을 고친다.
    "차/짜/좌/쟈 잡아줘" -> "자 잡아줘". 누르고 있을 때 "나조, 나죠, 도와줘"처럼 그 말만 있으면 -> "놔줘"."""
    if state == "holding" and re.fullmatch(r"(?:이제|그만|자)?[\s,.]*(?:놔|나|놓아|노아|놰|뇌|노|도와)\s*(?:줘|조|죠|져|줘요|조요|죠요|주세요)[\s.!?~]*", text):
        return "놔줘"
    return re.sub(r"(?<![가-힣])[차짜좌쟈](?=\s*(?:좀|즘|를|을)?\s*(?:꽉|꼭|잘|단단히)?\s*(?:잡|고정|눌))", "자", text)


def quick(text, state):
    """누가 들어도 뻔한 짧은 말은 인터넷에 묻지 않고 바로 판단한다. 조금이라도 다른 말이면 None(인터넷에 묻는다)."""
    text = mend(text.strip(" ,.!?~"), state).strip(" ,.!?~")
    if state == "holding":
        return "release" if text == "놔줘" else None
    ok = re.fullmatch(r"(?:자|이거|그거|이것)?[\s,]*(?:좀|즘|를|을)?\s*(?:꽉|꼭|잘|단단히)?\s*(?:잡아|고정\s*해|고정\s*시켜|눌러)\s*(?:줘|줘요|주세요)", text)
    return "hold" if ok else None


class Brain:
    """소리 -> 글 -> 뜻"""

    def __init__(self):
        from dotenv import find_dotenv, load_dotenv
        from openai import OpenAI
        load_dotenv(find_dotenv(usecwd=True))          # 저장소 루트의 .env. 먼저 읽은 값이 쓰인다
        load_dotenv(os.path.join(VOICE, ".env"))
        if not os.getenv("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY가 없습니다. .env.example을 .env로 복사해 값을 채우고, 저장소 루트에서 실행하세요.")
        self.client = OpenAI(timeout=8.0, max_retries=1)

    def write(self, audio):
        f = io.BytesIO()
        with wave.open(f, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes(audio.tobytes())
        # 여기에 예시 문장(prompt)을 주면, 잡음만 있어도 그 문장을 들었다고 할 수 있어서 주지 않는다
        r = self.client.audio.transcriptions.create(model="whisper-1", language="ko", file=("say.wav", f.getvalue()))
        return r.text.strip()

    def judge(self, text, state):
        r = self.client.chat.completions.create(
            model="gpt-4o", temperature=0, max_tokens=5,
            messages=[{"role": "system", "content": PROMPT.format(state=STATES[state])}, {"role": "user", "content": text}])
        word = (r.choices[0].message.content or "").strip().strip(".\"'").lower()
        return word if word in ANSWERS else "none"


def beep(*tones):
    try:
        import sounddevice as sd
        t = np.arange(int(0.12 * 44100)) / 44100
        sd.play(np.concatenate([0.3 * np.sin(2 * np.pi * f * t) for f in tones]).astype(np.float32), 44100)
    except Exception:                                  # 스피커가 없어도 글로 보인다
        pass


def chime():
    """시동어를 들었다는 띠링 소리"""
    try:
        import sounddevice as sd
        t = np.arange(int(0.35 * 44100)) / 44100
        late = np.maximum(t - 0.09, 0)
        sound = np.sin(2 * np.pi * 1319 * t) * np.exp(-14 * t) + (t > 0.09) * np.sin(2 * np.pi * 1760 * late) * np.exp(-12 * late)
        sd.play((0.25 * sound).astype(np.float32), 44100)
    except Exception:                                  # 스피커가 없어도 글로 보인다
        pass


class Ears:
    """따로 돌면서 호출어를 기다린다. 알아들은 뜻은 take()로 한 번만 꺼낼 수 있다."""

    def __init__(self, brain):
        self.brain, self.lock = brain, threading.Lock()
        self.state, self.turn, self.got, self.broken = None, 0, None, None
        self.q = queue.Queue()
        self.start_mic()
        threading.Thread(target=self.run, daemon=True).start()

    def start_mic(self):
        sys.path.append(VOICE)
        import sounddevice as sd
        try:
            from audio_device import resolve_input_device
        except ImportError:
            sys.exit(f"{VOICE}에 audio_device.py가 없습니다. GT_VOICE_DIR을 확인하세요.")
        log.info("음성 인식을 켜는 중입니다.")
        self.start_local()
        self.mic = sd.InputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=FRAME, device=resolve_input_device(),
                                  callback=lambda data, *_: self.q.put(data[:, 0].copy()))
        self.mic.start()

    def start_local(self):
        """노트북 안에서 도는 음성 인식기. 이 프로그램이 끝나면 입력이 끊겨 스스로 꺼진다."""
        if not os.path.exists(os.path.join(EARS_ENV, "bin/python")):
            sys.exit(f"{EARS_ENV}에 faster-whisper 가상환경이 없습니다. GT_EARS_ENV를 확인하세요.")
        self.local = subprocess.Popen(["nice", "-n", "5", os.path.join(EARS_ENV, "bin/python"), "-B", os.path.join(HERE, "wake_ear.py"), EARS_ENV],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        ready = self.answer()
        if not ready.startswith("ready"):
            sys.exit("노트북 음성 인식기가 켜지지 않았습니다.")
        if ready.endswith("cpu"):
            log.info("그래픽카드를 쓸 수 없어 CPU로 듣습니다. 반응이 1~2초 늦어집니다.")

    def answer(self):
        line = self.local.stdout.readline()
        if not line:
            raise RuntimeError("노트북 음성 인식기가 꺼졌습니다")
        return json.loads(line)

    def hear(self, audio):
        """소리 -> 글. 노트북 안에서만 한다. 호출어를 찾는 데 쓴다."""
        x = audio.tobytes()
        self.local.stdin.write(struct.pack("<I", len(x)) + x)
        self.local.stdin.flush()
        return self.answer()

    # ---- 본 프로그램에서 부르는 것
    def open(self, state):
        with self.lock:
            self.state, self.got, self.turn = state, None, self.turn + 1

    def close(self):
        """이제부터 듣지 않는다. 판단하던 말도 버린다."""
        self.open(None)

    def take(self):
        if self.broken:
            text, self.broken = self.broken, None
            log.error(f"마이크 듣기가 멈췄습니다({text}). Enter나 Esc로 놓고, 프로그램을 다시 켜 주세요.")
            note(f"마이크 오류: {text}")
        with self.lock:
            got, self.got = self.got, None
        return got

    def understand(self, text, state):
        """글 -> 뜻. 안 되면 none"""
        try:
            word = self.brain.judge(mend(text, state), state)
        except Exception as e:
            log.info(f"  뜻을 판단하지 못했습니다({type(e).__name__}). 인터넷을 확인하세요.")
            word = "none"
        note(f"들은 말: {text} -> {word} ({state})")
        return word

    # ---- 따로 도는 부분
    def run(self):
        try:
            self.listen()
        except Exception as e:
            self.broken = repr(e)

    def listen(self):
        level, was = collections.deque(maxlen=60), 0       # 최근 5초의 소리 크기
        before, talk, quiet = collections.deque(maxlen=5), [], 0
        while True:
            while self.q.qsize() * FRAME / RATE > LATE:    # 처리가 밀렸으면 오래된 소리는 버리고 따라잡는다
                self.q.get()
            x = self.q.get(timeout=5)
            with self.lock:
                state, turn = self.state, self.turn
            if was != turn:                                # 막 듣기 시작했거나 그만 듣는다. 그 전의 소리는 버린다
                was, talk = turn, []
                before.clear()
            if state is None:
                continue
            level.append(self.loud(x))
            noise = float(np.percentile(level, 20))
            loud = level[-1] > max(2.5 * noise, 60)
            if not talk and not loud:
                before.append(x)
                continue
            talk, quiet = (talk or list(before)) + [x], 0 if loud else quiet + 1
            step = FRAME / RATE
            if quiet * step < PAUSE and len(talk) * step < LONGEST + 2:
                continue
            audio, spoken = np.concatenate(talk), (len(talk) - quiet - len(before)) * step
            talk, quiet = [], 0
            before.clear()
            if spoken < SHORTEST:
                continue
            t0 = time.time()
            called = WAKE.search(self.hear(audio))
            self.took = f"호출어 {time.time() - t0:.1f}초"
            if not called:
                continue
            if len(re.findall(r"[가-힣]", called.string[called.end():])) >= 2:   # 부르면서 할 말까지 했다
                beep(880)
                self.think(audio, state, turn)
                continue
            beep(880)
            log.info("  네, 말씀하세요.")
            for _ in range(3):
                audio = self.record(noise)
                if audio is None:
                    log.info("  말소리를 듣지 못했습니다. 다시 불러 주세요.")
                    beep(300)
                elif self.think(audio, state, turn) == "again":
                    continue                               # 늦게 반응해서 또 부른 것이다. 이어서 할 말을 듣는다
                break

    @staticmethod
    def loud(x):
        return float(np.sqrt(np.mean(x.astype(float) ** 2)))

    def record(self, noise):
        """말이 끝날 때까지 녹음한다. 말이 없으면 None"""
        step, out, spoke, last = FRAME / RATE, [], 0, 0.0
        while len(out) * step < LONGEST:
            x = self.q.get(timeout=5)
            out.append(x)
            now = len(out) * step
            if self.loud(x) > max(2.5 * noise, 60):
                spoke, last = spoke + 1, now
            if spoke >= 4 and now - last > QUIET:          # 삐 소리(0.12초)만으로는 4조각이 되지 않는다
                break
            if spoke < 4 and now > PATIENCE:
                return None
        return np.concatenate(out) if spoke >= 4 else None

    def think(self, audio, state, turn):
        t0 = time.time()
        near = WAKE.sub("", self.hear(audio)).strip()      # 먼저 노트북 안에서 들어 본다
        word = quick(near, state)
        if word:
            note(f"들은 말: {near} -> {word} ({state}, 노트북 안에서 {time.time() - t0:.1f}초)")
            with self.lock:
                if turn == self.turn:
                    self.got = (word, near)
            return
        try:
            text = self.brain.write(audio)
        except Exception as e:
            log.info(f"  말을 글로 바꾸지 못했습니다({type(e).__name__}). 인터넷을 확인하세요.")
            note(f"음성 인식 오류: {type(e).__name__}")
            return beep(300)
        text = WAKE.sub("", text).strip(" ,.!?")           # "하이 가제툴"은 떼고 판단한다
        if not text:
            log.info("  네, 듣고 있습니다. 말씀하세요.")
            return "again"
        t1 = time.time()
        word = self.understand(text, state)
        note(f"걸린 시간: {self.took}, 글로 {t1 - t0:.1f}초, 판단 {time.time() - t1:.1f}초")
        with self.lock:
            if turn != self.turn:                          # 그사이 상태가 바뀌었으면 옛날 말이다
                return
            self.got = (word, text)


def typed():
    """기다리는 중에 터미널에 친 한 줄. 없으면 None"""
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        return line.strip() if line else "q"
    return None


READY = '기다리는 중입니다. "하이 가제툴"이라고 부르고 삐 소리 뒤에 말하세요. (글로 쳐도 됩니다. 끝내기 = q): '
ANSWER = {"release": "지금은 누르고 있는 자가 없습니다.",
          "cut": "칼로 자르는 것은 아직 도와드릴 수 없습니다. 자가 밀리면 다칠 수 있습니다.",
          "none": "자를 고정하라는 말로 알아듣지 못해 움직이지 않습니다."}


def wait_hold(ears, idle):
    """자를 고정하라고 할 때까지 기다린다. 끝내라고 하면 False. idle은 기다리는 동안 계속 부르는 함수."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)       # 팔이 움직이는 동안 친 글은 버린다
    ears.open("idle")
    log.info(READY)
    try:
        while True:
            idle()
            line, got = typed(), ears.take()
            if line in ("q", "Q", "ㅂ"):
                return False
            if line:
                got = (ears.understand(line, "idle"), line)
            if not got:
                continue
            word, text = got
            log.info(f'  들은 말: "{text}"')
            if word == "hold":
                log.info("  -> 자를 고정하겠습니다.")
                beep(880, 1175)
                return True
            log.info(f"  -> {ANSWER[word]}")
            beep(300)
            log.info(READY)
    finally:
        ears.close()


def test():
    """로봇 없이 말만 시험한다. 고정과 놓기를 번갈아 해 볼 수 있다."""
    ears = Ears(Brain())
    log.info("말 알아듣기 시험입니다. 로봇은 움직이지 않습니다.")
    while wait_hold(ears, lambda: time.sleep(0.05)):
        ears.open("holding")
        log.info('[시험] 누르고 있다고 치겠습니다. "하이 가제툴, 놔줘"처럼 말하거나 Enter: ')
        while True:
            time.sleep(0.05)
            if typed() is not None:
                break
            got = ears.take()
            if got:
                log.info(f'  들은 말: "{got[1]}" -> {"놓겠습니다." if got[0] == "release" else "계속 누르고 있겠습니다."}')
                beep(*((1175, 880) if got[0] == "release" else (300,)))
                if got[0] == "release":
                    break
        ears.close()
        log.info("[시험] 놓았다고 치겠습니다.")


def cli():
    try:
        test()
    except KeyboardInterrupt:
        log.info("끝냅니다.")


if __name__ == "__main__":
    cli()
