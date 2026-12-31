"""터미널 맨 아랫줄에 마이크 상태와 소리 크기를 계속 보인다. 로그와 치는 글은 그 위에서 흐른다."""
import os
import sys
import threading
import time

QUIET = 1.5                   # 이만큼(초) 소리가 안 들어오면 마이크가 끊긴 것으로 본다
WIDTH = 16


class MicBar:
    def __init__(self, out=sys.stdout):
        self.out, self.on = out, out.isatty()
        self.state, self.level, self.gate, self.last = "켜는 중", 0.0, 1.0, ""
        self.at = self.sound_at = time.monotonic()
        self.size, self.ending = None, threading.Event()
        if self.on:
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()

    def event(self, kind, value=None):
        now = time.monotonic()
        if kind == "level":
            self.at, (self.level, self.gate) = now, value
            if self.level > 0:
                self.sound_at = now
            return
        if kind == "waiting":
            self.state, self.phrase = "대기", value
        elif kind in ("listening", "transcribing", "no_mic"):
            self.state = kind
        elif kind == "text":
            self.last = f"들은 말: {value}"
        elif kind == "ask":
            self.last = f"다시 말해 주세요: {value}"
        elif kind == "no_speech":
            self.last = "말이 안 들렸어요"
        elif kind == "error":
            self.last = str(value)
        if kind in ("waiting", "listening"):
            self.at = self.sound_at = now

    def text(self):
        """(색, 글)"""
        now = time.monotonic()
        if self.state == "no_mic":
            return 41, "✕ 마이크를 못 열었습니다. 글로만 됩니다"
        if self.state == "켜는 중":
            return 100, "… 마이크 켜는 중"
        if self.state == "transcribing":
            return 44, "… 알아듣는 중. 잠깐 기다리세요"
        if now - min(self.at, self.sound_at) > QUIET:
            return 41, "✕ 마이크에서 소리가 안 들어옵니다"
        fill = min(WIDTH, int(WIDTH * self.level / max(3 * self.gate, 1)))
        bar = "█" * fill + "·" * (WIDTH - fill)
        if self.state == "listening":
            return 42, f"● 지금 말하세요 [{bar}]"
        call = f'"{self.phrase}"라고 부르거나 Enter' if self.phrase else "Enter를 누르고 말하세요"
        return 100, f"○ 마이크 켜짐 [{bar}] {call}" + (f" | {self.last}" if self.last else "")

    def draw(self):
        cols, rows = os.get_terminal_size(self.out.fileno())
        head = ""
        if (cols, rows) != self.size:                      # 맨 아랫줄을 빼고 흐르게 한다
            head = f"\n\0337\033[1;{rows - 1}r\0338\033[1A" if self.size is None else f"\0337\033[1;{rows - 1}r\0338"
            self.size = (cols, rows)
        color, text = self.text()
        room, shown = cols - 2, ""
        for c in text.replace("\n", " "):
            room -= 2 if ord(c) >= 0x1100 and c not in "█·○●✕…" else 1
            if room < 0:
                break
            shown += c
        self.out.write(f"{head}\0337\033[{rows};1H\033[{color};97m {shown}\033[K\033[0m\0338")
        self.out.flush()

    def run(self):
        while not self.ending.wait(0.15):
            try:
                self.draw()
            except OSError:
                return

    def close(self):
        if self.on:
            self.ending.set()
            self.thread.join(1.0)
            if self.size:
                self.out.write(f"\0337\033[r\033[{self.size[1]};1H\033[K\0338")
                self.out.flush()
