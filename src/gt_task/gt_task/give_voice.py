"""마이크로 들은 말을 give_task에 보낸다. 듣기와 뜻풀이는 gt_voice의 listen이 하고, listen이 모르는 '정리해', '망치 걸어줘', '걸이대 확인해 봐'만 여기서 보탠다.

로봇에 연결하지 않는다. OPENAI_API_KEY와 NEO4J_PASSWORD가 필요하다. listen이나 화면과 함께 켜지 않는다(마이크를 같이 듣는다).
"""
import os
import re
import sys
import threading
import time

import rclpy

from gt_control.common.robot import Stop
from gt_interfaces.msg import VoiceCommand
from gt_task.give_task import Refused, heard
from gt_voice.command import NO
from gt_voice.listen_node import WAKE, ListenNode
from gt_voice.say import Speaker, reply

# ---------------------------------------------------------------- 마이크 상태 줄
# 터미널 맨 아랫줄에 마이크 상태와 소리 크기를 계속 보인다. 로그와 치는 글은 그 위에서 흐른다.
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


# ---------------------------------------------------------------- give_voice
WAIT = 20.0                   # 걸라고 한 뒤 이만큼(초)은 "아니"와 "아니, 5번에 걸어"를 그 공구 이야기로 듣는다


class GiveVoice(ListenNode):
    last = (0.0, "")          # (언제까지, 방금 걸라고 한 공구)

    def __init__(self):
        self.bar, self.speaker = MicBar(), Speaker()
        super().__init__(on_event=self.event)

    def watch(self, message):
        super().watch(message)
        kind, text, _ = self._doing
        if message.data.startswith("[tool_task] "):
            self.speaker.task(kind, text)

    def event(self, kind, value=None):
        """걸라는 말이면 바로 보내고 True. 나머지는 listen이 원래대로 처리한다."""
        self.bar.event(kind, value)
        say = self.speaker.say
        self.speaker.hear(kind)
        if kind in ("ask", "error"):
            say(value)
        elif kind == "command":
            say(reply(*value))
        if kind != "text" or not value:
            return None
        text = WAKE.sub("", value).strip()
        until, recent = getattr(self, "last", (0.0, ""))
        fresh = time.monotonic() < until
        self.last = 0.0, ""                                      # 다른 말이 끼어들면 잊는다
        if fresh and not getattr(self, "_dialog", None) and re.sub(r"[\W_]", "", text) in NO:
            self._publisher.publish(VoiceCommand(action="cancel", tool=""))
            self.get_logger().info("명령 발행: action=cancel")
            return True
        try:
            words = []
            said = heard(text, recent if fresh else "", words.append)
        except Refused as why:
            self.get_logger().warning(str(why))
            say(str(why))
            return True
        except Stop:
            return None
        if said.action not in ("tidy", "return", "check"):
            return None
        self.last = time.monotonic() + WAIT, said.tool
        self._publisher.publish(said)
        say(words[0] if words else reply(said.action))
        self.get_logger().info(f"명령 발행: action={said.action}, tool={said.tool or ('걸이판' if said.action == 'check' else '전부')}")
        return True


def cli():
    rclpy.init()
    node = None
    try:
        node = GiveVoice()
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.bar.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    cli()
