"""voice_command 토픽에서 자 고정(hold)과 놓기(release)를 받는다. 마이크는 gt_voice의 listen만 듣는다."""
import select
import sys
import termios
import threading
import time

from rclpy.logging import get_logger

from gt_interfaces.msg import VoiceCommand
from gt_voice.command import parse
from gt_voice.ruler_voice import beep

log = get_logger("ruler_task")
SETTLE = 3.0                  # 기다리기 시작하고 이 시간(초) 안에 온 hold는 팔이 움직일 때 한 말일 수 있어 버린다
READY = '기다리는 중입니다. 부른 뒤 "자 좀 잡아줘"라고 하세요. (글로 쳐도 됩니다. 끝내기 = q): '


class TopicEars:
    """open("idle")이나 open("holding")으로 연 동안에만 받는다. 팔이 움직이는 동안 온 명령은 버린다."""

    def __init__(self, node, clock=time.monotonic):
        self.node, self.clock, self.lock = node, clock, threading.Lock()
        self.state, self.since, self.got = None, 0.0, None
        self.sub = node.create_subscription(VoiceCommand, "voice_command", self.put, 10)

    def put(self, m):
        if m.action not in ("hold", "release"):            # deliver 등은 다른 노드의 일이다
            return
        with self.lock:
            early = self.state == "idle" and m.action == "hold" and self.clock() - self.since < SETTLE
            if self.state is None or early:
                log.info(f"  지금은 받을 수 없어 {m.action} 명령을 버렸습니다.")
            elif self.got != "release":                    # 놓으라는 말이 뒤에 온 말에 묻히지 않게 한다
                self.got = m.action

    def open(self, state):
        with self.lock:
            self.state, self.since, self.got = state, self.clock(), None

    def close(self):
        self.open(None)

    def take(self):
        with self.lock:
            got, self.got = self.got, None
        return got

    def alone(self):
        """음성 노드가 꺼져 있는지"""
        return self.node.count_publishers("voice_command") == 0


def typed():
    """기다리는 중에 터미널에 친 한 줄. 없으면 None"""
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        return line.strip() if line else "q"
    return None


def wait_hold(ears, idle):
    """자를 고정하라고 할 때까지 기다린다. 끝내라고 하면 False. idle은 기다리는 동안 계속 부르는 함수."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)       # 팔이 움직이는 동안 친 글은 버린다
    if ears.alone():
        log.warning("음성 노드가 보이지 않습니다. 다른 터미널에서 ros2 run gt_voice listen을 켜세요.")
    ears.open("idle")
    log.info(READY)
    try:
        while True:
            idle()
            line, got = typed(), ears.take()
            if line in ("q", "Q", "ㅂ"):
                return False
            if line:
                got = parse(line, {}).action or "none"
            if got == "hold":
                log.info("  -> 자를 고정하겠습니다.")
                beep(880, 1175)
                return True
            if got:
                log.info("  -> " + ("지금은 누르고 있는 자가 없습니다." if got == "release" else "자를 고정하라는 말이 아니어서 움직이지 않습니다."))
                beep(300)
    finally:
        ears.close()
