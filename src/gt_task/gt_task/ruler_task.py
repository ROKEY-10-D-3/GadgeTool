#!/usr/bin/env python3
"""
말로 시켜서 자를 고정하고 놓는다. 듣는 것은 gt_voice의 listen, 움직이는 것은 gt_control이 한다.
명령은 voice_command 토픽으로 받는다. 다른 터미널에서 ros2 run gt_voice listen을 먼저 켠다.

  ros2 run gt_task ruler_task run      y를 한 번 누르면 그 뒤로는 말로 움직인다. (10N)
  ros2 run gt_task ruler_task run 15   누르는 힘을 바꾼다(5~15N).

누르고 있을 때 Enter나 Esc는 "놔줘"와 같다.
이동 중에도 멈춤과 취소를 받는다. 누르는 중 취소는 놓기와 같다. 급하면 비상정지 버튼.
"""
import sys
import termios
import threading
import time

import cv2
from rclpy.logging import get_logger

from gt_control.ruler import ruler_hold as rl, ruler_hover as rh
from gt_interfaces.msg import VoiceCommand
from gt_voice.command import parse
from gt_voice.ruler_voice import COUNT, beep, typed

# ---------------------------------------------------------------- 말 받기
# voice_command 토픽에서 자 고정, 놓기, 멈춤과 취소를 받는다. 마이크는 gt_voice의 listen만 듣는다.
log = get_logger("ruler_task")
SETTLE = 3.0                  # 기다리기 시작하고 이 시간(초) 안에 온 hold는 팔이 움직일 때 한 말일 수 있어 버린다
READY = '기다리는 중입니다. 부른 뒤 "자 좀 잡아줘"라고 하세요. (글로 쳐도 됩니다. 끝내기 = q): '


class TopicEars:
    """팔이 움직이는 동안에도 멈춤과 취소는 받는다."""

    def __init__(self, node, clock=time.monotonic):
        self.node, self.clock, self.lock = node, clock, threading.Lock()
        self.state, self.since, self.got = None, 0.0, None
        self.stopped = False
        self.sub = node.create_subscription(VoiceCommand, "voice_command", self.put, 10)

    def put(self, m):
        action = m.action
        if action not in ("hold", "release", "stop", "cancel"):
            return
        with self.lock:
            if self.state == "holding" and action == "cancel":
                action = "release"
            if action in ("stop", "cancel") and self.state != "idle":
                self.stopped = True                        # close나 open("holding")에서도 지우지 않는다
                if self.got == "hold":
                    self.got = None
                return
            early = self.state == "idle" and action == "hold" and self.clock() - self.since < SETTLE
            if self.state is None or early:
                log.info(f"  지금은 받을 수 없어 {action} 명령을 버렸습니다.")
            elif self.got != "release":                    # 놓으라는 말이 뒤에 온 말에 묻히지 않게 한다
                self.got = action

    def open(self, state):
        with self.lock:
            if state == "idle":
                self.stopped = False
            self.state, self.since, self.got = state, self.clock(), None

    def close(self):
        self.open(None)

    def take(self, written=None):
        with self.lock:
            got, self.got = self.got, None
            if written and got not in ("release", "stop", "cancel"):
                got = written
            if got == "hold" and self.state == "idle":
                self.state = None                         # 이때부터 온 멈춤은 출발 전에 확인한다
        return got

    def releasing(self):
        with self.lock:
            return self.state == "holding" and self.got == "release"

    def alone(self):
        """음성 노드가 꺼져 있는지"""
        return self.node.count_publishers("voice_command") == 0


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
            line = typed()
            if line in ("q", "Q", "ㅂ"):
                return False
            got = ears.take((parse(line, {}).action or "none") if line else None)
            if got == "hold":
                log.info("  -> 자를 고정하겠습니다.")
                beep(880, 1175)
                return True
            if got:
                log.info("  -> " + ("지금은 누르고 있는 자가 없습니다." if got == "release" else "자를 고정하라는 말이 아니어서 움직이지 않습니다."))
                beep(300)
    finally:
        ears.close()


# ---------------------------------------------------------------- 자 고정과 놓기
def run():
    rl.set_force(sys.argv[2:])
    rh.WAIT = 25.0                                         # 말로 시켰는데 자가 안 보이면 1분이나 기다리지 않는다

    class Release(Exception):
        pass

    class Voice(rl.Hold):
        TELL = '선을 그으세요.\n다 그었으면 손을 빼고 부른 뒤 "놔줘" (또는 Enter): '
        moved = False

        def check_stop(self):
            if self.ears.stopped:
                raise rh.Stop("멈춤 명령을 받았습니다.")

        def show(self, note):
            self.check_stop()
            super().show(note)
            self.check_stop()

        def open_fingers(self):
            self.check_stop()
            return super().open_fingers()

        def move(self, *a, **k):
            self.check_stop()
            self.moved = True
            return super().move(*a, **k)

        def rise(self):
            if not self.ears.stopped:                       # hold가 예외 뒤에 시도하는 상승도 막는다
                super().rise()

        def look(self, note):
            super().look(note)
            self.check_stop()                              # 부모는 show의 Stop을 놓기로 본다

        def press(self, still):
            self.ears.open("holding")
            try:
                self.check_stop()
                seen = super().press(still)
            except Release:
                seen = []
            finally:
                self.ears.close()
            self.check_stop()
            return seen

        def let_go(self):
            got = self.ears.take()
            if got:
                out = got == "release"
                log.info(f'  받은 명령: {got} -> {"놓겠습니다." if out else "계속 누르고 있겠습니다."}')
                beep(*((1175, 880) if out else (300,)))
                if out:
                    return True
            return super().let_go()

        def once(self):
            """한 번 고정했다가 놓고 처음 위치로 돌아온다."""
            self.moved = False
            self.check_stop()
            self.make_plan()
            self.check_stop()
            log.info(f"{COUNT}초 뒤 움직입니다. 손을 치워 주세요. (취소 = 영상 창에서 Esc)")
            for _ in range(COUNT):
                beep(660)
                t0 = time.time()
                while time.time() - t0 < 1:
                    self.show("STARTING SOON")
            self.check_stop()
            self.go()
            self.check_stop()
            self.clear()
            self.check_stop()
            self.hold()
            self.move(self.above, "GOING UP")
            self.move(self.start, "GOING BACK")
            log.info("처음 위치로 돌아왔습니다.")

    h = Voice()
    try:
        h.ears = TopicEars(h.ros.node)
        call = h.robot.call

        def checked_call(name, *args, **kwargs):
            if name == "motion/move_line":                 # 내려가기와 누르는 힘 조절은 move를 거치지 않는다
                if h.ears.releasing():                     # 힘을 잰 뒤 놓으라고 했으면 더 누르지 않는다
                    raise Release
                h.check_stop()
            return call(name, *args, **kwargs)

        h.robot.call = checked_call
        cv2.namedWindow(rh.WINDOW)
        log.info(f"말로 시키면 로봇이 {rl.PRESS:.0f}N으로 자를 누릅니다. {rl.rt.TOO_MUCH:.0f}N을 넘으면 올라옵니다.")
        log.info("y를 누르면, 그 뒤로는 다시 묻지 않고 말만으로 로봇이 움직입니다.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
            return log.info("움직이지 않고 끝냅니다.")

        def idle():                                        # 기다리는 동안 화면은 1초에 10번이면 충분하다
            h.show("SAY HI GADGETOOL")
            time.sleep(0.08)

        while wait_hold(h.ears, idle):
            try:
                h.once()
            except rh.Stop as e:
                if h.moved:                                # 팔이 가다가 멈췄으면 이어서 하지 않고 끝낸다
                    raise
                log.info(f"움직이지 않았습니다: {e}")
                rh.note(f"움직이지 않음: {e}")
                beep(300)
        log.info("끝냅니다.")
    finally:
        h.close()


def cli():
    if sys.argv[1:2] != ["run"]:
        return print(__doc__)
    rh.start(run)


if __name__ == "__main__":
    cli()
