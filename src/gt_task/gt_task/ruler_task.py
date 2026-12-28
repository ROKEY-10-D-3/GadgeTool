#!/usr/bin/env python3
"""
말로 시켜서 자를 고정하고 놓는다. 듣는 것은 gt_voice의 listen, 움직이는 것은 gt_control이 한다.
명령은 voice_command 토픽의 hold와 release로 받는다. 다른 터미널에서 ros2 run gt_voice listen을 먼저 켠다.

  ros2 run gt_task ruler_task run      비상정지 버튼을 잡고 사람이 실행한다. y를 한 번 누르면 그 뒤로는 말로 움직인다. (10N)
  ros2 run gt_task ruler_task run 15   누르는 힘을 바꾼다(5~15N).

누르고 있을 때 Enter나 Esc는 "놔줘"와 같다.
팔이 움직이는 동안에는 말을 듣지 않는다. 그때 멈추려면 영상 창에서 Esc, 급하면 비상정지 버튼.
"""
import sys
import time

import cv2
from rclpy.logging import get_logger

from gt_control import ruler_hold as rl
from gt_control import ruler_hover as rh
from gt_task.voice_ears import TopicEars, wait_hold
from gt_voice.ruler_voice import COUNT, beep

log = get_logger("ruler_task")


def run():
    rl.set_force(sys.argv[2:])
    rh.WAIT = 25.0                                         # 말로 시켰는데 자가 안 보이면 1분이나 기다리지 않는다

    class Voice(rl.Hold):
        TELL = '선을 그으세요.\n다 그었으면 손을 빼고 부른 뒤 "놔줘" (또는 Enter): '
        moved = False

        def move(self, *a, **k):
            self.moved = True
            return super().move(*a, **k)

        def press(self, still):
            self.ears.open("holding")
            try:
                return super().press(still)
            finally:
                self.ears.close()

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
            self.make_plan()
            log.info(f"{COUNT}초 뒤 움직입니다. 손을 치워 주세요. (취소 = 영상 창에서 Esc)")
            for _ in range(COUNT):
                beep(660)
                t0 = time.time()
                while time.time() - t0 < 1:
                    self.show("STARTING SOON")
            self.go()
            self.clear()
            self.hold()
            self.move(self.above, "GOING UP")
            self.move(self.start, "GOING BACK")
            log.info("처음 위치로 돌아왔습니다.")

    h = Voice()
    try:
        h.ears = TopicEars(h.ros.node)
        cv2.namedWindow(rh.WINDOW)
        log.info(f"말로 시키면 로봇이 {rl.PRESS:.0f}N으로 자를 누릅니다. {rl.rt.TOO_MUCH:.0f}N을 넘으면 올라옵니다.")
        log.info("y를 누르면, 그 뒤로는 다시 묻지 않고 말만으로 로봇이 움직입니다. 비상정지 버튼을 늘 손 닿는 곳에 두세요.")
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
