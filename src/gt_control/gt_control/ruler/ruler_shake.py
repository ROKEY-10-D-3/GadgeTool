#!/usr/bin/env python3
"""
자를 누른 채 사람이 자와 종이를 밀어 보고, 옆으로 얼마나 버티는지 잰다.

  ros2 run gt_control ruler_shake run      자를 누르고 흔들림을 시험한다. (10N)
  ros2 run gt_control ruler_shake run 15   15N으로 누른다.

세 가지를 차례로 한다. 하나가 끝날 때마다 터미널에서 Enter. 마지막 Enter에 놓고 처음 위치로 돌아간다.
누르는 힘과 옆 힘을 합쳐 (누르는 힘 + 5N)을 넘으면 바로 올라온다. 사진은 shake_날짜_시간/, 힘은 hold_날짜_시간.csv에 남는다.
끝난 뒤 ros2 run gt_control shake_report 로 얼마나 밀렸는지 본다.
"""
import os
import time

import cv2
import numpy as np

from gt_control.ruler import ruler_hold as rl
from gt_control.ruler import ruler_hover as rh
from gt_control.ruler.ruler_hover import log

STAGES = (("자 길게", "자 끝을 잡고 자의 긴 방향으로"), ("자 옆으로", "자 끝을 잡고 자의 폭 방향으로"),
          ("종이", "자는 놓고 종이만 잡고 아무 방향으로"))


class Shake(rl.Hold):
    def guide(self):
        return f"\n[{self.n + 1}/{len(STAGES)}] {STAGES[self.n][1]} 천천히 점점 세게 밀어 보세요. 밀리면 멈추고 손을 뗀 뒤 Enter: "

    @property
    def TELL(self):
        self.n, self.ready = getattr(self, "n", 0), True
        self.step = STAGES[self.n][0]
        return self.guide()

    def hold(self):
        self.n, self.ready, self.shot, self.best = 0, False, 0.0, np.zeros(2)
        self.dir = os.path.join(rh.HERE, time.strftime("shake_%m%d_%H%M%S"))
        os.makedirs(self.dir)
        super().hold()

    def force(self):
        f, z = super().force()
        if getattr(self, "ready", False):
            a, d = np.radians(self.angle), (f - self.still)[:2]
            self.best = np.maximum(self.best, np.abs([d @ [np.cos(a), np.sin(a)], d @ [-np.sin(a), np.cos(a)]]))
        return f, z

    def show(self, note):
        super().show(note)
        if getattr(self, "ready", False) and time.time() - self.shot > 0.1:
            self.shot = time.time()
            cv2.imwrite(f"{self.dir}/{self.shot - self.t0:07.2f}.jpg", self.ros.frame()[1])

    def let_go(self):
        if not super().let_go() or not getattr(self, "ready", False):
            return False
        said = f"{STAGES[self.n][0]}: 가장 큰 옆 힘은 자의 긴 방향 {self.best[0]:.1f}N, 폭 방향 {self.best[1]:.1f}N"
        log.info("  " + said)
        rh.note(said)
        self.n, self.best = self.n + 1, np.zeros(2)
        if self.n == len(STAGES):
            self.ready = False
            return True
        self.step = STAGES[self.n][0]
        log.info(self.guide())
        return False


def cli():
    rh.start(lambda: rl.main(Shake, __doc__))


if __name__ == "__main__":
    cli()
