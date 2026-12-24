#!/usr/bin/env python3
"""
자 위 10cm에서 천천히 내려가, 자에 닿으면 바로 멈추고 다시 올라온다. 아직 힘을 줘서 누르지는 않는다.

  ros2 run gt_control ruler_touch check    계산만 한다. 로봇을 움직이지 않는다.
  ros2 run gt_control ruler_touch run      비상정지 버튼을 잡고 사람이 실행한다.

힘이 5N을 넘으면 바로 올라와 처음 위치로 돌아간다. 영상 창에서 Esc 또는 터미널에서 Ctrl+C = 그 자리에서 정지.
잰 값은 기록 폴더의 touch_날짜_시간.csv 와 log.txt에 남는다.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np

from gt_control import ruler_hover as rh
from gt_control.ruler_hover import HERE, follow_line, log, Stop

NEAR = 15.0                   # 여기(닿을 높이보다 이만큼 위)까지는 조금 빠르게
CLOSE = 4.0                   # 여기부터는 아주 천천히
FAST, SLOW, CREEP = 20.0, 3.0, 1.0   # mm/초. 힘 센서 값이 1초에 9번쯤만 바뀌어서, 3mm/초로 닿으면 멈추기 전에 5N을 넘는다
BELOW = 5.0                   # 계산한 높이보다 이만큼 더 내려가도 안 닿으면 포기하고 올라간다
TOUCH = 2.0                   # 위아래 힘이 이만큼(N) 변하면 닿았다고 본다. 센서가 많이 흔들리면 더 크게 잡는다
TOUCH_MAX = 4.0               # 흔들림 때문에 이보다 크게 잡아야 하면 하지 않는다
TOO_MUCH = 5.0                # 내려가거나 닿아 있을 때 힘이 이만큼(N) 넘게 변하면 바로 올라와 처음 위치로 돌아간다
HOLD = 2.0                    # 닿은 채로 기다리는 시간(초)


class TooMuch(Exception):
    """힘이 TOO_MUCH를 넘음"""


class Touch(rh.Hover):
    def make_plan(self):
        super().make_plan()
        self.floor = self.table_z - rh.TIP + self.tip(rh.OPEN)      # 벌린 손끝이 책상에 닿을 TCP 높이
        low = [*self.goal[:2], self.floor - BELOW, *self.goal[3:]]
        q = follow_line(self.start, self.above, self.q0)[-1]
        path = follow_line(self.above, low, q)
        if path is None or np.abs(np.sin(np.radians(path[:, 4]))).min() < 0.3 or \
                not 25 < np.abs(path[:, 2]).min() <= np.abs(path[:, 2]).max() < 140 or \
                (np.abs(path - self.q0).max(0) > rh.MAX_JOINT).any():
            raise Stop("자에 닿는 높이까지 팔이 안전하게 내려갈 수 없습니다. 자의 위치를 바꿔 주세요.")
        log.info(f"  4. {rh.HOVER - NEAR:.0f}mm를 초당 {FAST / 10:.0f}cm로, 그다음은 초당 {SLOW:.0f}mm, 마지막 {CLOSE:.0f}mm부터는 초당 {CREEP:.0f}mm로 내려갑니다.")
        log.info(f"  5. 닿으면 멈춥니다. TCP z {self.floor - BELOW:.1f}mm 아래로는 가지 않습니다.")

    def force(self):
        """[힘 x y z(N, 로봇 받침대 기준), 회전력 3개]. 읽을 때마다 기록한다."""
        f = np.array(self.robot.call("aux_control/get_tool_force", ref=0).tool_force[:6], float)
        z = self.robot.posx()[2]
        self.rows.append([round(time.time() - self.t0, 3), self.step, round(z, 2), *f.round(2)])
        return f, z

    def guard(self, f, base):
        push = float(np.linalg.norm(f[:3] - base[:3]))
        if push > TOO_MUCH:
            raise TooMuch(f"힘이 {push:.1f}N 걸려 바로 올라왔습니다 (TCP z {self.robot.posx()[2]:.1f}mm, 단계: {self.step})")

    def rest(self, seconds, note, base=None):
        """가만히 있으면서 힘을 잰다. base를 주면 거기서 TOO_MUCH 넘게 변하는지 본다."""
        out, end = [], time.time() + seconds
        while time.time() < end or len(out) < 10:
            self.show(note)
            out.append(self.force()[0])
            if base is not None:
                self.guard(out[-1], base)
        return np.array(out)

    def lower(self, z, speed, touch=None, rebase=3.0):
        """수직으로 z까지 내려간다. touch(N)를 주면 닿는 순간 멈추고 True, 끝까지 안 닿으면 False."""
        self.state()
        base = self.rest(1.0, "MEASURING FORCE").mean(0)
        top = self.robot.posx()[2]
        first, free = base.copy(), []
        t0, limit = time.time(), (top - z) / speed * 1.5 + 5
        try:
            self.robot.call("motion/move_line", pos=[*map(float, self.goal[:2]), float(z), *map(float, self.goal[3:])],
                            vel=[speed, 5.0], acc=[speed * 2, 10.0], time=0.0, radius=0.0, ref=0, mode=0,
                            blend_type=0, sync_type=1)
            while True:
                self.show("LOWERING")
                self.state()
                f, now = self.force()
                self.guard(f, base if free else first)     # 움직일 때 생기는 치우침(약 1N)은 누르는 힘이 아니다
                if touch:
                    if 0.3 < top - now < rebase:            # 움직이기 시작하면 센서 값이 조금 달라져 다시 기준을 잡는다
                        free.append(f)
                        base = np.mean(free, 0)
                    push = abs(f[2] - base[2])
                    if push > touch and top - now > 0.3:
                        self.robot.stop()
                        return True
                if abs(now - z) < 0.3 and not self.robot.busy():
                    return False
                if time.time() - t0 > limit:
                    raise Stop("내려가는 데 예상보다 오래 걸립니다.")
        except BaseException:
            self.robot.stop()
            raise

    def touch(self):
        self.rows, self.t0, self.step = [], time.time(), "위에서"
        name = os.path.join(HERE, time.strftime("touch_%m%d_%H%M%S.csv"))
        floor = self.table_z - rh.TIP + self.tip(self.gripper.width())
        try:
            self.step = "빠르게"
            self.lower(floor + NEAR, FAST)
            self.step = "기준"
            still = self.rest(1.5, "MEASURING FORCE")
            shake = float(still[:, 2].std())
            limit = max(TOUCH, 5 * shake)
            log.info(f"가만히 있을 때 힘 센서의 흔들림 {shake:.2f}N, 닿았다고 볼 힘 {limit:.1f}N")
            if limit > TOUCH_MAX:
                raise Stop("힘 센서가 너무 많이 흔들려 닿는 것을 알아챌 수 없습니다.")
            self.step = "천천히"
            hit = self.lower(floor + CLOSE, SLOW, limit)      # 여기서 닿으면 생각보다 높은 것이다
            if not hit:
                self.step = "아주 천천히"
                hit = self.lower(floor - BELOW, CREEP, limit, rebase=1.5)
            self.step = "닿음" if hit else "안 닿음"
            f = self.rest(HOLD, "TOUCHING" if hit else "NO TOUCH", still.mean(0)).mean(0) - still.mean(0)
            z = self.robot.posx()[2]
            said = (f"닿은 높이 TCP z {z:.1f}mm (계산보다 {z - floor:+.1f}mm), 위아래 힘 {f[2]:+.1f}N, 옆 힘 {np.hypot(f[0], f[1]):.1f}N, "
                    f"회전력 {np.round(f[3:], 2).tolist()}, 흔들림 {shake:.2f}N") if hit else \
                f"닿지 않음: 계산한 높이보다 {BELOW:.0f}mm 아래까지 내려감"
            log.info(said)
            rh.note(said)
        except TooMuch as e:
            hit = None
            log.info(f"{e}")
            rh.note(str(e))
        finally:
            with open(name, "w", newline="") as g:
                w = csv.writer(g)
                w.writerow(["초", "단계", "z", "Fx", "Fy", "Fz", "Mx", "My", "Mz"])
                w.writerows(self.rows)
        while self.robot.busy():                       # 정지 명령을 보낸 직후라면 다 멈출 때까지
            self.show("WAIT")
        self.move(self.goal, "GOING UP")
        return hit is not None


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("check", "run"):
        return print(__doc__)
    h = Touch()
    try:
        cv2.namedWindow(rh.WINDOW)
        h.make_plan()
        if cmd == "check":
            return log.info("계산만 했습니다. 로봇은 움직이지 않았습니다.")
        log.info("이제 로봇이 움직입니다. 자와 팔 둘레에서 손을 치우고 비상정지 버튼을 잡으세요.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
            return log.info("움직이지 않고 끝냅니다.")
        h.go()
        log.info("이제 자에 닿을 때까지 내려갑니다. 이 구간은 너무 가까워 카메라가 손을 알아채지 못합니다.")
        input("자 둘레에 손이 없는지 직접 보고 Enter (그만두려면 Ctrl+C): ")
        if h.touch():
            h.back()
        else:                                          # 힘이 넘쳤으면 묻지 않고 바로 돌아간다
            h.move(h.above, "GOING UP")
            h.move(h.start, "GOING BACK")
            log.info("처음 위치로 돌아왔습니다.")
    finally:
        h.close()


def cli():
    rh.start(main)


if __name__ == "__main__":
    cli()
