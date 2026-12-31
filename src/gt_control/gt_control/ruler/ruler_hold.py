#!/usr/bin/env python3
"""
쇠자를 두 손가락 끝으로 10N 정도로 눌러 고정한다. 사람은 그동안 선을 긋는다.

  ros2 run gt_control ruler_hold check    계산만 한다. 로봇을 움직이지 않는다.
  ros2 run gt_control ruler_hold run      y를 한 번 누르면 누를 때까지 묻지 않고 간다.
  ros2 run gt_control ruler_hold run 15   누르는 힘을 바꾼다(5~15N, 안 쓰면 10N). 멈추는 한계는 그 힘 + 5N이다.

누르고 있을 때 터미널에서 Enter(또는 영상 창에서 Esc) = 놓고 처음 위치로 돌아간다.
내려가는 중의 Esc, 내려가거나 누르는 중의 Ctrl+C와 오류 = 멈춘 뒤 위로 올라간다. 그 밖의 이동 중에는 그 자리에서 멈춘다.
"""
import csv
import os
import select
import sys
import termios
import time

import cv2
import numpy as np

from gt_control.ruler import ruler_hover as rh
from gt_control.ruler import ruler_touch as rt
from gt_control.ruler.ruler_hover import HERE, log, Stop

PRESS = 10.0                  # 누르는 힘(N)
MOST = 15.0                   # 고를 수 있는 가장 큰 힘
SLACK = 1.5                   # 이만큼 다른 것은 고치지 않는다
FIRST = 0.8                   # 처음 맞출 때는 이만큼까지 가깝게 맞춘다
rt.TOO_MUCH = 15.0            # 이 힘(N)을 넘으면 바로 올라온다
rh.ac.SPEED, rh.ac.TURN = 70.0, 14.0   # 자 위까지 가고 돌아오는 속도(mm/초, 도/초). 전에는 40, 8
rt.FAST, rt.SLOW = 40.0, 8.0  # 10cm 위에서 내려가는 속도. 전에는 20, 3. 마지막 4mm는 그대로 1mm/초
DEEPEST = 4.0                 # 처음 닿은 높이보다 이 아래로는 힘이 모자라도 내려가지 않는다(mm)
STEP = 0.25                   # 한 번에 고치는 높이(mm)
STIFF = 40.0                  # 1mm 내려가면 느는 힘(N). 2026-12-24에 잰 값. 10N 근처에서 이보다 무르다고 보면 지나친다
EASY = 0.7                    # 모자란 힘의 이만큼만 고친다. 여러 번에 나눠 맞춰야 지나치지 않는다
SIDE = 5.0                    # 선 긋는 쪽의 반대쪽으로 비켜 누르는 거리(mm)


class Hold(rt.Touch):
    TELL = "선을 그으세요.\n다 그었으면 손을 빼고 Enter: "

    def aside(self, angle):
        """사람은 로봇 맞은편에 있고 자의 사람 쪽 가장자리에 긋는다고 본다. 그래서 로봇 쪽으로 비켜 누른다."""
        a, out = np.radians(angle), self.target[:2] / np.linalg.norm(self.target[:2])
        n = np.array([-np.sin(a), np.cos(a)])
        n *= np.sign(n @ out) or 1
        if n @ out < 0.5:                              # 자가 사람 쪽으로 길게 놓여 어느 쪽에 그을지 알 수 없다
            log.info("자가 사람 쪽으로 길게 놓여 있어 어느 쪽에 그을지 알 수 없습니다. 자 폭의 가운데를 누릅니다.")
            return np.zeros(2)
        log.info(f"사람 쪽 가장자리에 긋는다고 보고, 로봇 쪽으로 {SIDE:.0f}mm 비켜 누릅니다.")
        return -SIDE * n

    def clear(self):
        """10cm 위에서 손이 없는 것을 카메라로 1.5초 연속 확인한다. 이 아래로는 너무 가까워 볼 수 없다."""
        t0 = ok = time.time()
        said = 0
        while time.time() - ok < 1.5:
            self.show("CHECKING HANDS")
            dep, pose = self.ros.frame()[2], self.robot.posx()
            if dep is None or self.hand(dep, pose, self.target) or \
                    self.on_ruler(dep, pose, self.target, self.angle, rh.ON_RULER):
                ok = time.time()
                if ok - said > 3:
                    log.info("  " + rh.KEEP_AWAY)
                    said = ok
            if time.time() - t0 > 30:
                raise Stop("자 둘레가 비지 않아 내려가지 않았습니다.")

    def let_go(self):
        """터미널에서 Enter를 눌렀는지"""
        return bool(select.select([sys.stdin], [], [], 0)[0]) and sys.stdin.readline() is not None

    def look(self, note):
        """화면을 그린다. 누르는 중에는 영상 창의 Esc를 '놓기'로 본다."""
        try:
            self.show(note)
        except Stop:
            self.key = True
        self.key = self.key or self.let_go()

    def settle(self, seconds, still):
        """움직인 뒤 잠깐 두었다가 누르는 힘(N)의 평균을 잰다."""
        out, t0 = [], time.time()
        while time.time() - t0 < 0.7 + seconds and not self.key:
            self.look("HOLDING (ESC OR ENTER = RELEASE)")
            if self.key:
                break
            self.state()
            f = self.force()[0]
            self.guard(f, still)
            if time.time() - t0 > 0.7:                 # 멈춘 직후에는 센서 값이 1N쯤 치우쳐 있다
                out.append(f[2] - still[2])
        return float(np.mean(out)) if out else None

    def press(self, still):
        """PRESS만큼 누르고, 놓으라고 할 때까지 유지한다."""
        z = self.robot.posx()[2]
        lowest, stiff, last, told, seen = max(z - DEEPEST, self.floor - rt.BELOW), 20.0, None, "", []
        off = 0                                        # 다 맞춘 뒤에 힘이 연속으로 벗어난 횟수
        self.key = False
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)   # 전에 잘못 누른 Enter는 버린다
        while not self.key:
            f = self.settle(0.5, still)
            if self.key or f is None:
                break
            z = self.robot.posx()[2]
            if last and abs(z - last[0]) > 0.1:        # 1mm에 힘이 얼마나 느는지 배워서 다음에 쓴다
                stiff = float(np.clip((f - last[1]) / (last[0] - z), 10, 60))
            last = (z, f)
            low = z <= lowest + 0.05
            now = "ok" if abs(f - PRESS) <= (SLACK if seen else FIRST) else "low" if f < PRESS and low else "go"
            seen += [f] if now != "go" or seen else []   # 한 번 맞춘 뒤에는 벗어난 값도 모두 기록한다
            if now != told and now == "ok":
                log.info(f"누르고 있습니다: {f:.1f}N (z {z:.1f}mm). {self.TELL}")
            elif now != told and now == "low":
                log.info(f"더 내려가지 않습니다. 지금 {f:.1f}N입니다. 자가 제대로 있는지 보세요. 놓으려면 Enter: ")
            told = now if now != "go" else told
            if now != "go":
                off = 0
                continue
            if seen:                                   # 맞춘 뒤에 벗어났으면 사람이 잠깐 건드린 것일 수 있다
                off, stiff = off + 1, max(stiff, STIFF)
                if off < 2:
                    continue
                off = 0
            goal = max(z - float(np.clip(EASY * (PRESS - f) / stiff, -STEP, STEP)), lowest)
            self.robot.call("motion/move_line", pos=[*map(float, self.goal[:2]), float(goal), *map(float, self.goal[3:])],
                            vel=[2.0, 5.0], acc=[4.0, 10.0], time=0.0, radius=0.0, ref=0, mode=0, blend_type=0, sync_type=1)
            t0 = time.time()
            while (abs(self.robot.posx()[2] - goal) > 0.05 or self.robot.busy()) and time.time() - t0 < 2:
                self.look("HOLDING (ESC OR ENTER = RELEASE)")
                self.guard(self.force()[0], still)
        return seen

    def hold(self):
        self.rows, self.t0, self.step = [], time.time(), "빠르게"
        name = os.path.join(HERE, time.strftime("hold_%m%d_%H%M%S.csv"))
        self.floor = self.table_z - rh.TIP + self.tip(self.gripper.width())
        said = ""
        try:
            self.lower(self.floor + rt.NEAR, rt.FAST)
            self.step = "기준"
            R = self.rest(1.5, "MEASURING FORCE")[-60:]
            still, shake = R.mean(0), float(R[:, 2].std())
            self.still = still
            limit = max(rt.TOUCH, 5 * shake)
            if limit > rt.TOUCH_MAX:
                raise Stop(f"힘 센서가 너무 많이 흔들립니다({shake:.1f}N).")
            self.step = "천천히"
            hit = self.lower(self.floor + rt.CLOSE, rt.SLOW, limit)
            if not hit:
                self.step = "아주 천천히"
                hit = self.lower(self.floor - rt.BELOW, rt.CREEP, limit, rebase=1.5)
            if hit:
                while self.robot.busy():
                    self.show("WAIT")
                z = self.robot.posx()[2]
                log.info(f"닿았습니다: z {z:.1f}mm (계산보다 {z - self.floor:+.1f}mm)")
                self.step = "누름"
                seen = self.press(still)
                end = self.robot.posx()[2]
                said = f"닿은 높이 {z:.1f} (계산보다 {z - self.floor:+.1f}), 누른 깊이 {z - end:.1f}mm, 놓음. "
                said += f"유지한 힘 평균 {np.mean(seen):.1f}N, {min(seen):.1f}~{max(seen):.1f}N, {len(seen)}번 잼" if seen else f"{PRESS:.0f}N이 되기 전에 놓음"
            else:
                said = f"닿지 않음: 계산한 높이보다 {rt.BELOW:.0f}mm 아래까지 내려감"
        except rt.TooMuch as e:
            self.robot.stop()
            said = str(e)
        except BaseException:                          # 누른 채로 남지 않게, 가능하면 위로 올라간 뒤 끝낸다
            self.robot.stop()
            try:
                self.rise()
            except BaseException as e:
                log.error(f"위로 올라가지 못했습니다({e}). 티치펜던트로 팔을 들어 올려 주세요.")
            raise
        finally:
            with open(name, "w", newline="") as g:
                w = csv.writer(g)
                w.writerow(["초", "단계", "z", "Fx", "Fy", "Fz", "Mx", "My", "Mz"])
                w.writerows(self.rows)
        log.info(said)
        rh.note(said)
        self.rise()

    def rise(self):
        t0 = time.time()
        while self.robot.busy() and time.time() - t0 < 3:
            time.sleep(0.05)
        self.move(self.goal, "GOING UP")


def set_force(args):
    """명령 뒤에 적은 힘(N)을 쓴다. 안 적었으면 그대로 둔다."""
    global PRESS
    if not args:
        return
    try:
        PRESS = float(args[0])
    except ValueError:
        PRESS = 0.0
    if not 5 <= PRESS <= MOST:
        raise Stop(f"누르는 힘은 5~{MOST:.0f}N 사이의 숫자로 적어 주세요.")
    rt.TOO_MUCH = PRESS + 5


def main(kind=Hold, text=__doc__):
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("check", "run"):
        return print(text)
    set_force(sys.argv[2:])
    h = kind()
    try:
        cv2.namedWindow(rh.WINDOW)
        h.make_plan()
        log.info(f"  6. {PRESS:.0f}N으로 누르고 유지합니다. 닿은 곳보다 {DEEPEST:.0f}mm 넘게는 내려가지 않고, {rt.TOO_MUCH:.0f}N을 넘으면 올라옵니다.")
        if cmd == "check":
            return log.info("계산만 했습니다. 로봇은 움직이지 않았습니다.")
        log.info("y를 누르면 자를 누를 때까지 다시 묻지 않습니다. 자와 팔 둘레에서 손을 치우세요.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
            return log.info("움직이지 않고 끝냅니다.")
        h.go()
        h.clear()
        h.hold()
        h.move(h.above, "GOING UP")
        h.move(h.start, "GOING BACK")
        log.info("처음 위치로 돌아왔습니다.")
    finally:
        h.close()


def cli():
    rh.start(main)


if __name__ == "__main__":
    cli()
