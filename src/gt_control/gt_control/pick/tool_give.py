#!/usr/bin/env python3
"""
바닥에 누운 공구를 집어 홈포즈로 가져온 뒤, 사람이 당기면 놓는다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy)

  ros2 run gt_control tool_give check      지금 화면에서 잡을 곳만 보여 준다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_give run        집어서 가져온다. 못 잡으면 세 번까지 다시 한다.
                                           손끝이 책상에서 10cm보다 낮으면 Enter를 받고 수직으로 먼저 올라간다.
  --pull 4                                 수평으로 이만큼(N) 0.3초 넘게 당기면 놓는다
  --force 30 --clear 0.5 --roi x,y,w,h     tool_pick과 같다

화면의 찾는 범위 안에 공구를 하나만 놓는다. 무슨 공구인지는 보지 않는다. 시험은 플라스틱 모형으로만 한다.
영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지. 자세한 설명은 docs/tool_pick.md.
"""
import argparse
import os
import signal
import sys
import time

import numpy as np
from rclpy.logging import get_logger

from gt_control.common import grip, settings
from gt_control.common.auto_calib import follow_line, forward
from gt_control.common.grasp import tip_length
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.scene_scan import SPEED
from gt_control.common.space import between
from gt_control.pick.tool_pick import ABOVE, ROI, Dropped, Pick, grip_options, same_tool
from gt_control.common.tool_shoot import HOME, Web

# ---------------------------------------------------------------- 당기는지 판단
# 공구를 쥐고 멈춘 뒤, 사람이 당기는지 힘만 보고 판단한다. 로봇은 움직이지 않는다. 초, N, 로봇 받침대 기준.
#
# 사람이 어디 있는지 모르므로 수평이면 어느 방향이든 당긴 것으로 본다. 미는 것과는 구분하지 못한다.
# 위아래 힘은 손을 걸치기만 해도 생기므로 보지 않는다.
EPS = 1e-6      # 0.1초를 세 번 더하면 0.3초보다 조금 작아지는 경우를 포함한다

SETTLE, WAIT, RELEASE, STOP = "기준 재기", "기다림", "놓기", "멈춤"


class Pull:
    """멈출 때마다 새로 만들고, 힘을 읽을 때마다 update를 부른다. '놓기'와 '멈춤'은 한 번 나오면 바뀌지 않는다.
    '멈춤'이면 놓지 말고 계속 쥔다. 다시 기다리려면 새로 만든다.
    """

    # 문턱은 모두 실기 전 추정값이다. 가만히 있을 때 수평 힘은 최대 0.73N 흔들렸다(12-28 실기 기록 11번).
    def __init__(self, started, *, pull=4.0, hold=0.3, settle=0.5, measure=1.0, steady=1.5,
                 rest=3.0, gap=0.3, timeout=15.0):
        limits = (pull, hold, settle, measure, steady, rest, gap, timeout)
        if not np.isfinite(started) or not all(np.isfinite(v) and v > 0 for v in limits):
            raise ValueError("시작 시각과 문턱을 확인하세요.")
        self.pull, self.hold = pull, hold
        self.measure, self.steady, self.rest = measure, steady, rest
        self.gap, self.timeout = gap, timeout
        self.begin = started + settle         # 멈춘 직후의 흔들림은 버린다
        self.end = self.begin + measure + timeout
        self.last = self.fresh = started      # 마지막으로 읽은 시각, 값이 마지막으로 바뀐 시각
        self.previous = self.base = self.since = self.done = None
        self.samples = []
        self.strength = 0.0                   # 기준보다 늘어난 수평 힘. 화면과 기록용

    def finish(self, verdict, reason):
        self.since, self.done = None, (verdict, reason)
        return self.done

    def update(self, stamp, force):
        """읽은 시각과 (Fx, Fy, Fz, ...)를 받아 (판단, 이유)를 돌려준다."""
        if self.done:
            return self.done
        f = np.asarray(force, float)
        if f.ndim != 1 or len(f) < 3 or not np.isfinite(f[:3]).all() or not np.isfinite(stamp) or stamp < self.last:
            return self.finish(STOP, "힘 값이나 시각 이상")
        f, self.last = f[:3].copy(), stamp

        # 같은 값이 다시 오면 센서가 새로 잰 것이 아니므로 세지 않는다.
        new = self.previous is None or not np.array_equal(f, self.previous)
        late = stamp - self.fresh > self.gap + EPS
        if late:
            self.since = None
            if self.base is None:
                self.samples = []
        if new:
            self.previous, self.fresh = f, stamp

        if self.base is None:
            return self.rest_force(stamp, f, new)
        if stamp >= self.end:
            return self.finish(STOP, "당기지 않음")
        if not new:
            return WAIT, "힘 값이 멈춤" if late else "새 힘 값을 기다림"

        self.strength = float(np.hypot(*(f - self.base)[:2]))
        if self.strength < self.pull:
            self.since = None
            return WAIT, "당기기를 기다림"
        if self.since is None:
            self.since = stamp
        if stamp - self.since >= self.hold - EPS:
            return self.finish(RELEASE, f"{self.strength:.1f}N으로 당김")
        return WAIT, "당기는 시간 확인 중"

    def rest_force(self, stamp, f, new):
        """가만히 있을 때의 힘. 흔들리면 처음부터 다시 잰다."""
        if stamp >= self.end:
            return self.finish(STOP, "기준을 재지 못함")
        if stamp < self.begin or not new:
            return SETTLE, "흔들림이 멎기를 기다림" if stamp < self.begin else "새 힘 값을 기다림"
        self.samples.append((stamp, f))
        values = np.array([v for _, v in self.samples])
        if np.ptp(values, axis=0).max() > self.steady:
            self.samples = [(stamp, f)]
            return SETTLE, "힘이 흔들려 다시 잼"
        if stamp - self.samples[0][0] < self.measure - EPS:
            return SETTLE, "가만히 있을 때의 힘을 재는 중"
        base = values.mean(axis=0)
        # 이미 당기는 중에 기준을 잡으면, 손을 뗄 때 힘이 바뀌어 공구를 떨어뜨린다.
        if np.hypot(*base[:2]) > self.rest:
            self.samples = []
            return SETTLE, "공구에서 손을 떼야 함"
        self.base, self.end = base, stamp + self.timeout
        return WAIT, "당기기를 기다림"


# ---------------------------------------------------------------- tool_give
log = get_logger("tool_give")

PULL = 4.0                    # 당기는 힘(N). 실기 전 추정값
RATE = 20.0                   # 1초에 힘을 읽는 횟수. 값은 1초에 약 10번 바뀐다
ROOM = 30.0                   # 들고 가는 공구와, 비었다고 확인하지 못한 곳 사이에 남길 거리(mm)
LOW, RISE = 100.0, 150.0       # 다 닫은 손끝이 책상에서 LOW보다 낮으면 RISE까지 수직으로 먼저 올라간다(mm)
HOLDING = "공구를 쥔 채 멈췄습니다. 공구를 받치고 gripopen으로 여세요."


def parse_pull(text):
    try:
        pull = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"당기는 힘은 숫자(N)로 쓰세요: {text}")
    if not 2 <= pull <= 15:                                  # 가만히 있어도 0.7N까지 흔들린다
        raise argparse.ArgumentTypeError(f"당기는 힘은 2~15N입니다: {text}")
    return pull


def wait_pull(rig, newton):
    """사람이 당길 때까지 쥐고 기다린다. 당기면 돌아오고, 그만두면 쥔 채로 Stop."""
    while True:
        pull, said = Pull(time.monotonic(), pull=newton, **getattr(rig, "calm", {})), None
        log.info("공구에서 손을 떼고 잠시 기다려 주세요.")
        while True:
            rig.state()
            rig.check_held()
            force = rig.robot.push()
            verdict, why = pull.update(time.monotonic(), force)
            if verdict == RELEASE:
                log.info(f"{why}. 놓습니다.")
                return
            if verdict == STOP:
                break
            if verdict == WAIT and said != WAIT:
                log.info(f"공구를 잡고 수평으로 당겨 주세요({newton:g}N, 0.3초).")
            said = verdict
            rig.show(f"당기면 놓습니다. 지금 {pull.strength:.1f}N" if verdict == WAIT else "공구에서 손을 떼 주세요")
            time.sleep(1 / RATE)
        log.info(f"놓지 않았습니다: {why}. 지금 옆으로 {np.hypot(*force[:2]):.1f}N")
        if rig.ask("  Enter = 다시 기다리기, q = 쥔 채 끝내기: ", "공구를 쥐고 있습니다") in ("q", "ㅂ"):
            raise Stop(HOLDING)


class Give(Pick):
    """찾기와 집기는 Pick의 것이고, 든 뒤에 할 일만 바꾼다."""
    pull = PULL
    may_rise = False              # run에서만 켠다. check는 낮아도 움직이지 않는다

    def run(self, times=3):
        self.may_rise = True
        super().run(times)

    def begin(self, *views):
        if self.may_rise:
            self.rise()
        return super().begin(*views)

    def rise(self):
        """책상에 가까우면 카메라로 둘레를 볼 수 없다. 사람에게 확인받고 수직으로만 올라간다.
        height는 다 닫은 손끝 기준이라, 벌린 채 책상 가까이 있으면 0보다 작을 수 있다."""
        self.load(max_tilt=self.max_tilt, min_tip=-np.inf)
        if self.height(self.now) > LOW:
            return
        tip = self.now[2] - tip_length(self.rg.width(), self.cfg["table_width"]) - self.table
        if self.ask(f"  손끝이 책상에서 약 {tip:.0f}mm로 낮습니다. 손가락 사이와 팔 위를 비우고 Enter (수직으로 올라갑니다, 끝내기 q): ",
                    "낮아서 먼저 올라갑니다. 둘레를 확인하세요") in ("q", "ㅂ"):
            raise Stop("올라가지 않고 끝냈습니다.")
        self.load(max_tilt=self.max_tilt, min_tip=-np.inf)         # 기다리는 사이 사람이 팔을 옮겼을 수 있다
        up = RISE - self.height(self.now)
        if up <= 0:
            return
        goal = list(self.now)
        goal[2] += up
        if follow_line(self.now, goal, self.q_now) is None:
            raise Stop("지금 자리에서는 수직으로 올라갈 수 없습니다. 직접교시로 책상 가운데 위로 옮겨 주세요.")
        self.robot.set_mode(1)
        self.line(goal[2], "이동: 수직으로 올라가기")

    def connect_gripper(self):
        super().connect_gripper()
        if self.rg.status() & grip.GRIPPED:                  # 카메라는 쥔 공구를 장애물로 보거나 못 본다
            raise Stop("그리퍼가 이미 무언가를 쥐고 있습니다. 공구를 받치고 gripopen으로 연 뒤 다시 실행하세요.")

    def aim(self, dep, q):
        """집기 전에, 든 공구까지 홈포즈로 갈 수 있는지 본다."""
        super().aim(dep, q)
        way = between(self.path[-1], HOME)
        if not (self.space.clear(way) and self.tool_clear(way)):
            self.path = None
            raise Stop("공구를 들고 홈포즈로 가는 길이 비어 있는지 확인하지 못했습니다. 둘레를 치우거나 공구를 화면 가운데로 옮겨 주세요.")

    def same(self, before, now):
        """공구의 가운데와 방향만 본다. 가만히 둔 손잡이에서도 잡을 곳은 찾을 때마다 28mm까지 바뀐다(12-30 실기).
        공구가 그대로면 처음 정한 곳을 잡으면 된다."""
        return same_tool(before, now._replace(grasp=now.grasp._replace(point=before.grasp.point)))

    def tool_clear(self, way):
        """공구의 윤곽이 지나가는 곳이 모두 비었다고 확인한 자리인지"""
        F = forward(way[0])[-1]
        outline = self.marks[0] + [0, 0, ABOVE]              # 집어서 ABOVE만큼 올렸을 때
        local = (np.vstack([outline, outline - [0, 0, self.found.top]]) - F[:3, 3]) @ F[:3, :3]
        for q in way:
            T = forward(q)[-1]
            i, ok = self.space.cells(local @ T[:3, :3].T + T[:3, 3])
            if not ok.all() or self.space.far_tool[tuple(i.T)].min() <= ROOM:
                return False
        return True

    def carry_home(self):
        """공구를 든 채 홈포즈로. 카메라 감시는 손에 든 공구를 장애물로 보므로 끄고, 힘과 놓침만 본다."""
        way = between(self.robot.posj(), HOME)
        if not self.space.clear(way):
            raise Stop(f"홈포즈로 가는 길에 여유가 부족합니다. {HOLDING}")

        def left():
            self.check_held()
            return float(np.abs(self.robot.posj() - HOME).max()) * 5, 0.0
        turn = float(np.abs(way[-1] - way[0]).max())
        self.watch(lambda: self.robot.start_joint(way[-1], SPEED), left, turn / SPEED * 2 + 8, "이동: 공구를 들고 홈포즈로")

    def wait_pull(self):
        wait_pull(self, self.pull)

    def once(self):
        """집어서 가져오고 건넨다. (건넸는지, 까닭)"""
        self.travel(self.path, "이동: 공구 위로")
        open_to = self.found.grasp.open_to
        self.open(open_to)
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(self.found.grasp.close_to)
        why = f"오므린 폭 {width:.1f}mm"
        if not self.caught(width, gripped):
            self.open(open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            return False, why
        self.held = width
        try:
            self.line(self.z + ABOVE, "이동: 들어 올리기")
        except Dropped as e:
            self.rise_empty()
            return False, f"{why}, {e}"
        self.carry_home()
        self.wait_pull()
        self.held = None
        self.open(open_to)
        self.watching, self.done = HOME, True                # 건넨 뒤에는 홈포즈에 그대로 있는다
        self.ask("  공구를 빼고 손을 치운 뒤 Enter: ", "공구를 가져가세요")
        return True, f"{why}, 건넴"

    def open(self, open_to):
        width, gripped = self.fingers(open_to)
        if gripped or abs(width - open_to) > 5:
            raise Stop(f"손가락이 {open_to:.0f}mm로 벌어지지 않았습니다(지금 {width:.0f}mm).")


def main():
    parser = argparse.ArgumentParser(prog="tool_give", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("--pull", type=parse_pull, default=PULL, help=f"놓을 때까지 당기는 힘(N), 기본 {PULL:g}")
    parser.add_argument("--roi", type=lambda s: tuple(int(v) for v in s.split(",")), default=None)
    grip_options(parser)
    parser.add_argument("--web", action="store_true")
    a = parser.parse_args()
    roi = a.roi or ROI
    if len(roi) != 4 or min(roi) < 0 or roi[2] < 50 or roi[3] < 50 or roi[0] + roi[2] > 1280 or roi[1] + roi[3] > 720:
        parser.error("--roi는 1280x720 화면 안의 x,y,너비,높이입니다")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    p = Give(settings.load())
    p.roi, p.widen = roi, a.roi is None
    p.force, p.clear, p.pull = a.force, a.clear, a.pull
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web(p.ros.node)
        p.check() if a.what == "check" else p.run()
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
