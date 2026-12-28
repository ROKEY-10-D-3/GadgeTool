#!/usr/bin/env python3
"""
바닥에 누운 공구를 집어 3cm 들었다가 제자리에 내려놓는다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy)

  ros2 run gt_control tool_pick check      지금 화면에서 공구를 찾아 잡을 곳과 높이를 보여 준다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_pick run        3번 집는다. 횟수는 run 5처럼 바꾼다.
  --roi x,y,w,h                            공구를 찾을 상자(1280x720 화면의 픽셀)

화면의 노란 상자 안에 공구를 하나만 놓는다. 무슨 공구인지는 보지 않고, 상자에서 솟은 것 가운데 가장 큰 것을 집는다.
영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지. 자세한 설명은 docs/tool_pick.md.
"""
import argparse
import os
import signal
import sys
import time
from typing import NamedTuple

import cv2
import numpy as np
from gt_vision.grasp import CannotGrasp, plan, to_plane
from rclpy.logging import get_logger

from gt_control import grip, settings
from gt_control.grasp import middle_height
from gt_control.posture import candidates, follow
from gt_control.robot import Stop
from gt_control.ruler_hover import note, start
from gt_control.auto_calib import forward
from gt_control.scene_scan import GOOD, Scan
from gt_control.space import Space, between, inside
from gt_control.tool_shoot import HOME, TIP, Web

log = get_logger("tool_pick")

ROI = (160, 60, 960, 580)     # 공구를 찾을 상자: x, y, 너비, 높이(픽셀)
LOWEST, TALLEST = 8.0, 120.0  # 바닥에서 이만큼(mm) 솟은 것을 공구로 본다
SMALLEST = 600.0              # 이보다 작은 덩어리(mm2)는 버린다
FLOOR_GAP = 15.0              # 카메라로 본 바닥과 설정한 책상 높이의 허용 차이
UP = 150.0                    # 홈포즈에서 이만큼 올라가 바닥을 본다. 홈포즈에서는 19cm 망치가 화면에 겨우 들어온다
ABOVE = 150.0                 # 잡을 높이보다 이만큼 위에서 똑바로 내려간다
RAISE = 30.0                  # 집은 뒤 드는 높이
HOLD = 3.0                    # 든 채로 떨어지지 않는지 보는 시간(초)
DOWN = 30.0                   # 오르내리는 속도(mm/초)
FORCE = 20                    # 쥐는 힘(N)
EMPTY = 4.0                   # 오므린 폭이 이보다 작으면 못 잡은 것이다
SLIP = 3.0                    # 드는 동안 폭이 이만큼 변하면 미끄러진 것이다


class Found(NamedTuple):
    grasp: object             # gt_vision의 Grasp
    outline: np.ndarray       # 화면 속 윤곽(픽셀)
    top: float                # 바닥에서 잡을 곳의 윗면까지
    floor: float              # 잡을 곳의 바닥 높이(로봇 좌표)


def find(dep, K, T, table, q, roi=ROI, ratio=0.5):
    """상자 안에서 바닥보다 솟은 가장 큰 덩어리를 찾아 잡을 점을 정한다. ratio는 grasp.plan과 같다(기본은 가운데, None이면 머리 바로 옆)."""
    x0, y0, w, h = roi
    v, u = np.mgrid[y0:y0 + h, x0:x0 + w]
    z = dep[y0:y0 + h, x0:x0 + w].astype(float)
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1) @ T[:3, :3].T + T[:3, 3]
    seen = (z > GOOD[0]) & (z < GOOD[1])
    low = P[seen & (np.abs(P[..., 2] - table) < 40)]
    if len(low) < 0.1 * w * h:
        raise Stop("상자 안에서 바닥이 보이지 않습니다. 카메라가 바닥에서 30~90cm 위에서 내려다보는지 확인하세요.")
    flat = [0.0, 0.0, float(np.median(low[:, 2]))]
    for _ in range(4):                                       # 공구를 빼고 바닥 면을 맞춘다
        on = low[np.abs(low[:, 2] - low[:, :2] @ flat[:2] - flat[2]) < 6]
        flat = np.linalg.lstsq(np.c_[on[:, :2], np.ones(len(on))], on[:, 2], rcond=None)[0]
    height = P[..., 2] - P[..., :2] @ flat[:2] - flat[2]

    up = seen & (height > LOWEST)
    up[up] = ~inside(P[up], q, 25)                           # 화면에 보이는 그리퍼는 뺀다
    mask = cv2.morphologyEx(up.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9)))
    n, name, stat, _ = cv2.connectedComponentsWithStats(mask)
    size = [stat[k, 4] * (np.median(z[(name == k) & seen]) / K[0, 0]) ** 2 for k in range(1, n)]
    if not size or max(size) < SMALLEST:
        raise Stop("상자 안에 솟은 물건이 없습니다. 공구를 노란 상자 안에 놓아 주세요.")
    k = int(np.argmax(size)) + 1
    x, y, bw, bh = stat[k, :4]
    if x < 3 or y < 3 or x + bw > w - 3 or y + bh > h - 3:
        raise Stop("물건이 상자 밖으로 나갔습니다. 공구 전체를 노란 상자 안에 놓아 주세요.")
    me = name == k
    if np.percentile(height[me & up], 95) > TALLEST:
        raise Stop("물건이 너무 높습니다. 공구를 눕혀 놓았는지, 손이 보이지 않는지 확인하세요.")

    outline = max(cv2.findContours(me.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0] + [x0, y0]
    base = float(np.median(P[me & up][:, 2]))                # 윤곽을 이 높이의 면에 놓고 mm로 바꾼다
    try:
        g = plan(to_plane(outline, K, T, base), ratio)
    except CannotGrasp as e:
        raise Stop(f"{e}.")
    a, off = np.radians(g.close_deg), P[..., :2] - g.point
    across = np.abs(off @ [np.cos(a), np.sin(a)])
    along = np.abs(off @ [-np.sin(a), np.cos(a)])
    here = me & up & (along < 8) & (across < g.width / 2)
    if here.sum() < 20:
        raise Stop("잡을 곳의 높이를 잴 수 없습니다. 공구를 조금 돌려 놓아 주세요.")
    other = seen & ~cv2.dilate(me.astype(np.uint8), np.ones((9, 9))).astype(bool)
    finger = (along < 15) & (across > g.width / 2) & (across < g.open_to / 2 + 25)
    if (other & finger & (height > LOWEST)).sum() > 30 or (other & (np.hypot(*np.moveaxis(off, -1, 0)) < 90) & (height > 60)).sum() > 30:
        raise Stop("손가락이 내려갈 자리에 다른 물건이 있습니다. 치워 주세요.")
    return Found(g, outline, float(np.percentile(height[here], 90)), float(flat[2] + np.dot(g.point, flat[:2])))


def look_pose():
    """홈포즈에서 똑바로 UP만큼 올라간 관절각"""
    steps = []
    for up in np.linspace(0, UP, 11)[1:]:
        T = forward(HOME)[-1].copy()
        T[2, 3] += up
        steps.append(T)
    return follow(HOME, steps)[-1]


class Pick(Scan):
    """연결, 지도, 이동 감시는 scene_scan의 것을 쓴다."""
    roi, found = ROI, None

    def connect_gripper(self):
        os.environ.setdefault("GT_RULER_CONFIG", settings.config_file())
        self.rg = grip.Rg2(grip.connect())
        log.info(f"그리퍼 폭 {self.rg.width():.0f}mm")

    def show(self, text, marks=(), draw=None):
        return super().show(text, marks, self.paint)

    def paint(self, img):
        x, y, w, h = self.roi
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 220, 255), 2)
        if self.found:                                       # 찾았을 때의 화면 위치라, 팔이 움직이기 전에만 맞다
            cv2.polylines(img, [np.int32(self.found.outline)], True, (0, 220, 0), 2)
            cv2.polylines(img, [np.int32(self.bar)], False, (255, 80, 0), 5)
            cv2.arrowedLine(img, *[tuple(int(t) for t in p) for p in self.long], (0, 0, 255), 3, tipLength=0.2)
            cv2.circle(img, tuple(int(t) for t in self.bar.mean(0)), 7, (0, 140, 255), -1)
        return img

    def aim(self, dep, q):
        """공구를 찾고, 잡을 높이와 팔 자세를 정한다."""
        T = self.camera(q)
        found = find(dep, self.K, T, self.table, q, self.roi)
        g, gap = found.grasp, found.floor - self.table
        log.info(f"공구: x {g.point[0]:.0f}, y {g.point[1]:.0f}, x축 {g.handle_deg:.0f}도, 길이 {g.length:.0f}, 잡을 폭 {g.width:.0f}, 높이 {found.top:.0f}mm")
        if abs(gap) > FLOOR_GAP:
            raise Stop(f"카메라로 본 바닥이 설정한 책상 높이와 {gap:+.0f}mm 다릅니다. 판을 깔았으면 table_z를 다시 재세요.")
        got = middle_height(self.cfg["table_z"], self.cfg["table_width"], g.width, found.top, max(gap, 0.0))   # 둘 중 높은 바닥을 믿는다
        if got is None:
            raise Stop(f"높이가 {found.top:.0f}mm뿐이라, 바닥에 닿지 않고는 잡을 수 없습니다.")
        z, tip, raised = got
        log.info(f"손끝을 바닥에서 {tip:.0f}mm 높이에 맞춥니다" + (" (가운데로 가면 닫을 때 바닥에 닿아서 올렸습니다)." if raised else " (공구 높이의 가운데)."))
        first = self.shots[0]                                # 처음 자리 둘레는 사람이 비었다고 확인한 곳이다
        self.space = Space(self.table, first[2])
        for d, j in ((first[1], first[2]), (dep, q)):
            self.space.add(d, self.K, self.camera(j), j)
        self.space.stand(q)
        self.path = None
        ways = candidates(*g.point, g.close_deg, self.table, q, (0,), z - TIP - self.table, ABOVE)
        for _, name, above, _, why in ways:
            path = between(q, above)
            if not why and self.space.clear(path):
                self.path = path
                break
        a = np.radians(g.close_deg)
        ends = [[*(np.array(g.point) + s * g.open_to / 2 * np.array([np.cos(a), np.sin(a)])), found.floor + found.top] for s in (-1, 1)]
        b = np.radians(g.handle_deg)                         # 물체의 x축: 긴 방향, 머리 쪽이 +
        long = [[*(np.array(g.point) + d * np.array([np.cos(b), np.sin(b)])), found.floor + found.top] for d in (0, 50)]
        self.long = self.project(T, np.array(long))
        self.found, self.z, self.bar = found, z, self.project(T, np.array(ends))
        if self.path is None:
            why = next((w for *_, w in ways if w), "") if all(w[4] for w in ways) else "가는 길이 비어 있는지 확인하지 못했습니다"
            raise Stop(f"그 자리까지 안전하게 갈 수 없습니다({why}). 공구를 상자 가운데 가까이 옮겨 주세요.")
        log.info(f"팔 자세: {name}, 가장 많이 도는 관절 {np.abs(self.path[-1] - q).max():.0f}도")

    def line(self, z, text):
        """그 자리에서 수직으로 z까지"""
        pose = self.robot.posx()
        pose[2] = float(z)
        far = abs(self.robot.posx()[2] - z)
        if far > 0.3:
            self.watch(lambda: self.robot.start_line(pose, DOWN),
                       lambda: (float(np.linalg.norm(np.subtract(self.robot.posx()[:3], pose[:3]))), 0.0), far / DOWN * 2 + 8, text)

    def fingers(self, width):
        """(움직인 뒤의 폭, 무언가를 잡았는지)"""
        self.rg.check_ready()
        self.rg.move(width, FORCE)
        status = self.rg.wait()
        return self.rg.width(), bool(status & grip.GRIPPED)

    def back_to(self, goal, text):
        path = between(self.robot.posj(), goal)
        if not self.space.clear(path):
            raise Stop("돌아가는 길에 여유가 부족해 멈췄습니다. 직접교시로 옮겨 주세요.")
        self.travel(path, text)

    def once(self):
        """한 번 집는다. (성공했는지, 까닭)"""
        self.travel(self.path, "이동: 공구 위로")
        open_to = self.found.grasp.open_to
        width, _ = self.fingers(open_to)
        if abs(width - open_to) > 5:
            raise Stop(f"손가락이 {open_to:.0f}mm로 벌어지지 않았습니다(지금 {width:.0f}mm).")
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(0)
        ok, why = gripped and width > EMPTY, f"오므린 폭 {width:.1f}mm"
        if ok:
            self.line(self.z + RAISE, "이동: 들기")
            end = time.monotonic() + HOLD
            while ok and time.monotonic() < end:
                self.show("들고 있는지 확인하는 중")
                now = self.rg.width()
                ok = abs(now - width) < SLIP and bool(self.rg.status() & grip.GRIPPED)
            why += f", 든 뒤 {now:.1f}mm"
            self.line(self.z, "이동: 내려놓기")
        self.fingers(open_to)
        self.line(self.z + ABOVE, "이동: 올라가기")
        return ok, why

    def check(self):
        self.connect_gripper()
        self.begin()
        _, dep, q = self.shots[0]
        self.aim(dep, q)
        self.ask("  화면의 파란 막대가 잡을 곳, 빨간 화살표가 공구의 긴 방향(x)입니다. 다 봤으면 Enter: ", "잡을 곳")

    def run(self, times=3):
        self.connect_gripper()
        back = self.begin()
        if self.ask("  팔 둘레를 비우고 Enter (홈포즈로 갑니다, 끝내기 q): ", "둘레를 확인하세요") in ("q", "ㅂ"):
            return
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        self.watching = look_pose()
        self.back_to(self.watching, "이동: 볼 자리로")
        good = tried = 0
        folder = os.path.join(settings.DATA_DIR, time.strftime("pick_%m%d_%H%M%S"))
        os.makedirs(folder)
        while tried < times:
            self.found = None
            bgr, dep, q = self.look("공구 찾는 중")
            try:
                self.aim(dep, q)
                said = f"  {tried + 1}/{times}번째. Enter = 집기, r = 다시 찾기, q = 끝내기: "
            except Stop as e:                                # 아직 움직이기 전이라 다시 놓으면 된다
                log.info(f"{e}")
                said = "  공구를 다시 놓고 Enter = 다시 찾기, q = 끝내기: "
                self.path = None
            answer = self.ask(said, "잡을 곳을 보세요")
            if answer in ("q", "ㅂ"):
                break
            if self.path is None or answer:
                continue
            _, dep, q = self.look("그대로인지 확인하는 중")    # 기다리는 동안 공구를 옮겼을 수 있다
            try:
                moved = np.linalg.norm(np.subtract(find(dep, self.K, self.camera(q), self.table, q, self.roi).grasp.point, self.found.grasp.point))
            except Stop:
                moved = np.inf
            if moved > 5:
                log.info("찾은 뒤에 공구가 움직였습니다. 다시 찾습니다.")
                continue
            tried += 1
            cv2.imwrite(f"{folder}/{tried:02d}.png", self.paint(bgr.copy()))
            cv2.imwrite(f"{folder}/{tried:02d}_depth.png", dep)
            found = self.found
            ok, why = self.once()
            good += ok
            said = f"{tried}번째 {'성공' if ok else '실패'}: {why}, 폭 계산 {found.grasp.width:.0f}mm, 높이 {found.top:.0f}mm"
            log.info(said)
            note(said)
            self.back_to(self.watching, "이동: 볼 자리로")
        self.found = None
        self.back_to(HOME, "이동: 홈포즈로")
        log.info(f"{tried}번 가운데 {good}번 성공. 기록: {folder}")


def main():
    parser = argparse.ArgumentParser(prog="tool_pick", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("times", nargs="?", type=int, default=3)
    parser.add_argument("--roi", type=lambda s: tuple(int(v) for v in s.split(",")), default=ROI)
    parser.add_argument("--web", action="store_true")
    a = parser.parse_args()
    if len(a.roi) != 4 or min(a.roi) < 0 or a.roi[2] < 50 or a.roi[3] < 50 or a.roi[0] + a.roi[2] > 1280 or a.roi[1] + a.roi[3] > 720:
        parser.error("--roi는 1280x720 화면 안의 x,y,너비,높이입니다")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    p = Pick(settings.load())
    p.roi = a.roi
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web()
        p.check() if a.what == "check" else p.run(a.times)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
