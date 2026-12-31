#!/usr/bin/env python3
"""
사람이 허공에 든 쇠자를 잡는다. 뒤로 물러난 자세에서 손목 카메라의 깊이로 자를 재고, 손에서 먼 쪽 끝을 잡는다.

  robot-run python3 -m gt_control.ruler.ruler_catch run    처음 한 번만 묻고, 그다음부터 자를 들 때마다 알아서 잡는다
  robot-run python3 -m gt_control.ruler.ruler_catch run 5  받침에 고정한 자. 잡고 5초 뒤 스스로 놓는다
  robot-run python3 -m gt_control.ruler.ruler_catch home   끝난 뒤 홈으로 보낸다
  python3 -m gt_control.ruler.ruler_catch see              지금 자세에서 재기만 한다. 로봇은 움직이지 않는다

흰 판 위에 한쪽 끝을 잡고 든다. 눕히거나 세우거나 기울여도 된다. 화면에 자 끝이 보여야 한다.
자가 반짝여 깊이가 안 나오면 카메라를 옆으로 15cm 옮겨 한 번 더 보고 잰다.
가만히 들고 있으면 와서 잡는다. 잡은 자를 당기면 놓는다. 자를 치웠다가 다시 들면 또 잡는다.
Ctrl+C = 그 자리에서 정지. 자나 손에 가려 안 보이는 것은 피하지 못하므로 비상정지 옆에 사람이 있어야 한다.
"""
import os
import signal
import sys
import time

import cv2
import numpy as np
from gt_vision.ruler_air import BLANK, LENGTH, ON_TABLE, AirError, cross, front, look, middle
from rclpy.logging import get_logger

from gt_control.common import auto_calib as ac
from gt_control.common import settings
from gt_control.common.grasp import TIP, tip_length
from gt_control.common.posture import HOME, follow, problem, solutions, turn
from gt_control.common.robot import Gripper, Stop, pose_to_mat
from gt_control.common.space import ARM, TOOL, balls, body, inside
from gt_control.measure.webcam_look import Yolo

log = get_logger("ruler_catch")

# 자를 드는 자리(로봇 앞 43~72cm, 옆 18cm, 책상 위 11~30cm)를 45도로 내려다보는 자세. 손끝은 그 자리에서 25cm 떨어져 있다.
# 홈에서 기다리면 손끝이 드는 자리 바로 옆이라 위험하다
READY = np.array([37.2, -45.5, 83.8, -25.8, 102.8, 110.6])
if HOME[4] < 0:               # 새 홈: 손의 자리와 방향은 같고 손목만 뒤집는다. 홈에서 오갈 때 손목이 일직선을 지나지 않는다
    READY = np.array([*READY[:3], READY[3] + 180, -READY[4], READY[5] - 180])
ABOVE = 150.0                         # 잡기 전에 손끝을 자에서 이만큼 띄우고 멈춘다
OPEN, RULER = 70.0, 26.0              # 벌리는 폭, 자 폭
DEEP = 20.0                           # 오므렸을 때 손끝이 자를 지나 이만큼 더 나간다. 고무(길이 30) 가운데에 자가 온다
ALONG = 0.77                          # 보거나 다가가는 방향이 자와 나란하면 안 된다. 사이각이 40도는 되어야 한다
FORCE = 150                           # 잡는 힘(0.1N)
JOINT, LINE, SLOW = 20.0, 40.0, 25.0  # 관절(도/초), 직선(mm/초), 마지막 접근(mm/초)
PUSH, TOUCH = 20.0, 10.0              # 이동 중, 마지막 접근 중에 이 힘(N)이 더 걸리면 멈춘다
CLEAR, CLOSE = 50.0, 10.0             # 로봇과 사람 사이에 남길 거리. 앞까지 가는 길, 마지막 접근
FIT = 40.0                            # 확인하는 사이 자가 이보다 많이 움직였으면 다시 맞춘다
PULL = 4.0                            # 잡은 자를 이만큼(N) 당기면 놓는다
THIN = 0.4                            # 다 오므린 폭이 빈손보다 이만큼 크면 문 것. 자를 세워 들면 얇은 쪽(약 1mm)을 문다
FINGERS = [(5, (x, 0, 190), (x, 0, 232), 14) for x in (45, -45)]
BALLS = balls(ARM[1:] + TOOL + FINGERS)
ASIDE, LOOK, TURN = 150.0, 550.0, 65.0  # 자가 반짝일 때 옆으로 옮기는 거리, 자까지의 대략의 거리(mm), 관절 하나가 돌아도 되는 각
STILL = 12.0                          # 화면에서 자가 이만큼(픽셀) 안에 머물면 가만히 든 것이다
UNSEEN = "자가 안 보입니다"

OFF = np.eye(4)
OFF[2, 3] = ac.TCP_LENGTH


class Again(Stop):
    """재지 못했거나 갈 길이 없다. 움직이는 중에 생긴 문제가 아니므로 물러나서 다시 해도 된다"""


class Blank(Again):
    """가만히 든 자가 보이는데 반짝여 깊이가 없다"""
    def __init__(self, outline, C, people):
        super().__init__(BLANK)
        self.first, self.people = (outline, C), people


# ---------------------------------------------------------------- 계산. 로봇 없이 시험한다

def frame(z, x):
    """z를 보는 방향, x에 가까운 쪽을 가로로 하는 회전"""
    z = z / np.linalg.norm(z)
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)


def gap(q, people):
    """로봇 몸과 사람(점들) 사이의 거리"""
    if people is None or not len(people):
        return np.inf
    c, r = body(q, BALLS)
    return float((np.linalg.norm(c[:, None] - people[None], axis=2) - r[:, None]).min())


def path(q0, q1, table, people=None):
    """관절로 곧게 가는 길. 책상, 관절 범위, 사람에 걸리면 None"""
    d = np.asarray(q1) - q0
    way = q0 + np.linspace(0, 1, int(np.abs(d).max() / 2) + 2)[:, None] * d
    for q in way[:0:-1]:                                     # 사람에 가까운 도착 쪽부터 본다
        if problem(q, table) or gap(q, people) < CLEAR:
            return None
    return way


def reach(poses, q, table, people=None):
    """플랜지 자세들 가운데 가장 적게 돌아서 갈 수 있는 (관절각, 고른 번호)"""
    found = []
    for i, T in enumerate(poses):
        for _, s in solutions(T):
            s = q + turn(q, s)
            if not problem(s, table):
                found.append((np.abs(s - q).max(), i, s))
    for _, i, s in sorted(found, key=lambda f: f[0])[:12]:
        if path(q, s, table, people) is not None:
            return s, i
    return None


def ways(at):
    """손을 뻗는 방향들 (방향, 똑바로 내려오는 것에서 기운 각). 위에서 내려오는 것부터 로봇 바깥쪽으로 수평인 것까지"""
    out = np.arctan2(at[1], at[0])
    yield np.array([0, 0, -1.0]), 0
    for lean in (15, 30, 45, 60, 75, 90):
        for turn_ in (0, 30, -30, 60, -60, 90, -90):
            a, b = np.radians(lean), out + np.radians(turn_)
            yield np.array([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), -np.cos(a)]), lean + abs(turn_) * np.sin(a) / 3


def approach(grip, along, width):
    """잡을 자리와 자의 방향 -> [(다가가기 전, 잡는 자세)]의 플랜지 자세들. 손가락은 늘 자를 가로질러 오므린다.
    자와 직각에 가깝고 덜 기운 것부터다. 누운 자는 위에서, 선 자는 옆에서 다가가게 된다"""
    out = []
    for z, lean in sorted(ways(grip), key=lambda w: abs(w[0] @ along) * 90 + w[1] / 3):
        if abs(z @ along) > ALONG:
            continue
        for s in (1, -1):
            T = np.eye(4)
            T[:3, :3] = frame(z, s * np.cross(along, z))
            T[:3, 3] = grip + z * (DEEP - ac.TCP_LENGTH - tip_length(RULER, width))
            up = T.copy()
            up[:3, 3] -= z * (ABOVE + DEEP)
            out.append((up, T))
    return out


def visible(up, X, grip, along):
    """다가가기 전 자리에서 자의 빈 끝과 그 안쪽 8cm가 손목 카메라에 보이는지. 화면은 대략 가로 70도, 세로 43도다"""
    P = np.linalg.inv(up @ OFF @ X)
    for k in (40, -40):
        x, y, z = (P @ [*(grip + along * k), 1])[:3]
        if z < 285 or abs(x) > 0.66 * z or abs(y) > 0.36 * z:
            return False
    return True


def plan(grip, along, people, q, table, width, X):
    """(내려가기 전 관절각, 잡는 관절각까지의 길, 잡는 플랜지 자세). 앞에 가서 다시 잴 수 있는 자세부터 본다"""
    every = approach(grip, along, width)
    seen = [visible(up, X, grip, along) for up, _ in every]
    every = [w for w, s in zip(every, seen) if s] + [w for w, s in zip(every, seen) if not s]
    for i in range(0, len(every), 2):
        two = every[i:i + 2]
        while two:
            got = reach([w[0] for w in two], q, table, people)
            if not got:
                break
            up, goal = two.pop(got[1])
            down = follow(got[0], [up + (goal - up) * k for k in np.linspace(0, 1, 18)[1:]])      # 방향은 같고 자리만 다르다
            if down is not None and tip_height(goal, table) > 15 and \
                    not any(problem(s, table) or gap(s, people) < CLOSE for s in down):
                return got[0], down, goal
    raise Again("자의 끝까지 안전하게 가는 길이 없습니다. 조금 높이, 또는 방향을 바꿔 들어 주세요.")


def beside(outline, C, K, X, q, table, people):
    """자와 직각으로 옆으로 옮겨 같은 곳을 보는 관절각. C: 지금 카메라 자세(로봇 좌표). 갈 수 없으면 None"""
    a, b = [np.linalg.inv(K) @ [*t, 1] for t in middle(outline)]
    ray = a / np.linalg.norm(a) + b / np.linalg.norm(b)
    ray = C[:3, :3] @ ray / np.linalg.norm(ray)
    go = np.cross(C[:3, :3] @ (b - a), ray)
    go /= np.linalg.norm(go)
    poses = []
    for side in (go, -go):
        T = C.copy()
        T[:3, 3] += side * ASIDE
        new = ray * LOOK - side * ASIDE
        turn_ = np.cross(ray, new / np.linalg.norm(new))        # 자가 화면 같은 자리에 남게 그만큼 돌아본다
        T[:3, :3] = cv2.Rodrigues(turn_ / np.linalg.norm(turn_) * np.arcsin(np.linalg.norm(turn_)))[0] @ C[:3, :3]
        poses.append(T @ np.linalg.inv(OFF @ X))
    poses = [p for p in poses if tip_height(p, table) > 100]
    while poses:
        got = reach(poses, q, table, people)
        if not got:
            return None
        if np.abs(got[0] - q).max() <= TURN:
            return got[0]
        poses.pop(got[1])
    return None


def tip_height(flange, table):
    """다 오므렸을 때 손끝이 책상에서 떠 있는 높이"""
    return float((flange @ [0, 0, ac.TCP_LENGTH + tip_length(0, 1.0), 1])[2] - table)


# ---------------------------------------------------------------- 카메라와 로봇

class Catch(ac.Rig):
    first, blank = None, None                                # 옆으로 옮기기 전에 본 (윤곽, 카메라 자세). 방금 반짝여서 못 잰 (윤곽, 피할 점)
    hold = 0.0                                               # 0이면 당길 때까지 쥔다. 아니면 이만큼(초) 뒤에 놓는다

    def __init__(self, move=True):
        self.yolo, self.album = None, None
        cfg = settings.load()
        self.X, self.width = np.load(settings.path(cfg["calibration"])), float(cfg["table_width"])
        self.table = float(cfg["table_z"]) - TIP
        super().__init__()
        try:
            self.yolo = Yolo()
            self.grip = Gripper() if move else None
            self.album = os.path.join(settings.DATA_DIR, "ruler_catch", time.strftime("%m%d_%H%M%S"))
            os.makedirs(self.album, exist_ok=True)
        except BaseException:
            self.close()
            raise

    def close(self):
        for x in (self.yolo, self.ros):
            if x:
                x.close()

    def rulers(self, img):
        return [t["outline"] for t in sorted(self.yolo.find(img), key=lambda t: -t["conf"]) if t["name"] == "ruler"]

    def glance(self, C, away=None, old=None):
        """새 영상 한 장에서 (자, 못 잰 이유). 안 됐을 때 나중에 로봇 없이 되돌려 보려고 영상을 남긴다"""
        bgr, dep = self.fresh()
        plane = (C[2, :3], C[2, 3] - self.table)
        got, why, self.blank = None, UNSEEN, None
        view = (None if away is None else C[:3, :3].T @ away, plane, None if old is None else C[:3, :3].T @ (old - C[:3, 3]))
        for o in self.rulers(bgr):
            try:
                try:
                    a = look(o, dep, self.K, *view)
                except AirError as e:
                    if str(e) != BLANK:
                        raise
                    if self.first is None:
                        self.blank = self.blank or (o, front(dep, self.K, plane))
                        raise
                    a = look(o, dep, self.K, *view, known=cross(o, dep, self.K, self.first[0], np.linalg.inv(C) @ self.first[1]))
                got, why = (None, a.why) if a.why else (a, "")
            except AirError as e:
                why = str(e)
            if got:
                break
        if getattr(self, "album", None):
            name = os.path.join(self.album, f"{time.time():.2f}")
            cv2.imwrite(name + ".jpg", bgr)
            cv2.imwrite(name + ".png", np.uint16(dep), [cv2.IMWRITE_PNG_COMPRESSION, 1])
            with open(os.path.join(self.album, "log.txt"), "a") as f:
                f.write(f"{name[-13:]} {np.round(C, 4).tolist()} {why or got.grip.round(1).tolist()}\n")
        return got, why

    def measure(self, wait=30.0, away=None, times=3, old=None):
        """(잡을 자리, 방향, 사람의 점들, 깊이가 나온 비율). 로봇 좌표. 최근 3초에 times번 같아야 믿는다"""
        C, q = pose_to_mat(self.robot.posx()) @ self.X, self.robot.posj()
        when, why, t0, said = [], "", time.monotonic(), time.monotonic()
        shiny = []
        while time.monotonic() - t0 < wait:
            got, why = self.glance(C, away, old)
            now = time.monotonic()
            when = [(t, s) for t, s in when if now - t < 3.0] + ([(now, got)] if got else [])
            shiny = shiny + [self.blank] if self.blank and not when else []
            if away is None and self.first is None and len(shiny) >= 5:
                ends = np.array([np.ravel(sorted(np.round(middle(o)).tolist())) for o, _ in shiny[-5:]])
                if np.ptp(ends, axis=0).max() < STILL:
                    o, people = shiny[-1]
                    raise Blank(o, C, crowd(people @ C[:3, :3].T + C[:3, 3], q, C[:3, 3] + C[:3, 2] * LOOK))
            seen = [s for _, s in when][-times:]             # 한두 장 놓쳐도 이어서 센다
            if got and len(seen) == times and np.ptp([s.grip for s in seen], axis=0).max() < 20:
                grip = C[:3, :3] @ np.median([s.grip for s in seen], axis=0) + C[:3, 3]
                return grip, C[:3, :3] @ seen[-1].along, crowd(seen[-1].others @ C[:3, :3].T + C[:3, 3], q, grip), seen[-1].filled
            if time.monotonic() - said > 3:
                said = time.monotonic()
                log.info(why or "자가 움직입니다. 잠깐 멈춰 주세요.")
        raise Again(f"자를 재지 못했습니다: {why or '자가 계속 움직입니다'}")

    def gone(self):
        """허공에 든 자가 1초 동안 안 보일 때까지 기다린다. 책상에 내려놓아도 된다. 방금 놓은 자를 바로 다시 잡으러 가지 않게 한다"""
        C, t0 = pose_to_mat(self.robot.posx()) @ self.X, time.monotonic()
        while time.monotonic() - t0 < 1.0:
            self.state()
            if self.glance(C)[1] not in (UNSEEN, ON_TABLE):
                t0 = time.monotonic()

    def pulled(self):
        """사람이 자를 당길 때까지 쥐고 있는다"""
        if self.hold:
            return time.sleep(self.hold)
        time.sleep(3.0)                                      # 사람이 손을 떼는 동안의 힘은 세지 않는다
        base, n = self.robot.push(), 0
        while n < 5:
            self.state()
            n = n + 1 if np.linalg.norm(self.robot.push() - base) > PULL else 0
            if self.grip.width() < self.empty + THIN:        # 자가 빠져 빈손이 됐다
                return
            time.sleep(0.05)

    # ---- 움직이기
    def watch(self, start, left, limit, most):
        """명령을 보내고 끝날 때까지 상태와 힘을 본다. 이상하면 정지 명령을 보낸다"""
        base, last = self.robot.push(), left()
        t0 = moved = time.monotonic()
        try:
            start()
            while True:
                self.state()
                if np.linalg.norm(self.robot.push() - base) > most:
                    raise Stop("무언가 닿았습니다.")
                now = left()
                if now < 0.3 and not self.robot.busy():
                    return
                if abs(now - last) > 0.02:
                    last, moved = now, time.monotonic()
                elif time.monotonic() - moved > 2.5:
                    raise Stop("목표에 닿기 전에 로봇이 멈췄습니다.")
                if time.monotonic() - t0 > limit:
                    raise Stop("이동이 예상보다 오래 걸립니다.")
                time.sleep(0.01)
        except BaseException:
            self.robot.stop()
            raise

    def joint(self, q):
        far = np.abs(self.robot.posj() - q).max()
        if far > 0.1:
            self.watch(lambda: self.robot.start_joint(q, JOINT), lambda: float(np.abs(self.robot.posj() - q).max()), far / JOINT * 2 + 8, PUSH)

    def line(self, flange, speed, most):
        now = self.robot.posx()
        pose = ac.mat_to_pose(flange @ OFF, now)
        far = np.linalg.norm(np.subtract(now[:3], pose[:3]))
        if far > 0.3:
            self.watch(lambda: self.robot.start_line(pose, speed), lambda: float(np.linalg.norm(np.subtract(self.robot.posx()[:3], pose[:3]))),
                       far / speed * 2 + 8, most)

    def fingers(self, width, force, wait=6.0):
        """손가락을 움직이고, 멈춘 뒤의 폭을 돌려준다"""
        self.grip.command(width, force)
        time.sleep(0.4)
        t0, last = time.monotonic(), []
        while time.monotonic() - t0 < wait:
            last = (last + [self.grip.width()])[-4:]
            if len(last) == 4 and np.ptp(last) < 0.3:
                break
            time.sleep(0.1)
        return last[-1]

    def felt(self):
        """(그리퍼가 물건에 막혔다고 알리는지, 폭). 다 멈춘 뒤에 읽는다. 오므리는 중에 읽으면 문 것도 놓친 것으로 본다"""
        s, t0 = [0, 0], time.monotonic()
        while time.monotonic() - t0 < 4.0:
            time.sleep(0.3)
            try:
                s = self.grip.rg.get_status()
            except Exception as e:
                log.warning(f"그리퍼 상태를 읽지 못했습니다: {e}")
            if not s[0]:
                break
        return bool(s[1]), self.grip.width()


def crowd(P, q, grip):
    """로봇 자신을 뺀 점들을 2.5cm마다 하나로 줄인다. 잡을 자리에서 먼 것은 뺀다"""
    P = P[np.linalg.norm(P - grip, axis=1) < 700]
    if not len(P):
        return P
    P = P[np.unique(np.floor(P / 25).astype(int), axis=0, return_index=True)[1]]
    return P[~inside(P, q, 30)]


def torso(P, hand):
    """팔만 보일 때도 몸을 피하려고, 보이는 것 가운데 손에서 가장 먼 곳 바로 뒤에 사람이 서 있다고 본다"""
    if not len(P):
        return P
    d = (P - hand)[:, :2]
    far = np.linalg.norm(d, axis=1)
    u = d[far.argmax()] / max(far.max(), 1)
    if far.max() < 150:                                      # 손만 보여 팔의 방향을 모르면 로봇 반대쪽에 서 있다고 본다
        u = hand[:2] / max(np.linalg.norm(hand[:2]), 1)
    c = hand[:2] + u * (far.max() + 100)
    end = P[far.argmax()]                                    # 보이는 팔 끝에서 몸까지도 팔로 잇는다
    arm = end + np.linspace(0, 1, 6)[:, None] * ([*c, end[2]] - end)
    arm = (arm[:, None] + 40 * np.array([[0, 0, 1], [0, 0, -1], [u[1], -u[0], 0], [-u[1], u[0], 0]])).reshape(-1, 3)
    a, z = np.meshgrid(np.radians(np.arange(0, 360, 20)), np.arange(0, 1000, 45))
    return np.concatenate([arm, np.stack([c[0] + 130 * np.cos(a), c[1] + 130 * np.sin(a), z], -1).reshape(-1, 3)])


def yes(text):
    return input(text + " y를 누르고 Enter: ").strip().lower() == "y"


def run(c):
    c.state()
    c.tcp_ok()
    now = c.robot.posj()
    if path(now, READY, c.table) is None:
        raise Stop("지금 자세에서 준비 자세로 바로 갈 수 없습니다. 홈으로 보낸 뒤 다시 실행하세요.")
    if not yes(f"준비 자세로 갑니다(가장 많이 도는 관절 {np.abs(READY - now).max():.0f}도). 아직 자를 들지 말고 비켜 주세요."):
        return log.info("움직이지 않고 끝냅니다.")
    c.robot.set_mode(1)
    c.fingers(0, FORCE)
    c.empty = c.felt()[1]                                    # 빈손의 폭. 문 것과 견준다
    c.fingers(OPEN, 100)
    c.joint(READY)
    while True:
        log.info("흰 판 위에 자의 한쪽 끝을 잡고 가만히 들어 주세요.")
        while not catch(c):
            time.sleep(1.0)
        log.info("다음 것을 하려면 자를 치웠다가 다시 들어 주세요.")
        c.gone()


def home(c):
    c.state()
    c.tcp_ok()
    if path(c.robot.posj(), HOME, c.table) is None:
        raise Stop("지금 자세에서 홈으로 바로 갈 수 없습니다. 티치펜던트로 옮기세요.")
    if yes("홈으로 갑니다. 비켜 주세요."):
        c.robot.set_mode(1)
        c.joint(HOME)


def catch(c):
    """들고 있는 자를 잡았다가, 당기면 놓고 준비 자세로 온다. 못 하면 물러나서 False"""
    away, body_, moved = None, np.empty((0, 3)), False
    c.first = None
    try:
        while True:                                          # 가는 사이 자가 많이 움직였으면 그 앞에서 다시 맞춘다
            try:
                grip, along, near, filled = c.measure(30.0, away, 3 if moved else 4)
            except Blank as e:
                q = beside(*e.first, c.K, c.X, c.robot.posj(), c.table, e.people)
                if q is None:
                    raise Again(f"{e}. 옆으로 옮겨 볼 길도 없습니다.")
                log.info("자가 반짝여서 옆에서 한 번 더 봅니다. 가만히 들고 계세요.")
                c.first, moved = e.first, True
                body_ = e.people
                c.joint(q)
                grip, along, near, filled = c.measure(8.0, None, 3)
                near = np.concatenate([near, torso(near, grip - along * (LENGTH - 80))])
            if not moved:
                near = np.concatenate([near, torso(near, grip - along * (LENGTH - 80))])
            body_ = np.concatenate([body_, near])            # 가까이서는 안 보이는 팔과 몸도 잊지 않는다
            q, _, goal = plan(grip, along, body_, c.robot.posj(), c.table, c.width, c.X)
            log.info(f"자 끝: x {grip[0]:.0f}, y {grip[1]:.0f}, 책상 위 {(grip[2] - c.table) / 10:.0f}cm. 깊이가 나온 비율 {filled:.0%}. "
                     "갑니다. 가만히 들고 계세요.")
            moved, away = True, along
            c.joint(q)
            try:
                grip2, _, near, _ = c.measure(2.0, away, old=grip)
            except Again as e:                               # 가까우면 자가 화면을 벗어나곤 한다. 멀리서 잰 자리를 믿고 간다
                if "손이" in str(e):
                    raise
                log.info("가까이서는 자가 안 보여서 처음 잰 자리로 갑니다.")
                grip2, near = grip, body_[:0]
            body_ = np.concatenate([body_ + (grip2 - grip), near])
            goal = goal.copy()
            goal[:3, 3] += grip2 - grip                      # 조금 움직인 만큼은 들어가면서 맞춘다
            up = goal.copy()
            up[:3, 3] -= goal[:3, 2] * (ABOVE + DEEP)
            way = follow(c.robot.posj(), [up + (goal - up) * k for k in np.linspace(0, 1, 18)])
            if np.linalg.norm(grip2 - grip) < FIT and way is not None and tip_height(goal, c.table) > 15 and \
                    not any(problem(s, c.table) or gap(s, body_) < CLOSE for s in way):
                break
            log.info("자가 움직여서 다시 맞춥니다.")
    except Again as e:
        log.info(f"{e}" + (" 물러났다가 다시 합니다." if moved else ""))
        if moved:
            back(c, body_)
        return False
    c.line(goal, SLOW, TOUCH)
    c.fingers(0, FORCE)
    felt, width = c.felt()
    held = felt or width > c.empty + THIN
    log.info(f"그리퍼의 물었다는 신호 {felt}, 폭 {width:.1f}mm, 빈손 {c.empty:.1f}mm")
    if held:
        log.info(f"자를 잡았습니다(폭 {width:.0f}mm). 손을 놓으세요. 돌려받으려면 자를 당기세요.")
        c.pulled()
    else:
        log.info(f"폭이 {width:.0f}mm입니다. 놓쳤습니다. 다시 합니다.")
    c.fingers(OPEN, 100)
    c.line(up, LINE, PUSH)
    back(c, body_)
    return held


def back(c, body_):
    """준비 자세로. 왔던 길이 사람에 막혔으면 비킬 시간을 준다"""
    if path(c.robot.posj(), READY, c.table, body_) is None:
        log.info("5초 뒤 준비 자세로 돌아갑니다. 비켜 주세요.")
        time.sleep(5.0)
    c.joint(READY)


def see(c):
    grip, along, body_, filled = c.measure()
    up = np.degrees(np.arcsin(min(abs(along[2]), 1)))
    log.info(f"잡을 자리 {grip.round().tolist()}, 자의 기울기 {up:.0f}도, 깊이가 나온 비율 {filled:.0%}, 피할 점 {len(body_)}개")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("see", "run", "home"):
        return print(__doc__)
    for s in (signal.SIGINT, signal.SIGTERM):                # 스크립트에서 켜면 Ctrl+C가 무시된 채 시작될 수 있다
        signal.signal(s, signal.default_int_handler)
    c = Catch(move=sys.argv[1] != "see")
    c.hold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    try:
        {"run": run, "home": home, "see": see}[sys.argv[1]](c)
    except KeyboardInterrupt:
        log.info("사용자가 멈췄습니다.")
    except Stop as e:
        log.error(str(e))
        sys.exit(1)
    finally:
        c.close()


if __name__ == "__main__":
    main()
