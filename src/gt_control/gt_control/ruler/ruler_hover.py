#!/usr/bin/env python3
"""
쇠자 중앙의 10cm 위까지만 간다. 누르지 않는다. 손가락을 80mm 벌리고, 벌린 방향을 자의 긴 방향에 맞춘다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy, ROS_DOMAIN_ID=70)

  ros2 run gt_control ruler_hover check    자를 찾아 어디로 갈지 계산만 한다. 로봇을 움직이지 않는다.
  ros2 run gt_control ruler_hover run      자 중앙 10cm 위로 간다.

roboton과 realsense를 먼저 켠다. 영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지.
run은 그리퍼를 벌린다. TCP는 바꾸지 않는다. 멈춘 이유는 기록 폴더의 log.txt에 남는다.
"""
import json
import os
import subprocess
import sys
import time
import warnings

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_control.common import auto_calib as ac
from gt_control.common import settings
from gt_control.common.auto_calib import Stop, follow_line, pose_to_mat, tilt_deg
from gt_control.common.photo_eyes import CONTAINER
from gt_control.common.robot import Gripper, finger_reach

warnings.filterwarnings("ignore", message="Gimbal lock")   # 똑바로 아래를 볼 때 나오는 안내. 자세는 같다

log = get_logger("ruler")
HERE = settings.DATA_DIR
PUB_LOG = os.path.join(HERE, "ruler_pub.log")   # 자 인식 프로그램이 남기는 글. 계정마다 따로 둔다
INSIDE = "/tmp/gt_vision"       # 컨테이너 안에서 gt_vision 코드를 두는 곳

OPEN = 80.0                   # 벌리는 폭(mm). 더 벌리면 1mm만 달라도 높이가 1mm 가까이 바뀐다
RUBBER = 10.0                 # 손끝 고무 두께(5mm씩 2개). 그리퍼가 알려 주는 폭은 고무를 뺀 값이라, 뼈대는 이만큼 더 벌어져 있다
OPEN_FORCE = 100              # 벌릴 때 그리퍼 힘(0.1N 단위, 100 = 10N)
HOVER = 100.0                 # 벌린 손끝을 책상에서 띄우는 높이(mm)
TIP = 31.0                    # 닫힌 손끝이 TCP보다 더 나온 길이. 2026-12-24에 잰 값
TABLE_TOLERANCE = 15.0        # 카메라로 본 자 높이와 저장된 책상 높이의 허용 차이
SAME_COUNT = 8                # 이만큼 연속으로 같은 결과여야 믿는다
SAME_MM, SAME_DEG = 3.0, 1.5
WAIT = 60.0                   # 자가 안정적으로 보일 때까지 기다리는 시간(초)
REACH = (250.0, 620.0)
MAX_MOVE = 350.0              # 시작 위치에서 옆으로 갈 수 있는 거리
MAX_JOINT = (60, 60, 60, 60, 60, 110)    # 손목(6번)은 자 방향에 맞추느라 90도까지 돌 수 있다
MAX_TILT = 20.0               # 시작할 때 이만큼까지는 기울어도 된다. 자 위로 갈 때 수직으로 세운다
HAND_HEIGHT, HAND_RADIUS = 45.0, 150.0   # 목표 둘레 이 거리 안에 이보다 높은 물체가 있으면 손으로 본다
FLASH, FLASH_SUM, FLASH_BLANK = 2.0, 4.0, 0.5   # 쇠에 비친 빛: 하나의 넓이(cm2), 합친 넓이, 둘레에서 거리가 비어 있는 비율
ON_RULER, ON_RULER_MOVING, ON_AREA = 15.0, 25.0, 3.0   # 자 둘레 2cm 안에 이만큼(mm) 높은 것이 이 넓이(cm2)보다 많으면 손으로 본다
WINDOW = "ruler_hover"
KEEP_AWAY = "손을 치워 주세요"
DEPTH_LIMIT = 0.25            # 마지막으로 두 영상이 맞은 뒤 기다릴 시간(초)


def check_depth(t, dep, now, last=None):
    if dep is not None:
        last = t
    if last is None or now - last >= DEPTH_LIMIT:
        raise Stop("깊이 영상이 끊겼습니다. USB 선과 realsense 터미널을 확인하세요.")
    return last


def wait_depth(rig, clock):
    """출발 전에 컬러와 깊이가 맞는 한 장을 기다린다."""
    end = clock() + DEPTH_LIMIT
    check_stop = getattr(rig, "check_stop", None)
    web = getattr(rig, "web", None)
    cancel = getattr(rig, "cancel", None)
    while clock() < end:
        t, _, dep = rig.ros.frame()
        if web:
            if rig.blind():
                raise Stop(rig.what)
        elif cv2.waitKey(1) & 0xFF == 27:
            raise Stop("Esc를 눌러 멈췄습니다.")
        if check_stop:
            check_stop()
        now = clock()
        if now >= end:
            break
        if dep is not None and now - t < DEPTH_LIMIT:
            return t
        if web:
            delay = min(0.005, end - now)
            if cancel is None:
                time.sleep(delay)
            elif cancel.wait(delay):
                check_stop()
    raise Stop("깊이 영상이 끊겼습니다. USB 선과 realsense 터미널을 확인하세요.")


class Eyes:
    """컨테이너에서 자 인식을 켜고 결과를 받는다."""

    def __init__(self, node):
        from std_msgs.msg import Float32, String
        self.items, self.every = [], 1.0               # every초마다 한 번 찾는다. 자를 찾을 때만 0.1로 줄인다
        me = f"{os.getpid()}_{int(time.time())}"       # 앞에 켰던 인식 프로그램과 섞이지 않게
        self.pub = node.create_publisher(Float32, f"/ruler/alive_{me}", 5)
        node.create_subscription(String, f"/ruler/result_{me}", self._put, 5)
        node.create_timer(0.3, lambda: self.pub.publish(Float32(data=float(self.every))))
        self.log = open(PUB_LOG, "w")
        import gt_vision
        code = os.path.dirname(os.path.realpath(gt_vision.__file__))
        copied = subprocess.run(["docker", "cp", code + "/.", f"{CONTAINER}:{INSIDE}"], stdout=self.log, stderr=subprocess.STDOUT)
        if copied.returncode:                          # 그냥 두면 전에 넣어 둔 옛 코드가 돈다
            raise Stop(f"자 인식 코드를 컨테이너에 넣지 못했습니다. {CONTAINER} 컨테이너가 있는지 보고, {PUB_LOG}를 확인하세요.")
        self.proc = subprocess.Popen(
            ["docker", "exec", CONTAINER, "bash", "-c",
             f"source /opt/ros/jazzy/setup.bash && PYTHONPATH={os.path.dirname(INSIDE)}:$PYTHONPATH "
             f"exec python3 -B -m gt_vision.ruler_pub {me}"],
            stdout=self.log, stderr=subprocess.STDOUT)

    def _put(self, m):
        r = json.loads(m.data)
        if "size_m" in r:                              # 토픽은 m, rad이고 이 패키지 안에서는 mm, deg를 쓴다
            r["mm"] = [v * 1000 for v in r.pop("size_m")]
            r["angle"] = float(np.degrees(r.pop("angle_rad")))
        self.items = (self.items + [r])[-30:]

    def since(self, t):
        if self.proc.poll() is not None:
            raise Stop(f"자 인식 프로그램이 꺼졌습니다. docker start {CONTAINER}를 했는지 보고, {PUB_LOG}를 확인하세요.")
        return [r for r in self.items if r["shot"] > t]

    def close(self):
        self.proc.terminate()                          # 컨테이너 안쪽은 신호가 끊기면 스스로 꺼진다
        self.log.close()


class Hover(ac.Rig):
    last_depth = None
    web = None                # 창을 띄울 수 없으면 tool_shoot.Web. 영상을 브라우저로 보낸다

    def __init__(self):
        super().__init__()
        try:
            self.gripper = Gripper()
            self.eyes = Eyes(self.ros.node)
        except BaseException:
            self.ros.close()
            raise

    def close(self):
        if not self.web:
            cv2.destroyAllWindows()
        self.eyes.close()
        self.ros.close()

    def tip(self, width):
        """그 폭으로 벌렸을 때 손끝이 TCP보다 더 나온 길이. 벌릴수록 손끝이 위로 올라간다."""
        return TIP - (finger_reach(self.table_width + RUBBER) - finger_reach(width + RUBBER))

    def aside(self, angle):
        """자 가운데에서 옆으로 얼마나 비켜 갈지(mm). 여기서는 비키지 않는다."""
        return np.zeros(2)

    # ---- 준비
    def load(self):
        cfg = settings.load()
        self.X = np.load(settings.path(cfg["calibration"]))
        if self.X[2, 3] < -205:
            raise Stop("예전 캘리브레이션 파일입니다(높이가 약 4cm 틀림). 2026-12-24 결과로 바꾸세요.")
        self.table_z = float(cfg["table_z"])           # 닫힌 손끝이 책상에 닿을 때의 TCP 높이
        self.table_width = float(cfg["table_width"])
        if cfg.get("tcp") != ac.TCP_NAME or cfg.get("table_width", 99) > 5:
            raise Stop("책상 높이를 다시 재서 설정 파일(ruler_hold.yaml)의 table_z를 고쳐야 합니다")
        self.state()
        self.tcp_ok()
        self.start, self.q0 = self.robot.posx(), self.robot.posj()
        if tilt_deg(self.start) > MAX_TILT:
            raise Stop(f"그리퍼가 {tilt_deg(self.start):.0f}도 기울어 있습니다. 수직에 가깝게 세워 주세요.")
        off = np.eye(4)
        off[2, 3] = ac.TCP_LENGTH
        gap = np.linalg.norm((ac.forward(self.q0)[-1] @ off)[:3, 3] - self.start[:3])
        if gap > 3:
            raise Stop("팔이 움직이고 있습니다. 멈춘 뒤 다시 실행하세요.")
        if self.start[2] < self.table_z + HOVER + 40:  # 닫힌 손끝 기준
            raise Stop(f"팔이 너무 낮습니다. 손끝을 책상에서 {(HOVER + 40) / 10:.0f}cm 넘게 들어 올린 뒤 다시 실행하세요.")

    # ---- 보기
    def points(self, dep, u, v, T):
        """픽셀들 -> 로봇 좌표 (거리가 비어 있는 곳은 뺀다)"""
        z = dep[v, u].astype(float)
        ok = z > 100
        u, v, z = u[ok], v[ok], z[ok]
        P = np.stack([(u - self.K[0, 2]) * z / self.K[0, 0], (v - self.K[1, 2]) * z / self.K[1, 1], z], 1)
        return P @ T[:3, :3].T + T[:3, 3]

    def locate(self, r, dep, pose):
        """인식 결과 하나 -> 자 중앙(로봇 좌표)과 방향(도)"""
        T = pose_to_mat(pose) @ self.X
        zone = np.zeros(dep.shape, np.uint8)
        cv2.fillPoly(zone, [np.intp(r["box"])], 1)
        v, u = np.nonzero(cv2.dilate(zone, np.ones((25, 25), np.uint8)))   # 쇠는 거리가 비기 쉬워 둘레 바닥까지
        P = self.points(dep, u, v, T)
        if len(P) < 500:
            return None
        height = float(np.median(P[:, 2]))

        def ground(px):                                # 그 픽셀로 보이는 바닥 위의 점
            ray = T[:3, :3] @ np.linalg.inv(self.K) @ [px[0], px[1], 1.0]
            return T[:3, 3] + ray * (height - T[2, 3]) / ray[2]

        # 양 끝을 먼저 책상 위 위치로 바꾼 뒤 가운데를 구한다. 비스듬히 보면 화면에서의 중앙은 실제 중앙이 아니다(15도에서 약 2cm)
        b = np.array(r["box"], float)
        if np.linalg.norm(b[0] - b[1]) > np.linalg.norm(b[1] - b[2]):
            b = np.roll(b, -1, 0)                      # b0-b1과 b2-b3이 짧은 변이 되게
        p, q = ground((b[0] + b[1]) / 2), ground((b[2] + b[3]) / 2)
        d = q - p
        return (p + q) / 2, float(np.degrees(np.arctan2(d[1], d[0])) % 180)

    def steady(self, note="LOOKING"):
        self.eyes.every = 0.1
        try:
            return self.find_steady(note)
        finally:
            self.eyes.every = 1.0                      # 자를 다 찾았으면 다른 프로그램이 쓰게 CPU를 비워 둔다

    def find_steady(self, note):
        """팔이 멈춘 채로 자 전체가 여러 번 연속 같은 곳에 보이면 (중앙, 방향, 자 높이)를 돌려준다."""
        t0, said, last = time.time(), 0.0, "자 전체가 화면에 들어오는지 확인하세요"
        pose = self.robot.posx()
        while time.time() - t0 < WAIT:
            self.show(note)
            got = self.eyes.since(t0)[-SAME_COUNT:]
            why = None
            if got and got[-1]["state"] != "full":
                hidden = got[-1]["state"] == "part" or "unknown" in got[-1]["maybe"]
                size = f" 328mm 중 {got[-1]['mm'][0]:.0f}mm만 보입니다." if got[-1]["state"] == "part" else ""
                why = f"자가 일부만 보입니다.{size} 손이나 물건이 가리는지 보세요" if hidden else "자가 보이지 않습니다"
            elif len(got) == SAME_COUNT and all(r["state"] == "full" for r in got):
                _, dep = self.fresh()
                if np.abs(np.subtract(self.robot.posx()[:3], pose[:3])).max() > 0.3:
                    raise Stop("자를 찾는 동안 팔이 움직였습니다. 다시 실행하세요.")
                L = [self.locate(r, dep, pose) for r in got]
                if None in L:
                    why = "자까지의 거리를 잴 수 없습니다"
                else:
                    C, A = np.array([x[0] for x in L]), np.array([x[1] for x in L])
                    mid = np.median(C, 0)
                    turn = np.abs((A - A[0] + 90) % 180 - 90)
                    if np.linalg.norm(C[:, None] - C[None], axis=2).max() > SAME_MM or turn.max() > SAME_DEG:
                        why = "자가 움직이고 있습니다"
                    elif self.hand(dep, pose, mid):
                        why = self.what
                    elif self.on_ruler(dep, pose, mid, A[-1], ON_RULER):
                        why = KEEP_AWAY + " (자 위에 뭔가 있습니다)"
                    else:
                        return mid, float(A[-1]), float(np.mean([r["conf"] for r in got]))
            if why and time.time() - said > 3:
                log.info("  " + why)
                said = time.time()
            last = why or last
        raise Stop(f"확인이 끝나지 않아 움직이지 않았습니다. 마지막 이유: {last}.")

    def hand(self, dep, pose, target):
        """목표 둘레에 손처럼 높은 물체가 있는지. 화면 아래쪽은 그리퍼 자신이 보여서 뺀다."""
        h, w = dep.shape
        v, u = np.mgrid[0:int(h * 0.8):6, 0:w:6].reshape(2, -1)
        P = self.points(dep, u, v, pose_to_mat(pose) @ self.X)
        near = np.linalg.norm(P[:, :2] - target[:2], axis=1) < HAND_RADIUS
        high = P[near & (P[:, 2] > target[2] + HAND_HEIGHT)]
        if len(high) > 25:
            high = high[~self.flash(dep, pose, target, high)]
        if len(high) <= 25:
            return False
        # 무엇이 어디에 보이는지 알려 준다. 카메라 가까이 떠 있으면 손보다는 늘어진 선일 때가 많다
        T = pose_to_mat(pose) @ self.X
        q = (np.median(high, 0) - T[:3, 3]) @ T[:3, :3]
        px = (self.K @ q)[:2] / q[2]
        where = ("왼쪽" if px[0] < w / 3 else "오른쪽" if px[0] > w * 2 / 3 else "가운데") + \
                (" 위" if px[1] < h / 3 else " 아래" if px[1] > h * 2 / 3 else "")
        self.seen = tuple(int(v) for v in px)
        self.what = f"카메라 앞 {q[2] / 10:.0f}cm에 선이나 손 같은 물체가 있습니다 (화면 {where}). 카메라 선이면 묶어 주세요" \
            if q[2] < 300 else f"{KEEP_AWAY} (화면 {where}에 높은 물체가 보입니다)"
        return True

    def flash(self, dep, pose, target, high):
        """high의 점마다, 반짝이는 쇠 때문에 떠 보이는 가짜인지. 2026-12-24에 톱날이 책상 위인데 6~10cm 떠 보였다.
        작고, 화면 가장자리에 닿지 않고, 둘레의 거리가 비어 있을 때만 가짜로 본다. 손은 크고 팔이 가장자리까지 이어진다."""
        T, fake = pose_to_mat(pose) @ self.X, np.zeros(len(high), bool)
        d = dep[:int(dep.shape[0] * 0.8)].astype(float)
        h, w = d.shape
        v, u = np.mgrid[0:h, 0:w]
        ray = T[2, 0] * (u - self.K[0, 2]) / self.K[0, 0] + T[2, 1] * (v - self.K[1, 2]) / self.K[1, 1] + T[2, 2]
        seen = d > 100
        up = (seen & (T[2, 3] + ray * d > target[2] + HAND_HEIGHT)).astype(np.uint8)
        _, label, stat, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(up, cv2.MORPH_CLOSE, np.ones((15, 15))))
        q = (high - T[:3, 3]) @ T[:3, :3]
        px = np.rint(q[:, :2] / q[:, 2:] * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]).astype(int)
        of, total = label[px[:, 1].clip(0, h - 1), px[:, 0].clip(0, w - 1)], 0.0
        for k in np.unique(of[of > 0]):
            x, y, bw, bh, n = stat[k]
            area = n * (np.median(q[of == k, 2]) / self.K[0, 0]) ** 2 / 100
            if area >= FLASH or x < 8 or y < 8 or x + bw > w - 8 or y + bh > h - 8:
                continue
            blob = label == k
            around = (cv2.dilate(blob.astype(np.uint8), np.ones((13, 13))) > 0) & ~blob
            if (~seen)[around].mean() >= FLASH_BLANK:
                fake |= of == k
                total += area
        return fake if total < FLASH_SUM else np.zeros(len(high), bool)     # 여럿이면 조각난 손일 수 있다

    def on_ruler(self, dep, pose, center, angle, high):
        """자 위에 얹은 손. 손이 있어도 자가 '전체 보임'으로 나올 수 있어서 거리 영상으로 따로 본다."""
        T = pose_to_mat(pose) @ self.X
        v, u = np.mgrid[0:int(dep.shape[0] * 0.8):4, 0:dep.shape[1]:4].reshape(2, -1)
        P = self.points(dep, u, v, T) - center
        a = np.radians(angle)
        along, across = P[:, 0] * np.cos(a) + P[:, 1] * np.sin(a), P[:, 1] * np.cos(a) - P[:, 0] * np.sin(a)
        n = ((np.abs(along) < 184) & (np.abs(across) < 33) & (P[:, 2] > high)).sum()
        return n * 16 * ((T[2, 3] - center[2]) / self.K[0, 0]) ** 2 / 100 > ON_AREA

    def move(self, pose, note):
        if note.startswith("MOVING"):
            try:
                self.last_depth = wait_depth(self, time.monotonic)
            except BaseException:
                self.robot.stop()
                raise
        return super().move(pose, note)

    def show(self, note):
        """움직이는 동안 계속 불린다. 화면을 그리고, Esc나 손이 보이면 멈춘다."""
        t, bgr, dep = self.ros.frame()
        moving = note.startswith("MOVING")
        if moving:
            self.last_depth = check_depth(t, dep, time.monotonic(), self.last_depth)
        if moving and dep is not None:
            pose = self.robot.posx()
            if self.hand(dep, pose, self.target):
                raise Stop(self.what)
            if self.on_ruler(dep, pose, self.target, self.angle, ON_RULER_MOVING):
                raise Stop(f"{KEEP_AWAY} (자 위에 뭔가 있습니다)")
        img = bgr.copy()
        r = self.eyes.items[-1] if self.eyes.items else None
        if r and r["state"] != "none" and not moving:
            color = (0, 220, 0) if r["state"] == "full" else (0, 165, 255)
            cv2.polylines(img, [np.intp(r["box"])], True, color, 2)
            cv2.circle(img, tuple(int(v) for v in r["center"]), 8, (0, 0, 255), -1)
        cv2.putText(img, note + "   ESC = STOP", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        if self.web:
            self.web.show(img)
            if moving and self.blind():
                raise Stop(self.what)
            return
        cv2.imshow(WINDOW, cv2.resize(img, None, fx=0.6, fy=0.6))
        if cv2.waitKey(10) & 0xFF == 27:
            raise Stop("Esc를 눌러 멈췄습니다.")

    def blind(self):
        """브라우저로 볼 때, 보는 사람이 없는지"""
        if self.web and self.web.lost():
            self.what = "브라우저 화면이 끊겼습니다. 화면을 다시 열어 주세요"
            return True
        return False

    # ---- 계획
    def make_plan(self):
        self.load()
        log.info("자를 찾는 중입니다. 처음에는 10초쯤 걸립니다. 자에서 손을 떼 주세요.")
        self.target, angle, conf = self.steady()
        self.angle = angle
        x, y, z = self.target
        log.info(f"자 중앙: x {x:.1f}, y {y:.1f}mm / 자 높이 z {z:.1f}mm / 방향 {angle:.0f}도 / 점수 {conf:.2f}")
        table = self.table_z - TIP
        log.info(f"저장된 책상 높이로 계산한 바닥 z {table:.1f}mm (차이 {z - table:+.1f}mm)")
        if abs(z - table) > TABLE_TOLERANCE:
            raise Stop("카메라로 본 높이와 저장된 책상 높이가 다릅니다. 스펀지나 받침을 깔거나 뺐으면 "
                       "책상 높이를 다시 재서 설정 파일(ruler_hold.yaml)의 table_z를 고치세요.")
        r, side = float(np.hypot(x, y)), float(np.hypot(x - self.start[0], y - self.start[1]))
        if not REACH[0] < r < REACH[1]:
            raise Stop(f"자가 로봇 받침대에서 {r:.0f}mm에 있습니다. {REACH[0]:.0f}~{REACH[1]:.0f}mm 안에 놓아 주세요.")
        if side > MAX_MOVE:
            raise Stop(f"자가 지금 위치에서 옆으로 {side:.0f}mm 떨어져 있습니다. 팔을 자 가까이 옮겨 주세요.")
        self.goal_z = table + HOVER + self.tip(OPEN)
        a, now = np.radians(angle), pose_to_mat(self.start)
        ways = []
        for sign in (1, -1):                           # 180도 다른 두 방향 중 덜 도는 쪽
            ex, ez = sign * np.array([np.cos(a), np.sin(a), 0]), np.array([0, 0, -1.0])
            T = np.eye(4)
            T[:3, :3] = np.stack([ex, np.cross(ez, ex), ez], 1)
            T[:3, 3] = x, y, self.start[2]
            ways.append((float(np.trace(now[:3, :3].T @ T[:3, :3])), sign, T))
        T = max(ways, key=lambda w: w[:2])[2]
        T[:2, 3] += self.aside(angle)
        self.above = ac.mat_to_pose(T, self.start)
        self.goal = [*self.above[:2], self.goal_z, *self.above[3:]]
        q, a, turn = self.q0, self.start, np.zeros(6)
        for b in (self.above, self.goal):
            path = follow_line(a, b, q)
            if path is None or np.abs(np.sin(np.radians(path[:, 4]))).min() < 0.3 or \
                    not 25 < np.abs(path[:, 2]).min() <= np.abs(path[:, 2]).max() < 140:
                raise Stop("그 위치까지 팔이 안전하게 닿지 않습니다. 자나 팔의 위치를 바꿔 주세요.")
            turn = np.maximum(turn, np.abs(path - self.q0).max(0))
            q, a = path[-1], b
        if (turn > MAX_JOINT).any():
            raise Stop(f"관절이 {turn.max():.0f}도나 돌아야 합니다. 팔을 자 가까이 옮겨 주세요.")
        log.info("움직일 계획")
        log.info(f"  1. 그 자리에서 손가락을 {OPEN:.0f}mm 벌립니다. (지금 {self.gripper.width():.0f}mm)")
        log.info(f"  2. 옆으로 {side:.0f}mm 가면서 수직으로 서고, 손가락 방향을 자에 맞춥니다. (손목 회전 {turn[5]:.0f}도)")
        log.info(f"  3. 아래로 {self.start[2] - self.goal_z:.0f}mm 내려가, 손끝이 책상에서 {HOVER / 10:.0f}cm 위일 때 멈춥니다. (TCP z {self.goal_z:.1f}mm)")
        log.info(f"  다른 관절은 최대 {turn[:5].max():.0f}도, 속도는 초당 {ac.SPEED / 10:.0f}cm입니다.")

    # ---- 움직이기 (run에서만)
    def go(self):
        now = self.robot.posx()
        if np.abs(np.subtract(now[:3], self.start[:3])).max() > 1:
            raise Stop("계획을 세운 뒤 팔이 움직였습니다. 다시 실행하세요.")
        again, _, _ = self.steady("CHECK AGAIN")       # 묻는 동안 자를 옮겼을 수 있다
        if np.linalg.norm(again[:2] - self.target[:2]) > 5:
            raise Stop("계획을 세운 뒤 자가 움직였습니다. 다시 실행하세요.")
        width = self.open_fingers()
        self.goal[2] += self.tip(width) - self.tip(OPEN)   # 실제로 벌어진 폭으로 높이를 맞춘다
        self.robot.set_mode(1)
        self.move(self.above, "MOVING")
        self.move(self.goal, "MOVING DOWN")
        end = self.robot.posx()
        log.info(f"도착했습니다. 목표와의 차이 {np.hypot(end[0] - self.goal[0], end[1] - self.goal[1]):.1f}mm (로봇이 읽은 값)")
        log.info("두 손끝이 자 위에 나란히 있는지, 자 중앙에서 같은 거리인지 보세요. 자는 움직이지 마세요.")

    def open_fingers(self):
        self.gripper.command(OPEN, OPEN_FORCE)
        t0, last = time.time(), []
        while time.time() - t0 < 8:
            self.show("OPENING")
            last = (last + [self.gripper.width()])[-5:]
            if len(last) == 5 and max(last) - min(last) < 0.2 and abs(last[-1] - OPEN) < 3:
                log.info(f"손가락 폭 {last[-1]:.1f}mm")
                return last[-1]
            time.sleep(0.1)
        raise Stop(f"손가락이 {OPEN:.0f}mm로 벌어지지 않았습니다 (지금 {last[-1]:.0f}mm).")

    def back(self):
        input("다 봤으면 손을 치우고 Enter (올라가서 처음 위치로 돌아갑니다): ")
        self.move(self.above, "GOING UP")
        self.move(self.start, "GOING BACK")
        log.info("처음 위치로 돌아왔습니다.")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("check", "run"):
        return print(__doc__)
    h = Hover()
    try:
        cv2.namedWindow(WINDOW)
        h.make_plan()
        if cmd == "check":
            return log.info("계산만 했습니다. 로봇은 움직이지 않았습니다.")
        log.info("이제 로봇이 움직입니다. 자와 팔 둘레에서 손을 치우세요.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
            return log.info("움직이지 않고 끝냅니다.")
        h.go()
        h.back()
    finally:
        h.close()


def note(text):
    with open(os.path.join(HERE, "log.txt"), "a") as g:
        g.write(f"{time.strftime('%m-%d %H:%M:%S')} {' '.join([os.path.basename(sys.argv[0]), *sys.argv[1:]])} | {text}\n")


def start(f):
    """끝난 이유를 log.txt에 남기며 실행한다."""
    why = "끝까지 마침"
    try:
        f()
    except Stop as e:
        why = f"멈춤: {e}"
    except KeyboardInterrupt:
        why = "사용자가 멈췄습니다."
    except BaseException as e:
        why = f"오류: {e!r}"
        raise
    finally:
        note(why)
    if why != "끝까지 마침":
        sys.exit("\n" + why)


def cli():
    start(main)


if __name__ == "__main__":
    cli()
