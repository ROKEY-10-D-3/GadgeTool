#!/usr/bin/env python3
"""
공구를 책상에 올려놓으면 로봇 카메라가 여러 각도와 거리에서 자동으로 사진을 찍는다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy)

  ros2 run gt_control tool_shoot plan 12     몇 바퀴를 어떻게 찍을지 보여 준다. 로봇과 카메라가 없어도 된다.
  ros2 run gt_control tool_shoot check       연결, 책상 높이, 찍을 자세를 확인한다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_shoot run 12      공구 12개를 찍는다.

SSH로 실행하면 영상 창 대신 브라우저에서 볼 주소를 알려 준다(--web을 붙이면 노트북에서도 그렇게 한다).
개수를 빼면 물어본다. 찍다가 꺼지면 run을 다시 실행해 이어서 찍는다.
영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지. 그리퍼와 TCP는 바꾸지 않는다. 자세한 설명은 docs/tool_shoot.md.
"""
import json
import math
import os
import select
import signal
import sys
import threading
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.spatial.transform import Rotation

from gt_control import settings
from gt_control.auto_calib import follow_line, forward, mat_to_pose
from gt_control.robot import OK_STATES, STATE_NAMES, Robot, Ros, Stop, pose_to_mat, tilt_deg
from gt_control.ruler_hover import check_depth, start

warnings.filterwarnings("ignore", message="Gimbal lock")
log = get_logger("tool_shoot")
TOP = os.path.join(settings.DATA_DIR, "tool_photos")
TCP_LENGTH, TIP = 208.4, 31.0  # 플랜지에서 TCP까지, TCP에서 닫힌 손끝까지(mm)
HOME = (0, 0, 90, 0, 90, 0)     # 시작 자세(관절, 도)
WINDOW = "tool_shoot"

# ---------------------------------------------------------------- 바꿔도 되는 값
PER_GROUP = 5                 # 한 번에 떨어뜨려 놓는 공구 수. 20cm가 넘는 큰 공구가 많으면 --per 3
PER_TEST = 10                 # 시험용(겹쳐 놓기) 한 바퀴에 올리는 수
DISTANCES = (340.0, 400.0, 460.0, 520.0)   # 카메라에서 책상까지(mm)
ROLLS = (-60, -30, 0, 30, 60)              # 바로 위에서 화면을 돌리는 각도
TILTS = (14.0, 25.0)                       # 비스듬히 볼 때의 기울기. 8방향에서 번갈아 쓴다
SETTLE = 0.8                  # 멈춘 뒤 찍기 전에 기다리는 시간(초)
SPEED, TURN = 70.0, 14.0      # 직선 이동 속도(mm/초, 도/초)
HOME_SPEED = 12.0             # 홈포즈로 갈 때 관절 속도(도/초)

# ---------------------------------------------------------------- 안전. 이유를 모르고 바꾸지 말 것
PUSH_LIMIT = 20.0             # 움직이는 중 이 힘(N)이 더 걸리면 멈춘다
WEB_LOST = 5.0                # 원격에서 브라우저 화면이 이만큼(초) 끊기면 멈춘다
LOW_TIP = 100.0               # 손끝이 책상에서 이보다 낮아지는 자세는 쓰지 않는다(mm)
MAX_SHIFT, MAX_JOINT, REACH = 280.0, 60.0, (250.0, 620.0)
HAND_HEIGHT, HAND_RADIUS = 45.0, 150.0          # 가운데 둘레에 이보다 높은 것이 있으면 손으로 보고 멈춘다
FLASH, FLASH_SUM, FLASH_BLANK = 2.0, 4.0, 0.5   # 쇠에 비친 빛: 하나의 넓이(cm2), 합친 넓이, 둘레에서 거리가 비어 있는 비율
SHOULDER = (120.0, 280.0)     # 카메라에 보이는 로봇 어깨의 반지름과 옆 길이(mm)
HALF = 164.0                  # 화면에 꼭 들어와야 하는 자리의 절반 길이


# ---------------------------------------------------------------- 몇 바퀴를 찍을지

def split(items, per):
    """되도록 같은 수로 나눈다. 11개를 5개씩 -> 4, 4, 3"""
    n = math.ceil(len(items) / per)
    return [items[i * len(items) // n:(i + 1) * len(items) // n] for i in range(n)]


def make_rounds(names, per=PER_GROUP):
    """[dict(name=폴더, kind=종류, tools=올릴 공구)]. 빈 책상 -> 조마다 앞면과 뒷면 -> 겹친 시험용"""
    out = [dict(name="empty", kind="empty", tools=[])]
    for i, g in enumerate(split(names, per), 1):
        out += [dict(name=f"g{i}_front", kind="front", tools=g, group=i), dict(name=f"g{i}_back", kind="back", tools=g, group=i)]
    tests = math.ceil(len(names) / PER_TEST)
    return out + [dict(name=f"test{i + 1}", kind="test", tools=names[i::tests]) for i in range(tests)]


def title(r):
    return {"empty": "빈 책상", "front": f"{r.get('group')}조 앞면", "back": f"{r.get('group')}조 뒷면", "test": "시험용"}[r["kind"]]


def how(r):
    return {"empty": "책상을 완전히 비우세요.",
            "front": "아래 공구만 창에 보이는 칸에 하나씩 눕혀 놓으세요. 서로 2cm 넘게 띄웁니다.",
            "back": "같은 공구를 그 자리에서 뒤집으세요. 벌어지거나 열리는 공구는 모양을 바꿔도 좋습니다.",
            "test": "아래 공구를 조금씩 겹치거나 가리게 놓으세요. 쌓은 높이는 4cm 아래로."}[r["kind"]]


def show_plan(rounds, shots=42):
    n = len({t for r in rounds for t in r["tools"]})
    log.info(f"공구 {n}개 -> {len(rounds)}바퀴, 사진 약 {len(rounds) * shots}장, 약 {len(rounds) * 3 + (len(rounds) - 1) * 2}분 (공구 놓는 시간 포함 어림)")
    for i, r in enumerate(rounds, 1):
        log.info(f"{i:2d}. {title(r)}" + (f" ({len(r['tools'])}개): {', '.join(r['tools'])}" if r["tools"] else ""))


# ---------------------------------------------------------------- 영상 창에 한글 쓰기

class Pen:
    def __init__(self):
        self.font = None
        try:
            from PIL import ImageFont
            for f, i in (("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 1), ("/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf", 0)):
                if os.path.exists(f):
                    self.font = {s: ImageFont.truetype(f, s, index=i) for s in (22, 28)}
                    break
        except ImportError:
            pass

    def write(self, img, items):
        """items: [(글, x, y, 색 BGR, 크기)]. 한글 글꼴이 없으면 한글을 빼고 쓴다."""
        if self.font is None:
            for s, x, y, c, _ in items:
                cv2.putText(img, s.encode("ascii", "ignore").decode().strip(), (int(x), int(y) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
            return img
        from PIL import Image, ImageDraw
        im = Image.fromarray(img[..., ::-1])
        d = ImageDraw.Draw(im)
        for s, x, y, c, size in items:
            d.text((x, y), s, font=self.font[size], fill=tuple(int(v) for v in c[::-1]), stroke_width=3, stroke_fill=(0, 0, 0))
        return np.array(im)[..., ::-1].copy()


GREEN, ORANGE, RED, WHITE = (0, 210, 0), (0, 165, 255), (60, 60, 255), (255, 255, 255)


class Web:
    """원격(SSH)에서는 영상 창 대신 브라우저로 보여 준다. 이 노트북 안에서만 열리므로 보는 쪽은 포트를 연결해서 본다."""
    PAGE = """<!doctype html><meta charset=utf-8><title>공구 촬영</title><body style="margin:0;background:#222;color:#fff;font:18px sans-serif">
<img id=i style="width:100%;max-width:1280px;display:block"><p id=t style="margin:12px">영상을 기다리는 중입니다</p><script>
const i=document.getElementById('i'),t=document.getElementById('t');const next=()=>{i.src='/frame?'+Date.now()};
i.onload=()=>{t.textContent='Enter와 정지(Ctrl+C)는 터미널에서 누르세요';setTimeout(next,100)};
i.onerror=()=>{t.textContent='영상을 기다리는 중입니다. 계속 이러면 터미널을 보세요';setTimeout(next,1000)};next()</script>"""

    def __init__(self):
        web, self.jpg, self.asked, self.made = self, None, 0.0, 0.0

        class Page(BaseHTTPRequestHandler):
            def do_GET(self):
                frame = self.path.startswith("/frame")
                if frame:
                    web.asked = time.monotonic()
                body = web.jpg if frame else web.PAGE.encode()
                self.send_response(200 if body else 503)
                self.send_header("Content-Type", "image/jpeg" if frame else "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body or b"")))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body or b"")

            def log_message(self, *a):
                pass
        for port in range(8090, 8100):
            try:
                self.server = ThreadingHTTPServer(("127.0.0.1", port), Page)
                break
            except OSError:
                continue
        else:
            raise Stop("8090~8099번 포트가 모두 쓰이고 있습니다. 켜 둔 다른 촬영 프로그램을 끄세요.")
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        log.info(f"브라우저에서 http://localhost:{port} 을 여세요. 열리지 않으면 내 PC의 새 터미널에서 "
                 f"ssh -L {port}:localhost:{port} 이름@192.168.1.32 를 먼저 실행하세요.")

    def show(self, img):
        if time.monotonic() - self.made > 0.08:
            self.made, self.jpg = time.monotonic(), cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        time.sleep(0.01)

    def lost(self):
        """보는 사람이 없는지. 탭을 닫거나 접속이 끊기면 영상을 달라는 요청이 오지 않는다."""
        return time.monotonic() - self.asked > WEB_LOST


# ---------------------------------------------------------------- 촬영

class Shoot:
    last_depth = None

    def __init__(self, cfg):
        self.cfg, self.pen, self.old, self.what = cfg, Pen(), None, ""
        self.web = None
        self.tip, self.length = TIP, TCP_LENGTH
        self.table = cfg["table_z"] - self.tip                  # 로봇 좌표에서 책상 면의 높이
        self.X = np.load(settings.path(cfg["calibration"]))
        self.ros = Ros()
        try:
            self.robot = Robot(self.ros)
            self.ros.wait_camera()
        except BaseException:
            self.ros.close()
            raise
        fx, fy, cx, cy = self.ros.K
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

    def close(self):
        try:
            if not self.web:
                cv2.destroyAllWindows()
        finally:
            self.ros.close()

    # ---- 확인
    def state(self):
        s = self.robot.state()
        if s not in OK_STATES:
            raise Stop(f"로봇 상태가 '{STATE_NAMES.get(s, s)}'입니다. 티치펜던트를 확인하세요.")

    def load(self, max_tilt, min_tip):
        """지금 팔 상태를 읽고, 움직여도 되는지 본다."""
        self.state()
        off, name = self.robot.tcp_offset(), self.robot.tcp()
        if name != self.cfg["tcp"] or abs(off[2, 3] - self.length) > 1 or np.abs(off[:2, 3]).max() > 1 \
                or np.abs(off[:3, :3] - np.eye(3)).max() > 0.01:
            raise Stop(f"TCP가 '{name}'({off[2, 3]:.1f}mm)입니다. 펜던트에서 {self.cfg['tcp']}을 선택한 뒤 다시 실행하세요.")
        self.now, self.q_now = self.robot.posx(), self.robot.posj()
        if tilt_deg(self.now) > max_tilt:
            raise Stop(f"그리퍼가 {tilt_deg(self.now):.0f}도 기울어 있습니다. 직접교시로 수직에 가깝게 세워 주세요.")
        if np.linalg.norm((forward(self.q_now)[-1] @ [0, 0, self.length, 1])[:3] - self.now[:3]) > 3:
            raise Stop("팔이 움직이고 있습니다. 멈춘 뒤 다시 실행하세요.")
        if self.height(self.now) < min_tip:
            raise Stop(f"팔이 너무 낮습니다. 손끝을 책상에서 {min_tip / 10:.0f}cm 넘게 들어 올린 뒤 다시 실행하세요.")

    def height(self, pose):
        """손끝이 책상에서 떠 있는 높이(mm)"""
        return (pose_to_mat(pose) @ [0, 0, self.tip, 1])[2] - self.table

    def look_at(self, T):
        """카메라 자세 T에서 화면 한가운데에 보이는 책상 위의 점"""
        ray = T[:3, :3] @ np.linalg.inv(self.K) @ [640, 360, 1.0]
        return T[:3, 3] + ray * (self.table - T[2, 3]) / ray[2]

    def fresh(self):
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3:
            t, bgr, dep = self.ros.frame()
            if t > t0 + 0.15 and dep is not None:
                return bgr, dep
            time.sleep(0.02)
        raise Stop("새 카메라 영상이 오지 않습니다.")

    def table_ok(self):
        """카메라로 잰 책상 높이가 설정과 맞는지. 캘리브레이션이나 table_z가 틀리면 여기서 걸린다."""
        _, dep = self.fresh()
        v, u = np.mgrid[200:520:8, 400:880:8].reshape(2, -1)
        P = self.points(dep, u, v, pose_to_mat(self.robot.posx()) @ self.X)
        if len(P) < 300:
            raise Stop("책상까지의 거리를 잴 수 없습니다. 카메라가 책상에서 35~50cm 떨어져 내려다보는지 확인하세요.")
        gap = float(np.median(P[:, 2])) - self.table
        log.info(f"카메라로 잰 책상 높이와 설정의 차이 {gap:+.1f}mm")
        if abs(gap) > 15:
            raise Stop("책상 높이가 설정과 다릅니다. 받침을 깔거나 카메라를 다시 달았으면 docs/tool_shoot.md의 '설정'을 보세요.")

    # ---- 손 검사
    def points(self, dep, u, v, T):
        """픽셀 -> 로봇 좌표. 거리가 없는 곳과 카메라에 보이는 로봇 어깨는 뺀다."""
        z = dep[v, u].astype(float)
        ok = z > 100
        u, v, z = u[ok], v[ok], z[ok]
        P = np.stack([(u - self.K[0, 2]) * z / self.K[0, 0], (v - self.K[1, 2]) * z / self.K[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]
        a = np.radians(self.robot.posj()[0])
        side, front = P[:, 1] * np.cos(a) - P[:, 0] * np.sin(a), P[:, 0] * np.cos(a) + P[:, 1] * np.sin(a)
        return P[(np.hypot(front, P[:, 2] - 134.5) > SHOULDER[0]) | (np.abs(side) > SHOULDER[1])]

    def hand(self, dep, pose, target):
        """가운데 둘레에 손처럼 높은 물체가 있는지. 화면 아래쪽은 그리퍼가 보여서 뺀다."""
        h, w = dep.shape
        v, u = np.mgrid[0:int(h * 0.8):6, 0:w:6].reshape(2, -1)
        T = pose_to_mat(pose) @ self.X
        P = self.points(dep, u, v, T)
        high = P[(np.linalg.norm(P[:, :2] - target[:2], axis=1) < HAND_RADIUS) & (P[:, 2] > target[2] + HAND_HEIGHT)]
        if len(high) > 25:
            high = high[~self.flash(dep, pose, target, high)]
        if len(high) <= 25:
            return False
        q = (np.median(high, 0) - T[:3, 3]) @ T[:3, :3]
        px = (self.K @ q)[:2] / q[2]
        where = ("왼쪽" if px[0] < w / 3 else "오른쪽" if px[0] > w * 2 / 3 else "가운데") + \
                (" 위" if px[1] < h / 3 else " 아래" if px[1] > h * 2 / 3 else "")
        self.what = f"손이나 물건이 보입니다 (화면 {where}, 카메라 앞 {q[2] / 10:.0f}cm). 치워 주세요. 카메라 선이면 묶어 주세요"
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

    # ---- 화면
    def show(self, note, marks=(), draw=None):
        """움직이는 동안 계속 불린다. 화면을 그리고, Esc나 손이 보이면 멈춘다."""
        t, bgr, dep = self.ros.frame()
        if note.startswith("이동"):
            self.last_depth = check_depth(t, dep, time.monotonic(), self.last_depth)
            if dep is not None and self.hand(dep, self.robot.posx(), self.target):
                raise Stop(self.what)
            if self.blind():
                raise Stop(self.what)
        img = draw(bgr.copy()) if draw else bgr.copy()
        img = self.pen.write(img, [(note + ("    [터미널에서 Ctrl+C = 정지]" if self.web else "    [Esc = 정지]"), 14, 8, WHITE, 28), *marks])
        img = cv2.resize(img, None, fx=0.75, fy=0.75)
        if self.web:
            self.web.show(img)
            return 255
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(10) & 0xFF
        if key == 27:
            raise Stop("Esc를 눌러 멈췄습니다.")
        return key

    def blind(self):
        if self.web and self.web.lost():
            self.what = "브라우저 화면이 끊겼습니다. 화면을 다시 열어 주세요"
            return True
        return False

    def ask(self, text, note, draw=None):
        """터미널에서 Enter를 기다리는 동안에도 영상 창을 계속 그린다."""
        print(text, end="", flush=True)
        while True:
            self.show(note, *(draw() if draw else ()))
            if select.select([sys.stdin], [], [], 0)[0]:
                return sys.stdin.readline().strip().lower()

    # ---- 자세 계획
    def pose_for(self, d, tilt, az, roll):
        cam0 = pose_to_mat(self.start) @ self.X
        t, a = np.radians([tilt, az])
        up = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
        x = cam0[:3, 0] - np.dot(cam0[:3, 0], up) * up
        x /= np.linalg.norm(x)
        C = np.eye(4)
        C[:3, :3] = np.stack([x, np.cross(-up, x), -up], 1) @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        C[:3, 3] = self.target + up * d
        return C, mat_to_pose(C @ np.linalg.inv(self.X), self.start)

    def reachable(self, path):
        return path is not None and np.abs(path - self.q0).max() <= MAX_JOINT and \
            np.abs(np.sin(np.radians(path[:, 4]))).min() > 0.3 and \
            25 < np.abs(path[:, 2]).min() <= np.abs(path[:, 2]).max() < 140

    def make_plan(self):
        """시작 위치(홈포즈)에서 갈 수 있는 자세만 고른다. 가까운 곳부터, 이웃한 자세가 이어지게."""
        cam0 = pose_to_mat(self.start) @ self.X
        self.target = self.look_at(cam0)
        self.ex = cam0[:3, 0] * [1, 1, 0] / np.linalg.norm(cam0[:2, 0])      # 화면 가로 방향(책상 위)
        ends = [self.target + s * HALF * self.ex for s in (-1, 1)]
        views = []
        for i, d in enumerate(DISTANCES):
            views += [(d, 0.0, 0, r) for r in (ROLLS if i % 2 == 0 else ROLLS[::-1])]
            views += [(d, TILTS[(k + i) % 2], a, 0) for k, a in enumerate(range(0, 360, 45))]
        self.plan, here, q = [], self.start, self.q0
        for view in views:
            C, p = self.pose_for(*view)
            uv = [self.K @ (C[:3, :3].T @ (e - C[:3, 3])) for e in ends]
            if not all(30 < a[0] / a[2] < 1250 and 30 < a[1] / a[2] < 660 for a in uv):
                continue
            if self.height(p) < LOW_TIP or not REACH[0] < np.hypot(p[0], p[1]) < REACH[1] or \
                    np.linalg.norm(np.subtract(p[:3], self.start[:3])) > MAX_SHIFT:
                continue
            path = follow_line(here, p, q)
            if self.reachable(path):
                self.plan.append((view, p, C))
                here, q = p, path[-1]
        if len(self.plan) < 25 or not self.reachable(follow_line(here, self.start, q)):
            raise Stop(f"쓸 수 있는 자세가 {len(self.plan)}개뿐입니다. HOME과 캘리브레이션을 확인하세요.")
        P = np.array([p[1][:3] for p in self.plan]) - self.start[:3]
        log.info(f"찍을 자세 {len(self.plan)}개. 홈포즈에서 움직이는 범위: 앞뒤 {P[:, 0].min():+.0f}~{P[:, 0].max():+.0f}, "
              f"좌우 {P[:, 1].min():+.0f}~{P[:, 1].max():+.0f}, 위아래 {P[:, 2].min():+.0f}~{P[:, 2].max():+.0f}mm")
        # 놓기 좋은 자리: 자세의 90% 이상에서 보이는 곳
        a, b = np.meshgrid(np.arange(-300, 301, 10.0), np.arange(-220, 221, 10.0))
        self.ey = np.cross([0, 0, -1.0], self.ex)
        G = self.target + a[..., None] * self.ex + b[..., None] * self.ey
        seen = np.mean([self.inside(self.project(C, G)) for _, _, C in self.plan], 0)
        self.zone = [G[c[:, 0, 1], c[:, 0, 0]] for c in cv2.findContours((seen >= 0.9).astype(np.uint8), 0, 1)[0] if len(c) > 5]

    def project(self, C, P):
        q = (P - C[:3, 3]) @ C[:3, :3]
        return q[..., :2] / q[..., 2:] * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]

    @staticmethod
    def inside(uv):
        return (uv[..., 0] > 8) & (uv[..., 0] < 1272) & (uv[..., 1] > 8) & (uv[..., 1] < 695)

    # ---- 놓을 자리 안내와 배치 확인
    def slots(self, n):
        """공구 n개를 놓을 칸의 가운데. 화면에서 왼쪽 위부터."""
        rows = {1: [1], 2: [1, 1], 3: [1, 1, 1], 4: [2, 2], 5: [2, 1, 2], 6: [2, 2, 2]}.get(n)
        if rows is None:
            return []
        ys = {1: [0], 2: [-55, 55], 3: [-85, 0, 85]}[len(rows)]
        return [self.target + (0 if k == 1 else (-105, 105)[i]) * self.ex + y * self.ey for k, y in zip(rows, ys) for i in range(k)]

    def blobs(self, bgr, empty):
        """빈 책상과 달라진 덩어리들. 화면 좌표의 윤곽과, 전체가 보이는 자세의 비율."""
        a, b = (cv2.GaussianBlur(cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA), (5, 5), 0).astype(int) for x in (bgr, empty))
        light = np.median(a - b, (0, 1))                         # 전체 밝기가 달라진 만큼은 뺀다
        m = (np.abs(a - b - light).max(2) > 32).astype(np.uint8)
        # 반짝이는 쇠자는 밝기가 종이와 같아지는 곳이 있다. 눈금과 모서리처럼 무늬가 새로 생긴 곳도 물건으로 본다
        e, f = (cv2.boxFilter(cv2.morphologyEx(cv2.cvtColor(cv2.resize(x, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY),
                                               cv2.MORPH_GRADIENT, np.ones((3, 3))).astype(np.float32), -1, (5, 5)) for x in (bgr, empty))
        m |= (e - f > 9).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((9, 9)))
        out, C0 = [], pose_to_mat(self.start) @ self.X
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(c) < 450:
                continue
            c = c[:, 0] * 2.0
            ray = np.c_[c, np.ones(len(c))] @ np.linalg.inv(self.K).T @ C0[:3, :3].T
            P = C0[:3, 3] + ray * ((self.table - C0[2, 3]) / ray[:, 2])[:, None]
            out.append(dict(c=c, P=P, seen=float(np.mean([self.inside(self.project(C, P)).mean() > 0.97 for _, _, C in self.plan]))))
        return out

    def guide(self, r, empty):
        """ask()가 기다리는 동안 그릴 것: 초록 자리, 칸과 공구 이름, 지금 놓인 모습에 대한 의견"""
        C0 = pose_to_mat(self.start) @ self.X
        slots = self.slots(len(r["tools"])) if r["kind"] in ("front", "back") else []
        memo = dict(t=0.0, found=[], say=("", WHITE))

        def check(bgr):
            found = self.blobs(bgr, empty)
            n, want = len(found), len(r["tools"])
            for b in found:
                b["near"] = min((np.linalg.norm(b["P"][::3, None] - o["P"][None, ::3], axis=2).min() for o in found if o is not b), default=99.0)
            if r["kind"] == "empty":
                return found, ("책상이 비었는지 보고 Enter", WHITE)
            if r["kind"] == "test":
                return found, ("조금씩 겹쳐 놓고, 초록 선 안에 모두 넣은 뒤 Enter", WHITE)
            if any(b["seen"] < 0.6 for b in found):
                return found, ("주황색은 잘리는 사진이 많습니다. 초록 선 안쪽으로 옮기세요", ORANGE)
            if any(b["near"] < 12 for b in found) or n < want:
                return found, (f"덩어리 {n}개 / 공구 {want}개. 붙은 것은 띄우고, 빠진 것이 없는지 보세요", ORANGE)
            return found, ("좋습니다. 손을 빼고 Enter", GREEN) if n == want else \
                (f"덩어리가 {n}개로 보입니다(공구 {want}개). 반짝이는 쇠는 나뉘어 보일 수 있습니다", ORANGE)

        def paint(img):
            if empty is not None and time.time() - memo["t"] > 0.7:
                memo["found"], memo["say"] = check(img)
                memo["t"] = time.time()
            for z in self.zone:
                cv2.polylines(img, [np.int32(self.project(C0, z))], True, GREEN, 3)
            for p in slots:
                box = [p + a * 82 * self.ex + b * 30 * self.ey for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                cv2.polylines(img, [np.int32(self.project(C0, np.array(box)))], True, (200, 200, 200), 1, cv2.LINE_AA)
            for b in memo["found"] if r["kind"] != "empty" else ():
                bad = b["seen"] < 0.6 or (b["near"] < 12 and r["kind"] != "test")
                cv2.polylines(img, [np.int32(b["c"])], True, ORANGE if bad else GREEN, 2)
            return img

        def items():
            marks = [(memo["say"][0], 14, 676, memo["say"][1], 28)]
            for name, p in zip(r["tools"], slots):
                u, v = self.project(C0, p - 82 * self.ex - 30 * self.ey)
                marks.append((name, u + 4, v - 28, WHITE, 22))
            return marks, paint
        return items

    # ---- 움직이기 (run에서만)
    def watch(self, start, left, limit, note):
        """이동 명령을 보내고, 끝날 때까지 화면, 상태, 힘을 본다. 이상하면 정지 명령을 보낸다."""
        base, last = self.robot.push(), left()
        t0 = moved = time.monotonic()
        try:
            if note.startswith("이동") and type(self).show is Shoot.show:  # Scan은 지나갈 길에 따라 따로 검사한다
                t, _, dep = self.ros.frame()
                self.last_depth = check_depth(t, dep, time.monotonic())
            start()
            while True:
                self.show(note)
                self.state()
                if np.linalg.norm(self.robot.push() - base) > PUSH_LIMIT:
                    raise Stop("평소보다 큰 힘이 걸렸습니다. 어딘가 닿았는지 확인하세요.")
                now = left()
                if now[0] < 0.5 and now[1] < 0.1 and not self.robot.busy():
                    return
                if np.abs(np.subtract(now, last)).max() > 0.02:
                    last, moved = now, time.monotonic()
                elif time.monotonic() - moved > 2.5:
                    raise Stop("목표에 닿기 전에 로봇이 멈췄습니다.")
                if time.monotonic() - t0 > limit:
                    raise Stop("이동이 예상보다 오래 걸립니다.")
        except BaseException:
            self.robot.stop()
            raise

    def move(self, pose, note):
        goal = pose_to_mat(pose)

        def left():
            now = pose_to_mat(self.robot.posx())
            return float(np.linalg.norm(now[:3, 3] - goal[:3, 3])), \
                float(np.degrees(np.linalg.norm(Rotation.from_matrix(now[:3, :3].T @ goal[:3, :3]).as_rotvec())))
        self.state()
        mm, deg = left()
        if mm > 0.3 or deg > 0.05:
            self.watch(lambda: self.robot.start_line(pose, SPEED, TURN), left, max(mm / SPEED, deg / TURN) * 2 + 8, note)

    def go(self, pose, note):
        """손이나 물건이 보여 멈췄으면, 치운 뒤 Enter로 같은 자세까지 이어 간다. 다른 이유의 정지는 그대로 끝낸다."""
        while True:
            try:
                return self.move(pose, note)
            except Stop as e:
                if str(e) != self.what:
                    raise
                log.info(f"멈춤: {e}")
                while True:
                    if self.ask("  치운 뒤 Enter = 이어서, q = 끝내기: ", "멈춤. 터미널을 보세요") in ("q", "ㅂ"):
                        raise
                    if self.ready():
                        break

    def ready(self):
        """손이 없는 것을 1.5초 연속 확인한다."""
        t0 = ok = time.time()
        said = 0.0
        while time.time() - ok < 1.5:
            self.show("손이 없는지 확인하는 중")
            dep = self.ros.frame()[2]
            if dep is None or self.blind() or self.hand(dep, self.robot.posx(), self.target):
                ok = time.time()
                if ok - said > 4:
                    log.info(self.what or "카메라를 기다리는 중입니다")
                    said = ok
            if time.time() - t0 > 30:
                log.info("30초 동안 화면이 비지 않았습니다.")
                return False
        return True

    def plan_home(self):
        """지금 자리에서 홈포즈까지 관절로 곧게 가도 되는지"""
        self.load(max_tilt=45, min_tip=55)
        home = np.array(HOME, float)
        F = [forward(q) for q in self.q_now + np.linspace(0, 1, 41)[:, None] * (home - self.q_now)]
        P = np.array([(f[-1] @ [0, 0, self.length + self.tip, 1])[:3] for f in F])
        elbow, turn = min(f[k][2, 3] for f in F for k in (2, 3, 4)) - self.table, np.abs(home - self.q_now).max()
        if P[:, 2].min() - self.table < 55 or elbow < 150 or np.hypot(P[:, 0], P[:, 1]).min() < 200 or turn > 100:
            raise Stop("지금 자리에서 홈포즈로 바로 가면 책상이나 로봇에 가까워질 수 있습니다. "
                       "직접교시로 손끝을 책상 앞 가운데 20cm 위쯤으로 옮긴 뒤 다시 실행하세요.")
        off = np.eye(4)
        off[2, 3] = self.length
        self.target = self.look_at(F[-1][-1] @ off @ self.X)
        log.info(f"홈포즈로 갑니다: 가장 많이 도는 관절 {turn:.0f}도, 약 {turn / HOME_SPEED + 1:.0f}초, "
              f"손끝이 가장 낮을 때 책상에서 {(P[:, 2].min() - self.table) / 10:.0f}cm")
        return home

    def go_home(self, home):
        if not self.ready():
            raise Stop("화면이 비지 않아 움직이지 않았습니다.")
        if np.abs(self.robot.posj() - self.q_now).max() > 0.5:
            raise Stop("계산한 뒤 팔이 움직였습니다. 다시 실행하세요.")
        self.robot.set_mode(1)
        turn = np.abs(self.q_now - home).max()
        self.watch(lambda: self.robot.start_joint(home, HOME_SPEED), lambda: (float(np.abs(self.robot.posj() - home).max()) * 5, 0.0),
                   turn / HOME_SPEED * 2 + 8, "이동: 홈포즈로")

    def round(self, out, r):
        """모든 자세에서 한 장씩 찍고 홈포즈로 돌아온다. 찍다 만 바퀴는 다음 장부터 찍는다."""
        poses, n = read(f"{out}/partial.json") or [], len(self.plan)
        for i, (view, p, _) in enumerate(self.plan, 1):
            if i <= len(poses):
                continue
            self.go(p, f"이동 {i}/{n}")
            end = time.time() + SETTLE                           # 흔들림이 멎고 밝기가 맞을 때까지
            while time.time() < end:
                self.show(f"촬영 {i}/{n}")
            bgr, dep = self.fresh()
            cv2.imwrite(f"{out}/{i:02d}.png", bgr)
            cv2.imwrite(f"{out}/{i:02d}_depth.png", dep)
            poses.append(dict(view=view, pose=self.robot.posx()))
            write(f"{out}/partial.json", poses)
            log.info(f"{i}/{n}")
        self.go(self.start, "이동: 홈포즈로")
        write(f"{out}/poses.json", dict(poses=poses, K=self.K.tolist(), table=self.table, tools=r["tools"], kind=r["kind"],
                                        slots=[s.tolist() for s in self.slots(len(r["tools"]))] if r["kind"] in ("front", "back") else []))
        os.remove(f"{out}/partial.json")                         # poses.json이 있으면 다 찍은 것이다
        log.info("한 바퀴를 마쳤습니다.")

    def run(self, rounds, top):
        """rounds를 차례로 찍는다. self.old가 있으면 멈춘 곳부터."""
        first = bool(self.old)
        for n, r in enumerate(rounds, 1):
            out = f"{top}/{r['name']}"
            if os.path.exists(f"{out}/poses.json"):
                continue
            os.makedirs(out, exist_ok=True)
            done = len(read(f"{out}/partial.json") or [])
            log.info(f"[{n}/{len(rounds)} {title(r)}] " + (f"{done}장까지 찍었습니다. 놓인 것을 건드리지 말고 이어 찍습니다." if done else how(r)))
            if r["tools"] and not done:
                log.info("올릴 공구: " + ", ".join(r["tools"]))
            at_start = np.abs(np.subtract(self.robot.posx()[:3], self.start[:3])).max() < 1
            empty = cv2.imread(f"{top}/home.png") if at_start and not done and r["tools"] else None
            draw = self.guide(r, empty) if at_start and not done else None
            if self.ask("  손을 뺀 뒤 Enter (끝내기 q): ", f"{n}/{len(rounds)} {title(r)}", draw) in ("q", "ㅂ"):
                log.info("여기서 끝냅니다. 다시 run을 실행하면 이어서 찍을 수 있습니다.")
                return
            while not self.ready():
                if self.ask("  치운 뒤 Enter (끝내기 q): ", "손이나 물건을 치워 주세요") in ("q", "ㅂ"):
                    return
            if first:                                            # 멈춘 자리에서 이어 갈 때, 가는 길을 확인한다
                goal = self.plan[done][1] if 0 < done < len(self.plan) else self.start
                if np.abs(np.subtract(self.robot.posx()[:3], self.now[:3])).max() > 1:
                    raise Stop("프로그램을 켠 뒤 팔이 움직였습니다. 다시 실행하세요.")
                if self.height(self.now) < LOW_TIP - 5 or not self.reachable(follow_line(self.now, goal, self.q_now)):
                    raise Stop("지금 팔 위치에서 이어 찍을 자세까지 안전하게 갈 수 없습니다. 직접교시로 책상 가운데 위로 옮긴 뒤 다시 실행하세요.")
                self.go(goal, "이동")
                first = False
            elif not done and np.abs(np.subtract(self.robot.posx()[:3], self.start[:3])).max() > 1:
                raise Stop("팔이 홈포즈에 있지 않습니다. 다시 실행하세요.")
            if r["kind"] == "empty" and not done:
                cv2.imwrite(f"{top}/home.png", self.fresh()[0])  # 다음 바퀴부터 배치를 확인하는 기준
            self.round(out, r)
        log.info(f"모두 찍었습니다. 로봇은 홈포즈에 있습니다.\n저장한 곳: {top}")


# ---------------------------------------------------------------- 파일

def read(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)


def write(path, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(path + ".tmp", path)                              # 쓰다가 꺼져도 앞의 기록이 남게


def unfinished(top):
    """가장 최근 촬영이 끝나지 않았으면 그 기록"""
    days = sorted(d for d in (os.listdir(top) if os.path.isdir(top) else []) if os.path.exists(f"{top}/{d}/session.json"))
    if days:
        s = read(f"{top}/{days[-1]}/session.json")
        if not all(os.path.exists(f"{top}/{days[-1]}/{r['name']}/poses.json") for r in s["rounds"]):
            return s


def ask_names(n):
    """공구 개수와 이름을 받는다."""
    while not n:
        s = input("공구가 몇 개인가요? ").strip()
        n = int(s) if s.isdigit() and int(s) > 0 else 0
    log.info(f"공구 {n}개의 이름을 쉼표로 구분해 적으세요. 예: 망치, 커터칼, 자\n그냥 Enter를 누르면 공구1, 공구2 ... 로 정합니다.")
    while True:
        names = [s.strip() for s in input("이름: ").split(",") if s.strip()] or [f"공구{i}" for i in range(1, n + 1)]
        if len(names) == n and len(set(names)) == n:
            return names
        log.info(f"이름이 {len(set(names))}가지입니다. 서로 다른 이름 {n}개를 적어 주세요.")


def main():
    args = sys.argv[1:]
    web = "--web" in args or bool(os.getenv("SSH_CONNECTION")) or not os.getenv("DISPLAY")
    args = [a for a in args if a != "--web"]
    per = PER_GROUP
    if "--per" in args:
        i = args.index("--per")
        per = int(args[i + 1]) if i + 1 < len(args) and args[i + 1].isdigit() else 0
        del args[i:i + 2]
        if not 1 <= per <= 6:
            sys.exit("--per는 1~6으로 정하세요.")
    cmd, n = (args + [""])[0], int(args[1]) if len(args) > 1 and args[1].isdigit() else 0
    if cmd not in ("plan", "check", "run"):
        return print(__doc__)
    if cmd == "plan":
        return show_plan(make_rounds([f"공구{i}" for i in range(1, (n or 5) + 1)], per))
    cfg = settings.load()
    top = TOP
    old = unfinished(top) if cmd == "run" else None
    if old and input(f"찍다 만 기록({old['day']})이 있습니다. 이어서 찍으려면 Enter, 새로 찍으려면 n: ").strip().lower() in ("n", "ㅜ"):
        old = None
    rounds = old["rounds"] if old else make_rounds(ask_names(n), per) if cmd == "run" else None
    if rounds:
        show_plan(rounds)
    for k in (signal.SIGHUP, signal.SIGTERM):                    # 접속이 끊겨 터미널이 닫혀도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    s = Shoot(cfg)
    try:
        if cmd == "run" and web:
            s.web = Web()
        elif cmd == "run":
            cv2.namedWindow(WINDOW)
        if cmd == "check":
            s.load(max_tilt=45, min_tip=55)
            s.table_ok()
            off = np.eye(4)
            off[2, 3] = s.length
            s.q0 = np.array(HOME, float)
            s.start = mat_to_pose(forward(s.q0)[-1] @ off, [0, 0, 0, 0, 180, 0])
            s.make_plan()
            return log.info("모두 정상입니다. 로봇은 움직이지 않았습니다.")
        if old:
            s.old = old
            s.load(max_tilt=27, min_tip=90)                      # 찍던 자세는 25도까지 기울고 손끝이 10cm까지 내려가 있다
            s.start, s.q0 = old["start"], np.array(old["q0"])
            s.make_plan()
            if len(s.plan) != len(old["plan"]) or not np.allclose([p[1] for p in s.plan], old["plan"], atol=0.01):
                raise Stop("멈추기 전과 계획이 달라 이어 찍을 수 없습니다. 다시 실행해서 n을 고르세요.")
        else:
            home = s.plan_home()
        log.info("이제부터 로봇이 움직입니다. 팔 둘레를 비우세요.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() not in ("y", "ㅛ"):
            return log.info("움직이지 않고 끝냅니다.")
        if old:
            s.robot.set_mode(1)
        else:
            s.go_home(home)
            s.load(max_tilt=5, min_tip=LOW_TIP)
            s.table_ok()
            s.start, s.q0 = s.now, s.q_now
            s.make_plan()
        day = old["day"] if old else time.strftime("%Y%m%d_%H%M%S")
        if not old:
            os.makedirs(f"{top}/{day}")
            write(f"{top}/{day}/session.json", dict(day=day, rounds=rounds, start=list(s.start), q0=[float(v) for v in s.q0],
                                                    plan=[list(p[1]) for p in s.plan]))
        s.run(rounds, f"{top}/{day}")
    finally:
        s.close()


def cli():
    start(main)


if __name__ == "__main__":
    cli()
