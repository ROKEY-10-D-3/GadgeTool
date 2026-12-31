#!/usr/bin/env python3
"""
로봇 둘레를 카메라로 훑어 작업장의 3D 지도를 만든다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy)

  ros2 run gt_control scene_scan check       연결과 첫 화면을 확인하고, 갈 수 있는 자세를 보여 준다. 로봇은 움직이지 않는다.
  ros2 run gt_control scene_scan run         천천히 움직이며 찍는다.
  ros2 run gt_control scene_scan run --only 21,22 --with 폴더   그 번호의 자세만 찍어 지난 스캔에 합친다.
  ros2 run gt_control scene_scan calc 폴더   찍어 둔 것으로 계산만 다시 한다. 로봇이 없어도 된다.

카메라로 비어 있는 것을 확인한 곳으로만 손을 보낸다. 책상 위를 먼저 훑고, 그 결과를 보여 준 뒤 걸이판 쪽을 본다.
영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지. 그리퍼와 TCP는 바꾸지 않는다. 자세한 설명은 docs/scene_scan.md.
"""
import argparse
import json
import os
import signal
import sys
import time

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.ndimage import label
from scipy.spatial.transform import Rotation

from gt_control.common import grip, settings
from gt_control.common.auto_calib import follow_line, forward, joints_for
from gt_control.common.cloud_view import save_ply
from gt_control.common.posture import LIMIT
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import check_depth, start, wait_depth
from gt_control.common.space import AROUND, CABLE, MARGIN, NEAR, Space, TOOL_BALLS, between, body, inside
from gt_control.common.tool_shoot import HOME, HOME_WRIST, HOMES, TCP_LENGTH, WINDOW, Shoot, Web

log = get_logger("scene_scan")

QUICK = 2.5                   # 걸고 건네는 프로그램이 크게 이동할 때 SPEED에 곱하는 값
SPEED = 8.0                   # 관절 속도(도/초). 손끝은 초속 8cm쯤이다
SPIN, SWEEP = 45.0, 250.0     # 손목만 돌 때는 SPIN(도/초)까지 빨리 돈다. 단, 손과 든 공구의 어느 점도 SWEEP(mm/초)보다 빨라지지 않는 데까지
WAY_STEP = 6.0                # 지나갈 자리를 살필 관절각 간격(도)
SETTLE = 1.0                  # 멈춘 뒤 찍기 전에 기다리는 시간(초)
MAX_TURN = np.array([45, 45, 50, 100, 80, 100.0])   # 홈포즈에서 관절마다 이보다 많이 돌지 않는다(도)
AGAIN = 3                     # 이동 중 새 화면이 이만큼 잇따라 막혔을 때만 멈춘다(약 0.1초). 한 장만 깊이가 비는 헛경보를 거른다
HOLE = 0.03                   # 손이 지나갈 자리를 지나는 광선 가운데 이만큼(화면 대비) 깊이가 비면 멈춘다
EYES = 50.0                   # D435i에서 깊이를 재는 두 눈 사이의 거리(mm)
BEHIND = -600.0               # 이보다 뒤(-y)에 있는 넓은 면은 걸이판이 아니라 벽이다
SPARE = 3.0                   # 관절 한계에서 이만큼 안쪽만 쓴다(도). 한계를 넘으면 로봇이 이동을 거절한다
GOOD = (300.0, 900.0)         # 지도에 쓰는 깊이의 범위(mm). 멀수록 오차가 커진다

# 찍을 자세: 묶음, 카메라 위치(홈포즈에서 옮기는 양 x, y, z mm), 보는 방향(-y로 기울기, +x로 기울기, 도)
VIEWS = [("bench", (0, 0, 0), (0, 0)), ("bench", (0, 0, 60), (0, 0)),
         ("bench", (0, 0, 60), (15, 0)), ("bench", (0, 0, 60), (0, 18)), ("bench", (0, 0, 60), (0, -18)),
         ("bench", (90, 0, 60), (0, 0)), ("bench", (90, 0, 60), (0, 22)), ("bench", (-60, 60, 80), (0, 0)),
         ("bench", (60, 60, 80), (-15, 0)), ("bench", (0, 40, 80), (28, 0)),
         ("rack", (0, 60, 80), (40, 0)), ("rack", (0, 80, 80), (52, 0)), ("rack", (0, 100, 60), (64, 0)),
         ("rack", (100, 80, 80), (52, 0)), ("rack", (-80, 80, 80), (52, 0)), ("rack", (0, 100, 130), (52, 0)),
         # 걸이판을 마주 보고 왼쪽(+x) 끝. 옆으로 더 가면 팔에 여유가 없어 카메라만 돌린다
         ("rack", (100, 80, 80), (45, 32)), ("rack", (100, 60, 130), (60, 32)), ("rack", (100, 60, 130), (54, 42)),
         ("rack", (130, 60, 100), (60, 32)),
         # 오른쪽 위
         ("rack", (0, 100, 130), (75, 12)), ("rack", (0, 100, 130), (80, 0)), ("rack", (0, 60, 180), (80, 0))]


def camera_poses(X, views=VIEWS):
    """[(묶음, 카메라 4x4)]. X는 TCP에서 본 카메라."""
    off = np.eye(4)
    off[2, 3] = TCP_LENGTH
    home, out = forward(HOME)[-1] @ off @ X, []
    home[:3, 3] = (forward(HOMES[""])[-1] @ off @ X)[:3, 3]      # VIEWS는 원래 홈포즈의 카메라 자리에서 옮긴 거리다
    for group, shift, (side, front) in views:
        C = np.eye(4)
        C[:3, :3] = Rotation.from_euler("xy", [-side, -front], degrees=True).as_matrix() @ home[:3, :3]
        C[:3, 3] = home[:3, 3] + shift
        out.append((group, C))
    return out


def solve(C, X, q):
    """카메라가 C에 오는 관절각. 닿지 않거나 많이 돌아야 하면 None."""
    off = np.eye(4)
    off[2, 3] = TCP_LENGTH
    q = joints_for(C @ np.linalg.inv(X) @ np.linalg.inv(off), q)
    if q is None:
        return None
    turn = np.abs(q - HOME)
    if HOME_WRIST < 0:                                       # 새 홈에서는 볼 자리에서 J6을 반 바퀴 돌려 둔다(tool_pick.look_pose)
        turn[5] = min(turn[5], abs(turn[5] - 180))
    if (turn > MAX_TURN).any() or (np.abs(q) > LIMIT - SPARE).any() or abs(np.sin(np.radians(q[4]))) < 0.3 or not 25 < abs(q[2]) < 140:
        return None
    return q


class Planner:
    """아직 안 찍은 자세 가운데, 지금 지도에서 안전하게 갈 수 있는 가장 가까운 것을 고른다."""

    def __init__(self, X, views=VIEWS):
        self.todo = []
        (_, home), *poses = camera_poses(X, [VIEWS[0], *views])
        for i, (group, C) in enumerate(poses, 1):
            q = None
            for f in np.linspace(0, 1, 6):                   # 홈포즈에서 조금씩 옮겨 가며 푼다
                q = solve(mix(home, C, f), X, HOME if q is None else q)
                if q is None:
                    break
            if q is None:
                log.info(f"{i}번 자세는 팔이 닿지 않아 뺍니다.")
            else:
                self.todo.append((i, group, q))

    def next(self, space, q, group):
        """(번호, 갈 길) 또는 None. 곧바로 갈 수 없으면 홈포즈를 거친다."""
        for i, g, goal in sorted((v for v in self.todo if v[1] == group), key=lambda v: np.abs(v[2] - q).max()):
            for path in (between(q, goal), np.r_[between(q, HOME), between(HOME, goal)[1:]]):
                if space.clear(path):
                    self.todo = [v for v in self.todo if v[0] != i]
                    return i, path
        return None


def upright(T):
    """카메라 자세 T에서 찍은 사진을 바로 세우려면 시계 방향으로 90도씩 몇 번 돌리는지. 책상을 내려다볼 때는 0"""
    x, y = T[2, 0], T[2, 1]                                  # 로봇의 위쪽이 화면에서 오른쪽(x), 아래쪽(y)으로 얼마나 가는지
    if np.hypot(x, y) < 0.5:
        return 0
    return (3 if x > 0 else 1) if abs(x) > abs(y) else (2 if y > 0 else 0)


def shadow(dep, u, v, f):
    """깊이가 빈 픽셀 (u, v)가 앞 물체의 모서리에 가려 한쪽 눈만 본 자리인지. 걸이판 모서리 옆에 늘 생긴다.

    그 폭은 두 눈 사이 거리와 앞뒤 깊이로 정해진다. 가까운 손은 그보다 넓게 비므로 여기에 들지 않는다."""
    out = np.zeros(len(u), bool)
    for i, (x, y) in enumerate(zip(u, v)):
        seen = np.flatnonzero(dep[y])
        k = np.searchsorted(seen, x)
        left, right = seen[max(k - 5, 0):k], seen[k:k + 5]
        if len(left) < 5 or len(right) < 5:
            continue
        near, far = sorted((np.median(dep[y, left]), np.median(dep[y, right])))
        out[i] = near >= NEAR and right[0] - left[-1] - 1 <= 1.4 * f * EYES * (1 / near - 1 / far) + 8
    return out


def mix(A, B, f):
    T = np.eye(4)
    turn = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
    T[:3, :3], T[:3, 3] = A[:3, :3] @ Rotation.from_rotvec(turn * f).as_matrix(), A[:3, 3] * (1 - f) + B[:3, 3] * f
    return T


def reach_of(way):
    """길의 자세마다 손, 카메라, 손끝, 손끝에서 옆으로 20cm(든 공구)의 자리. (자세 수, 점 수, 3)"""
    out = []
    for q in way:
        F = forward(q)[-1]
        ends = F[:3, 3] + F[:3, 2] * (TCP_LENGTH + 30) + [[0.0] * 3, *(s * 200 * F[:3, k] for k in (0, 1) for s in (1, -1))]
        out.append(np.vstack([body(q, TOOL_BALLS)[0], ends]))
    return np.array(out)


def pace(a, b, quick):
    """관절각 a에서 b로 바로 갈 때의 관절 속도(도/초). quick이 1이면 SPEED 그대로다."""
    usual, most = SPEED * quick, float(np.abs(np.subtract(b, a)).max())
    if quick <= 1 or most < 0.5:
        return usual
    way = between(a, b, 3.0)
    mm = np.linalg.norm(np.diff(reach_of(way), axis=0), axis=2).max() / (most / (len(way) - 1))      # 1도 돌 때 가장 많이 가는 점
    return float(max(usual, min(SPIN, SWEEP / max(mm, 1e-6)) * min(quick / QUICK, 1.0)))


def corners_of(path):
    """길에서 방향이 바뀌는 곳. 로봇에는 이 점들만 차례로 보낸다."""
    d = np.diff(path, axis=0)
    turn = [i + 1 for i in range(len(d) - 1) if np.abs(d[i + 1] - d[i]).max() > 1e-6]
    return [path[i] for i in turn] + [path[-1]]


# ---------------------------------------------------------------- 결과 계산

def cloud(depth, K, T, q, step=4, near=GOOD[0]):
    """믿을 수 있는 거리의 점들(로봇 좌표)과 화면 속 자리. 로봇 자신은 뺀다."""
    v, u = np.mgrid[2:depth.shape[0]:step, 2:depth.shape[1]:step].reshape(2, -1)
    z = depth[v, u].astype(float)
    ok = (z > near) & (z < GOOD[1])
    u, v, z = u[ok], v[ok], z[ok]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]
    out = ~inside(P, q, 25)
    return P[out], np.stack([v, u], 1)[out]


def thin(P, C, size=6.0):
    """가까운 점들을 하나로 합친다."""
    _, first, of = np.unique(np.floor(P / size).astype(int), axis=0, return_index=True, return_inverse=True)
    n = np.bincount(of.ravel())
    return np.stack([np.bincount(of.ravel(), P[:, k]) / n for k in range(3)], 1), C[first]


def plane(P, ok_normal, near=6.0, tries=400):
    """가장 많은 점이 놓이는 면: (법선, 면 위의 점, 속하는 점). ok_normal(법선)이 참인 면만 본다."""
    rng, best = np.random.default_rng(0), None
    if len(P) < 300:
        return None
    small = P[rng.permutation(len(P))[:6000]]
    for _ in range(tries):
        a, b, c = small[rng.integers(len(small), size=3)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 2000:
            continue
        n /= np.linalg.norm(n)
        n = n if ok_normal(n) else -n
        if ok_normal(n):
            count = (np.abs((small - a) @ n) < near).sum()
            if best is None or count > best[0]:
                best = count, n, a
    if best is None:
        return None
    _, n, a = best
    for _ in range(3):
        on = np.abs((P - a) @ n) < near
        a = P[on].mean(0)
        m = np.linalg.svd(P[on] - a, full_matrices=False)[2][2]
        n = m if m @ n > 0 else -m
    return n, a, np.abs((P - a) @ n) < near


def biggest(P, size=20.0):
    """서로 이어진 점들 가운데 가장 큰 덩어리"""
    i = np.floor((P - P.min(0)) / size).astype(int)
    grid = np.zeros(i.max(0) + 1, int)
    np.add.at(grid, tuple(i.T), 1)
    of = label(grid > 2, np.ones((3, 3, 3)))[0][tuple(i.T)]
    return of == np.bincount(of[of > 0]).argmax() if of.any() else np.ones(len(P), bool)


def analyze(P, table):
    """책상 면, 걸이판 면, 나머지 물체의 상자"""
    found = {}
    flat = plane(P[np.abs(P[:, 2] - table) < 40], lambda n: n[2] > 0.97)
    if flat is None:
        raise Stop("책상 면을 찾지 못했습니다.")
    n, a, _ = flat
    found["bench"] = dict(height=round(float(a[2] + (n[0] * (a[0] - 450) + n[1] * a[1]) / n[2]), 1),   # 로봇 앞 45cm에서의 높이
                          tilt=round(float(np.degrees(np.arccos(min(1.0, n[2])))), 2))
    up = P[(P - a) @ n > 25]
    side = (up[:, 1] < -150) & (up[:, 1] > BEHIND)
    board = plane(up[side], lambda n: n[1] > 0.4 and abs(n[2]) < 0.9)
    if board is not None and board[2].sum() > 800:
        n, a, on = board
        Q = up[side][on]
        Q = Q[biggest(Q)]                                      # 같은 면에 우연히 놓인 사람이나 벽은 뺀다
        lo, hi = np.percentile(Q, [1, 99], axis=0)
        found["rack"] = dict(point=np.round(a, 1).tolist(), normal=np.round(n, 4).tolist(),
                             lean=round(float(np.degrees(np.arcsin(n[2]))), 1),        # 뒤로 누운 각도. 0이면 똑바로 선 것
                             low=np.round(lo, 0).tolist(), high=np.round(hi, 0).tolist())
        up = up[((up - a) @ n > 15) | (up[:, 1] > -150)]
    found["objects"] = []
    if len(up):
        size = 20.0
        i = np.floor((up - up.min(0)) / size).astype(int)
        grid = np.zeros(i.max(0) + 1, int)
        np.add.at(grid, tuple(i.T), 1)
        name, _ = label(grid > 1, np.ones((3, 3, 3)))
        of = name[tuple(i.T)]
        for k in range(1, name.max() + 1):
            Q = up[of == k]
            if len(Q) >= 40:
                found["objects"].append(dict(low=np.round(Q.min(0), 0).tolist(), high=np.round(Q.max(0), 0).tolist(), points=len(Q)))
        found["objects"].sort(key=lambda o: -o["points"])
    return found


def picture(P, C, found, file):
    """위에서 본 그림과 걸이판 쪽(-y)을 본 그림. 1픽셀이 2mm이고, 격자는 10cm다."""
    def draw(a, b, order, title, boxes):
        img = np.full((600, 800, 3), 40, np.uint8)
        k = np.argsort(order)
        x, y = (400 + a[k] / 2).astype(int), (300 - b[k] / 2).astype(int)
        for dx in (0, 1, 2):
            for dy in (0, 1, 2):
                ok = (x + dx >= 0) & (x + dx < 800) & (y + dy >= 0) & (y + dy < 600)
                img[y[ok] + dy, x[ok] + dx] = C[k][ok]
        for t in range(0, 800, 50):
            cv2.line(img, (t, 0), (t, 599), (90, 90, 90), 1)
            cv2.line(img, (0, t), (799, t), (90, 90, 90), 1)
        for (p, q), color in boxes:
            cv2.rectangle(img, (int(400 + p[0] / 2), int(300 - p[1] / 2)), (int(400 + q[0] / 2), int(300 - q[1] / 2)), color, 2)
        cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return img
    boxes = [(o["low"], o["high"], (0, 165, 255)) for o in found["objects"]]
    if "rack" in found:
        boxes.append((found["rack"]["low"], found["rack"]["high"], (0, 220, 0)))
    top = draw(P[:, 0] - 400, P[:, 1], P[:, 2], "TOP  right=+x  up=+y  center=(400,0)",
               [(((l[0] - 400, l[1]), (h[0] - 400, h[1])), c) for l, h, c in boxes])
    side = draw(P[:, 0] - 400, P[:, 2] - 300, -P[:, 1], "TOWARD RACK(-y)  right=+x  up=+z  center=(400,300)",
                [(((l[0] - 400, l[2] - 300), (h[0] - 400, h[2] - 300)), c) for l, h, c in boxes])
    cv2.imwrite(file, np.hstack([top, side]))


def calc(folder):
    """찍어 둔 폴더로 3D 지도(cloud.ply)와 요약(scene.json), 그림(scene.png)을 만든다."""
    with open(f"{folder}/views.json") as f:
        data = json.load(f)
    K, P, C = np.array(data["K"]), [], []
    for v in data["views"]:
        depth, bgr = cv2.imread(f"{folder}/{v['name']}_depth.png", -1), cv2.imread(f"{folder}/{v['name']}.png")
        p, px = cloud(depth, K, np.array(v["camera"]), v["joints"])
        P.append(p)
        C.append(bgr[px[:, 0], px[:, 1]])
    P, C = thin(np.concatenate(P), np.concatenate(C))
    found = analyze(P, data["table"])
    found["table_setting"] = round(data["table"], 1)
    with open(f"{folder}/scene.json", "w") as f:
        json.dump(found, f, indent=1)
    save_ply(f"{folder}/cloud.ply", P, C)
    picture(P, C, found, f"{folder}/scene.png")
    b = found["bench"]
    log.info(f"책상 면: 높이 {b['height']}mm (설정에서 계산한 값 {found['table_setting']}mm), 기울기 {b['tilt']}도")
    if "rack" in found:
        r = found["rack"]
        log.info(f"걸이판: x {r['low'][0]:.0f}~{r['high'][0]:.0f}, y {r['low'][1]:.0f}~{r['high'][1]:.0f}, "
                 f"z {r['low'][2]:.0f}~{r['high'][2]:.0f}mm, 뒤로 {r['lean']}도 누움")
    else:
        log.info("걸이판은 찾지 못했습니다.")
    log.info(f"그 밖에 책상 위로 솟은 것 {len(found['objects'])}개. 결과: {folder}")
    return found


# ---------------------------------------------------------------- 로봇

class Blocked(Stop):
    """치우면 이어 갈 수 있는 정지"""


class Scan(Shoot):
    """연결, 상태 확인, 이동 감시, 화면은 tool_shoot의 것을 쓴다."""
    space = None
    quick = 1.0               # 빈 곳을 크게 도는 관절 이동을 SPEED의 몇 배로 할지. 닿는 동작에는 쓰지 않는다
    area = "all"
    only, before = (), ""     # 찍을 자세의 번호(비우면 전부), 합칠 지난 스캔 폴더
    ahead = ()                # 지금 가고 있는 길에서 손이 지나갈 자리(공의 중심과 반지름)
    route = ()                  # 그 길의 관절각. ahead는 이 순서대로 자세마다 같은 수의 공이다
    watch_path = True         # 가는 길을 손목 카메라로 지켜보다 무언가 들어오면 멈춘다. 깨끗한 작업장에서 도는 흐름은 끈다
    last_depth = None
    turns = 0                 # 화면을 바로 세우려고 시계 방향으로 90도씩 돌리는 횟수
    home_first = False        # True면 시작할 때 묻지 않고 홈포즈부터 간다. 둘레는 사람이 비워 둔 것으로 본다
    max_tilt = 45             # 시작할 때 그리퍼가 이보다 기울어 있으면 움직이지 않는다(도)
    seen_at, hits = None, 0   # 마지막으로 살핀 깊이의 시각과, 잇따라 막힌 장수

    def watch(self, start, left, limit, note):
        if not len(self.ahead):
            return super().watch(start, left, limit, note)

        def go():
            self.last_depth = wait_depth(self, time.monotonic)
            start()
        self.hits = 0             # 앞 이동에서 센 것을 이어 세지 않는다
        try:
            return super().watch(go, left, limit, note)
        finally:
            self.last_depth = None

    def show(self, note, marks=(), draw=None):
        t, bgr, dep = self.ros.frame()
        if note.startswith("이동") or self.last_depth is not None:
            if self.blind():
                raise Stop(self.what)
            if len(self.ahead):
                self.last_depth = check_depth(t, dep, time.monotonic(), self.last_depth)
                depth = getattr(self.ros, "depth", None)
                at = depth[0] if isinstance(depth, tuple) else t     # t는 컬러만 새로 와도 바뀌어 같은 깊이를 두 번 세게 된다
                if dep is not None and at != self.seen_at:
                    self.seen_at, self.hits = at, self.hits + 1 if self.blocked(dep) else 0
                if self.hits >= AGAIN:
                    self.hits = 0
                    raise Blocked("손이 지나갈 자리에 무언가 들어온 것 같습니다.")
        img = np.rot90(draw(bgr.copy()) if draw else bgr.copy(), -self.turns).copy()     # 보여 줄 때만 돌린다
        img = self.pen.write(img, [(note + ("    [터미널에서 Ctrl+C = 정지]" if self.web else "    [Esc = 정지]"), 14, 8, (255, 255, 255), 28)])
        img = cv2.resize(img, None, fx=0.75, fy=0.75)
        if self.web:
            self.web.show(img)
            return 255
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(10) & 0xFF
        if key == 27:
            raise Stop("Esc를 눌러 멈췄습니다.")
        return key

    def camera(self, q):
        off = np.eye(4)
        off[2, 3] = self.length
        return forward(q)[-1] @ off @ self.X

    def blocked(self, dep):
        """앞으로 손이 지나갈 자리에 무언가 들어왔는지. 책상 면 가까이는 뺀다.

        카메라에서 28cm보다 가까운 물체는 깊이가 비어서 나온다. 그래서 그 자리를 지나는 광선이 뭉텅이로 비어도 막힌 것으로 본다."""
        q, (c, r) = self.robot.posj(), self.ahead
        if len(self.route):                                    # 지나온 자리는 뺀다. 바로 앞 자세부터 남은 길만 본다
            k = max(int(np.abs(self.route - q).max(1).argmin()) - 1, 0)
            n = k * (len(c) // len(self.route))
            c, r = c[n:], r[n:]
        T = self.camera(q)

        def hit(P):
            return (((P[:, None] - c[None]) ** 2).sum(2) < (r + 15) ** 2).any(1)
        P, _ = cloud(dep, self.K, T, q, step=14, near=100.0)
        P = P[P[:, 2] > self.table + 40]
        if len(P) and hit(P).sum() > 12:
            return True
        v, u = np.mgrid[2:dep.shape[0]:24, 2:dep.shape[1]:24].reshape(2, -1)
        empty = dep[v, u] == 0
        empty[empty] = ~shadow(dep, u[empty], v[empty], self.K[0, 0])
        ray = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones(len(u))], 1)[empty] @ T[:3, :3].T
        own, cross = np.zeros(len(ray), bool), np.zeros(len(ray), bool)
        for t in np.arange(100.0, NEAR, 30.0):
            P = T[:3, 3] + ray * t
            own, cross = own | inside(P, q, 25), cross | hit(P)
        return bool((cross & ~own).sum() > HOLE * len(u))

    def travel(self, path, note):
        """확인한 길을 관절 이동으로 간다. 관절 이동은 계산한 길 그대로 움직인다."""
        if np.abs(self.robot.posj() - path[0]).max() > 0.5:
            raise Stop("계산한 뒤 팔이 움직였습니다. 다시 실행하세요.")
        here, self.turns = path[0], upright(self.camera(path[-1]))
        for goal in corners_of(path):
            turn = np.abs(goal - here).max()
            if turn > 0.05:
                self.route = between(here, goal, WAY_STEP)       # 길에서 벗어나지 않는지는 늘 본다(reach)
                if self.watch_path:                               # 손이 지나갈 자리에 무언가 들어오는지는 켰을 때만 본다
                    swept = [body(q, TOOL_BALLS) for q in self.route]
                    self.ahead = np.concatenate([s[0] for s in swept]), np.concatenate([s[1] for s in swept])
                self.reach(goal, note)
            here = goal
        self.ahead = self.route = ()

    def reach(self, goal, note):
        """관절 이동 하나. 막혀서 멈췄으면 치운 뒤 이어 간다. 남은 길은 처음 확인한 길의 일부다."""
        paused = None

        def wait_stop():
            end = time.monotonic() + 3
            while (left := end - time.monotonic()) > 0:
                # busy()와 같은 조회지만 응답도 남은 시간만 기다린다.
                motion = self.robot.call("motion/check_motion", timeout=left, check=False)
                left = end - time.monotonic()
                if left <= 0:
                    break
                if int(motion.status) == 0:
                    return
                time.sleep(min(0.05, left))
            raise Stop("팔이 멈추지 않았습니다.")

        def position():
            q = self.robot.posj()
            if paused is not None and not np.abs(q - paused).max() <= 0.5:
                raise Stop("기다리는 동안 팔이 움직였습니다.")
            return q

        while True:
            q = position()                   # 취소 확인과 출발 사이에 응답을 기다리지 않게 먼저 본다
            if not len(self.route) or not np.abs(self.route - q).max(1).min() <= WAY_STEP:
                raise Stop("팔이 확인한 길에서 벗어났습니다.")
            turn, speed = np.abs(goal - q).max(), pace(q, goal, self.quick)
            try:
                return self.watch(lambda: self.robot.start_joint(goal, speed),
                                  lambda: (float(np.abs(self.robot.posj() - goal).max()) * 5, 0.0),
                                  turn / speed * 2 + 8, note)
            except Blocked as e:
                log.info(f"멈춤: {e}")
                wait_stop()
                paused = self.robot.posj()
                while True:
                    if self.ask("  치운 뒤 Enter = 이어서, q = 끝내기: ", "멈춤. 터미널을 보세요") in ("q", "ㅂ"):
                        raise
                    wait_stop()
                    position()
                    _, dep = self.fresh()
                    if not self.blocked(dep):
                        break
                    log.info("아직 길이 막혀 있습니다.")

    def look(self, note):
        """멈춘 자리에서 한 장 찍는다."""
        end = time.time() + SETTLE
        while time.time() < end:
            self.show(note)
        before = self.robot.posj()
        bgr, dep = self.fresh()
        q = self.robot.posj()
        if np.abs(q - before).max() > 0.05:
            raise Stop("찍는 동안 팔이 움직였습니다.")
        return bgr, np.asarray(dep).astype(np.uint16), q

    def check_empty(self):
        """공구를 쥐었으면 움직이지 않는다. 카메라는 쥔 공구와 걸린 후크를 못 봐서, 걸다 멈춘 공구를 끌고 갈 수 있다."""
        os.environ.setdefault("GT_RULER_CONFIG", settings.config_file())
        client = grip.connect()
        try:
            rg = grip.Rg2(client)
            rg.check_ready()
            width = rg.width()
            if rg.status() & grip.GRIPPED:
                raise Stop(f"그리퍼가 무언가를 쥐고 있어 움직이지 않습니다(폭 {width:.0f}mm). 후크에 걸려 있으면 손으로 받치고 gripopen으로 연 뒤, "
                           "직접교시로 빼고 다시 실행하세요.")
        finally:
            client.close()

    def go_home(self, width=grip.MAX_WIDTH):
        """어떤 자세로 멈춰 있었든 홈포즈부터 간다. 카메라로 빈 길을 보지 않고, 자리를 아는 걸이판, 후크, 책상, 제 몸에 부딪히는지만 계산한다.
        그리퍼가 빈 것을 확인한 뒤에 부른다."""
        from gt_control.rack import hang                          # hang이 이 파일을 쓰는 것들과 얽히지 않게 여기서 부른다
        from gt_control.rack.hang_run import scene_dir
        if not self.home_first:
            return
        self.leaving()
        self.load(max_tilt=180, min_tip=-np.inf)
        if np.abs(self.q_now - HOME).max() <= 0.5:
            return
        rack = hang.load(scene_dir())[0]
        sticks = hang.rods(rack)

        def room(q):
            return np.array([min(hang.gap(q, rack, sticks), *hang.finger_gap(q, width, rack, sticks)),
                             min(hang.fingers(q, width)[:, 2].min() - hang.FINGER - self.table, hang.floor_gap(q, self.table)), hang.own_gap(q)])

        def hits(way):
            """처음부터 가까웠으면 더 가까워지지만 않으면 된다."""
            low = np.minimum(room(way[0]), 12.0) - 1.0
            return [name for name, bad in zip(("걸이판", "책상", "팔"), (np.array([room(q) for q in way[1:]]) < low).any(0)) if bad]
        up, pose = 150.0 - self.height(self.now), list(self.now)
        pose[2] += up
        lift = follow_line(self.now, pose, self.q_now) if self.height(self.now) < 100 else None      # 낮으면 수직으로 먼저 올라간다
        if lift is not None and hits(np.array(lift)):
            lift = None
        way = between(self.q_now if lift is None else lift[-1], HOME)
        if why := hits(way):
            raise Stop(f"여기서 홈포즈로 가면 손이 {', '.join(why)}에 부딪힙니다. 직접교시로 떼어 놓고 다시 실행하세요.")
        if np.abs(self.robot.posj() - self.q_now).max() > 0.5:
            raise Stop("계산하는 동안 팔이 움직였습니다. 다시 실행하세요.")
        self.robot.set_mode(1)
        if lift is not None:
            self.move(pose, "이동: 수직으로 올라가기")
        turn = float(np.abs(self.robot.posj() - HOME).max())
        self.watch(lambda: self.robot.start_joint(HOME, SPEED * self.quick), lambda: (float(np.abs(self.robot.posj() - HOME).max()) * 5, 0.0),
                   turn / (SPEED * self.quick) * 2 + 8, "이동: 홈포즈부터")

    def leaving(self):
        """묻지 않고 움직이므로 물러날 틈을 준다. Ctrl+C로 그만둘 수 있다."""
        log.info("3초 뒤에 움직입니다. 홈포즈부터 갑니다. 팔에서 떨어지세요.")
        time.sleep(3)

    def begin(self, views=VIEWS):
        """움직이지 않고 첫 장을 찍어 지도를 만든다."""
        self.load(max_tilt=self.max_tilt, min_tip=100)
        self.space = Space(self.table, self.q_now)
        self.space.trust = self.home_first
        self.planner = Planner(self.X, views)
        if self.only:
            self.planner.todo = [v for v in self.planner.todo if v[0] in self.only]
        self.shots = [self.look("첫 화면 확인")]
        self.space.add(self.shots[0][1], self.K, self.camera(self.shots[0][2]), self.shots[0][2])
        hand, arm = self.space.stand(self.q_now)
        room = min(hand, arm)
        if hand < MARGIN or arm < CABLE:
            raise Stop(f"지금 자리는 둘레에 여유가 {room:.0f}mm뿐입니다. 직접교시로 책상 가운데 위로 옮긴 뒤 다시 실행하세요.")
        back = between(self.q_now, HOME)
        if not self.space.clear(back):
            raise Stop("지금 자리에서 홈포즈까지의 길이 비어 있는지 확인할 수 없습니다. 직접교시로 홈포즈 가까이 옮긴 뒤 다시 실행하세요.")
        return back

    def check(self):
        self.check_empty()
        back = self.begin()
        todo = [i for i, _, goal in self.planner.todo if self.space.clear(np.r_[back, between(HOME, goal)[1:]])]
        log.info(f"홈포즈까지 {np.abs(back[-1] - back[0]).max():.0f}도 돌면 됩니다. 계산이 닿는 자세 {len(self.planner.todo)}개, "
                 f"첫 화면만으로 갈 수 있는 자세 {todo}. 나머지는 찍어 가며 다시 확인합니다.")

    def save(self, folder):
        views = []
        for n, (bgr, dep, q) in enumerate(self.shots, 1):
            name = f"{n:02d}"
            for suffix, img in ((".png", bgr), ("_depth.png", dep)):
                file = f"{folder}/{name}{suffix}"
                try:
                    if not os.path.exists(file) and not cv2.imwrite(file, img):
                        raise Stop(f"사진을 저장하지 못했습니다: {file}")
                except cv2.error as e:
                    raise Stop(f"사진을 저장하지 못했습니다: {file}") from e
            views.append(dict(name=name, joints=q.tolist(), camera=self.camera(q).tolist()))
        path = f"{folder}/views.json"
        with open(path + ".tmp", "w") as f:
            json.dump(dict(K=self.K.tolist(), table=self.table, views=views), f, indent=1)
        os.replace(path + ".tmp", path)

    def run(self):
        self.check_empty()
        back = self.begin()
        log.info(f"로봇 둘레 {AROUND / 10:.0f}cm 안에 사람, 케이블, 물건이 없는지 보세요. 손끝은 초속 8cm쯤으로 움직입니다.")
        if self.ask("  시작하려면 Enter (끝내기 q): ", "둘레를 확인하세요") in ("q", "ㅂ"):
            return
        self.folder = os.path.join(settings.DATA_DIR, time.strftime("scene_%m%d_%H%M%S"))
        os.makedirs(self.folder)
        if self.area == "rack":
            self.shots.clear()                               # 첫 화면은 길을 확인할 때만 쓴다
        if self.before:                                       # 지난 사진은 결과에만 쓴다. 길이 비었는지는 지금 본 것으로만 판단한다
            with open(f"{self.before}/views.json") as f:
                self.shots += [(cv2.imread(f"{self.before}/{v['name']}.png"), cv2.imread(f"{self.before}/{v['name']}_depth.png", -1),
                                np.array(v["joints"])) for v in json.load(f)["views"]]
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        for group, name in (("bench", "책상 위"), ("rack", "걸이판 쪽")):
            if group == "rack" and not self.only:
                self.save(self.folder)
                calc(self.folder)
                if self.ask("  책상 위를 다 봤습니다. 걸이판 쪽을 보려면 Enter, 여기까지면 q: ", "터미널을 보세요") in ("q", "ㅂ"):
                    break
            while True:
                step = self.planner.next(self.space, self.robot.posj(), group)
                if step is None:
                    break
                i, path = step
                self.travel(path, f"이동: {name} {i}번")
                shot = self.look(f"촬영: {name} {i}번")
                self.shots.append(shot)
                self.space.add(shot[1], self.K, self.camera(shot[2]), shot[2])
                log.info(f"{name} {i}번을 찍었습니다. 막힌 곳까지 여유 {min(self.space.room(shot[2])):.0f}mm")
                self.save(self.folder)
        for i, _, _ in self.planner.todo:
            log.info(f"{i}번 자세는 비어 있는지 확인하지 못해 가지 않았습니다.")
        here = self.robot.posj()
        if self.space.clear(between(here, HOME)):
            self.travel(between(here, HOME), "이동: 홈포즈로")
        else:
            log.warning("홈포즈까지의 길에 여유가 부족해 이 자리에 멈춰 있습니다. 직접교시로 옮겨 주세요.")
        if not os.path.isfile(f"{self.folder}/views.json"):
            raise Stop("고른 자세에서 찍은 사진이 없습니다.")
        log.info("다 찍었습니다. 이제 로봇은 움직이지 않습니다.")
        calc(self.folder)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "calc" and len(sys.argv) > 2:
        calc(os.path.expanduser(sys.argv[2]))
        return
    if what not in ("check", "run"):
        sys.exit(__doc__)
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨 터미널이 닫혀도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    more = argparse.ArgumentParser(prog="scene_scan", allow_abbrev=False)
    pick = more.add_mutually_exclusive_group()
    pick.add_argument("--only", type=lambda t: tuple(int(v) for v in t.split(",")), default=())
    pick.add_argument("--area", choices=("desk", "rack", "all"))
    more.add_argument("--with", dest="before", type=os.path.expanduser, default="")
    more.add_argument("--web", action="store_true")
    more = more.parse_args(sys.argv[2:])
    if more.area in ("desk", "rack"):
        group = "bench" if more.area == "desk" else "rack"
        more.only = tuple(i for i, view in enumerate(VIEWS, 1) if view[0] == group)
    if more.before and not os.path.exists(f"{more.before}/views.json"):
        raise Stop(f"지난 스캔이 없습니다: {more.before}")
    s = Scan(settings.load())
    s.area, s.only, s.before = more.area or "all", more.only, more.before
    try:
        if "--web" in sys.argv or os.getenv("SSH_CONNECTION"):
            s.web = Web(s.ros.node)
        getattr(s, what)()
    finally:
        s.close()


def cli():
    start(main)


if __name__ == "__main__":
    cli()
