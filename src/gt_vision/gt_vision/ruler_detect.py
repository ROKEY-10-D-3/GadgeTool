#!/usr/bin/env python3
"""쇠자 인식 시험 프로그램 (로봇을 움직이는 명령은 없음)

RealSense 컬러 영상에서 자를 찾아 윤곽, 중앙, 각도를 보여 주고
키를 누를 때마다 사진과 결과를 저장해 인식률을 센다.
ultralytics가 깔린 yolo-detection 컨테이너 안에서 실행한다.

  python3 -m gt_vision.ruler_detect              카메라로 시험
  python3 -m gt_vision.ruler_detect --images 폴더   저장된 사진으로 다시 확인

모델 파일은 저장소에 없다. GT_MODEL_DIR 폴더에 둔다(docs/ruler_hold.md).
"""
import argparse
import csv
import datetime
import glob
import math
import os
import sys
import threading
import time

import cv2
import numpy as np
from rclpy.logging import get_logger

log = get_logger("ruler_detect")
MODEL_DIR = os.path.expanduser(os.getenv("GT_MODEL_DIR", "/yolo_train/ruler_test"))

# ---------------------------------------------------------------- 자주 바꾸는 값
RULER_LENGTH = 328.0          # 자 전체 길이(mm). 휴대폰 사진의 눈금으로 다시 잰 값 (전에는 312)
RULER_WIDTH = 26.0            # 자 폭(mm). 25에서 바꿈. 저장된 사진 90장의 결과는 같았다
MODEL = "yoloe-26m-seg.pt"
CONF = 0.20                   # YOLOE 점수가 이보다 낮으면 버림 (v2: 0.03 -> 0.20, 구석의 다른 물건을 0.06점으로 착각해서)
IMGSZ = (640, 960)            # 두 크기로 찾는다. 자가 가까우면 960은 끝을 놓치고, 멀면 640이 놓친다 (전에는 960만)
RULER_WORDS = ["ruler", "metal ruler", "steel ruler"]
OTHER_WORDS = []              # v2: 비움. "cutter knife"가 자를 0.90점으로 가로채 자(0.85점)가 사라졌다
TOOL_MODEL = "yolov8n_tools_0122.pt"   # v3: 교수님 공구 모델(drill, hammer, pliers, screwdriver, wrench). ""로 두면 쓰지 않음
TOOL_CONF = 0.5               # 교수님 코드와 같은 기준
TOOL_IMGSZ = 640
TOOL_OVERLAP = 0.5            # 자 후보의 네모와 공구 박스가 이만큼(IoU) 같아야 같은 물건으로 본다. 손까지 크게 잡힌 박스는 무시
OUR_MODEL = "tools12_s17.pt"    # 우리 공구 10개(+너트 플레이트, 볼트)로 학습한 모델(docs/tool_model.md). 이 파일이 있으면 YOLOE 대신 쓴다. ""로 두면 쓰지 않음
OUR_CONF = 0.35
PARTIAL_CONF = 0.55           # v3: 짧게 보이는(주황색) 자는 이 점수 이상만 인정하고, 아니면 "모름"
GOAL = 95                     # 이 인식률(%) 이상이면 추가 학습 없이 사용

COLOR_TOPIC = "/camera/color/image_raw"
DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/color/camera_info"
KST = datetime.timezone(datetime.timedelta(hours=9))
GREEN, ORANGE, RED, WHITE, BLUE = (0, 220, 0), (0, 165, 255), (0, 0, 255), (255, 255, 255), (255, 160, 0)


# ---------------------------------------------------------------- 자 찾기

def distance_mm(mask, depth):
    """자까지의 거리(mm). 쇠는 반사 때문에 거리가 비기 쉬워 자 둘레의 바닥까지 함께 본다."""
    if depth is None:
        return None
    near = cv2.dilate(mask, np.ones((25, 25), np.uint8)) > 0
    d = depth[near]
    d = d[(d > 100) & (d < 2000)]
    return float(np.median(d)) if d.size > 200 else None


def real_length(mask, depth, fx, center, angle, px):
    """비스듬히 봐도 맞는 자 길이(mm). 자 둘레 바닥의 기울기를 구해 양 끝의 실제 위치 사이를 잰다. 못 구하면 None.
    평면은 (1/거리)가 화면 좌표에 대해 직선으로 변하는 성질을 쓴다."""
    v, u = np.nonzero(cv2.dilate(mask, np.ones((61, 61), np.uint8)))
    v, u = v[::7], u[::7]
    d = depth[v, u].astype(float)
    ok = (d > 100) & (d < 2000)
    if ok.sum() < 300:
        return None
    x, y, d = u[ok] - mask.shape[1] / 2, v[ok] - mask.shape[0] / 2, d[ok]
    A, keep = np.c_[x, y, np.ones(len(x))] / [1000, 1000, 1], np.abs(d - np.median(d)) < 60
    for limit in (15, 8, 8):                           # 바닥에서 벗어난 점(손, 볼트)은 빼고 다시 맞춘다
        if keep.sum() < 300 or keep.mean() < 0.6:
            return None
        k = np.linalg.lstsq(A[keep], 1 / d[keep], rcond=None)[0]
        fit = A @ k
        if fit.min() <= 0:
            return None
        keep = np.abs(1 / fit - d) < limit
    if keep.mean() < 0.6 or np.hypot(k[0], k[1]) / 1000 * fx / k[2] > np.tan(np.radians(25)):
        return None
    t = math.radians(angle)
    ends = []
    for side in (-0.5, 0.5):
        ex = center[0] + side * px * math.cos(t) - mask.shape[1] / 2
        ey = center[1] + side * px * math.sin(t) - mask.shape[0] / 2
        z = 1 / (k @ [ex / 1000, ey / 1000, 1])
        ends.append(np.array([ex * z / fx, ey * z / fx, z]))
    return float(np.linalg.norm(ends[1] - ends[0]))


def measure(mask, depth, fx):
    """윤곽 -> 중앙, 각도, 크기. 자로 볼 수 없으면 why에 이유가 들어간다."""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    # 손에 가려 두 조각이 된 자도 하나로 보도록, 큰 조각들을 합쳐서 잰다
    big = max(cv2.contourArea(c) for c in cs)
    if big < 200:
        return None
    pts = np.vstack([c for c in cs if cv2.contourArea(c) >= big * 0.15])
    (cx, cy), (a, b), ang = cv2.minAreaRect(pts)
    if a < b:
        a, b, ang = b, a, ang + 90
    ang = (ang + 90) % 180 - 90                        # -90 ~ 90도, 화면 가로가 0도
    m = dict(contour=max(cs, key=cv2.contourArea), center=(cx, cy), angle=ang, px=(a, b),
             box=cv2.boxPoints(((cx, cy), (a, b), ang)), dist=distance_mm(mask, depth),
             mm=None, partial=False, why="")
    if m["dist"] and fx:
        m["mm"] = (real_length(mask, depth, fx, (cx, cy), ang, a) or a * m["dist"] / fx, b * m["dist"] / fx)
        length, width = m["mm"]
        if not RULER_WIDTH * 0.6 < width < RULER_WIDTH * 1.6:
            m["why"] = "width"
        elif length > RULER_LENGTH * 1.15:
            m["why"] = "too long"
        elif length < RULER_LENGTH * 0.35:
            m["why"] = "too short"
        m["partial"] = length < RULER_LENGTH * 0.94
    else:                                              # 거리를 모르면 길쭉한 정도만 본다
        ratio, real = a / max(b, 1), RULER_LENGTH / RULER_WIDTH
        if not real * 0.35 < ratio < real * 1.6:
            m["why"] = "shape"
        m["partial"] = ratio < real * 0.85
    return m


def trim(mask):
    """v2: 자에 붙어 함께 잡힌 볼트 등을 잘라 낸다. 긴 방향으로 폭을 재서 보통 폭보다 많이 넓은 곳을 뺀다."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return mask
    p = np.stack([xs, ys], 1).astype(np.float32)
    keep = np.ones(len(p), bool)
    for _ in range(3):
        c = p[keep].mean(0)
        axis = np.linalg.svd(np.cov((p[keep] - c).T))[0][:, 0]
        u, v = (p - c) @ axis, (p - c) @ np.array([-axis[1], axis[0]])
        k = np.floor(u - u.min()).astype(int)
        lo, hi = np.full(k.max() + 1, np.inf), np.full(k.max() + 1, -np.inf)
        np.minimum.at(lo, k, v)
        np.maximum.at(hi, k, v)
        w = hi - lo + 1
        ok = np.isfinite(w)
        if ok.sum() < 20:
            return mask
        usual = np.median(w[ok])
        lo, hi, w = lo[ok], hi[ok], w[ok]
        mid = np.median(((hi + lo) / 2)[w < usual * 1.2])
        keep = np.abs(v - mid) <= usual * 0.6
    out = np.zeros_like(mask)
    out[ys[keep], xs[keep]] = 1
    return out


def by_edges(bgr, mask, depth, fx):
    """v2: 윤곽이 종이로 번졌을 때, 그 안에서 자 폭만큼 떨어진 나란한 두 모서리를 찾아 자 모양을 다시 만든다."""
    dist = distance_mm(mask, depth)
    if not dist or not fx:
        return None
    wide, long = RULER_WIDTH * fx / dist, RULER_LENGTH * fx / dist        # 자의 폭과 길이(픽셀)
    zone = cv2.dilate(mask, np.ones((31, 31), np.uint8))
    lines = cv2.createLineSegmentDetector().detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))[0]
    if lines is None:
        return None
    q = lines.reshape(-1, 4)
    mx = np.clip((q[:, 0] + q[:, 2]) / 2, 0, mask.shape[1] - 1).astype(int)
    my = np.clip((q[:, 1] + q[:, 3]) / 2, 0, mask.shape[0] - 1).astype(int)
    size = np.hypot(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    ok = (zone[my, mx] > 0) & (size > wide * 0.6)
    q, size = q[ok], size[ok]
    if len(q) < 2:
        return None
    ang = np.degrees(np.arctan2(q[:, 3] - q[:, 1], q[:, 2] - q[:, 0])) % 180
    best = (0, None)
    for a in ang[np.argsort(-size)[:12]]:                                 # 긴 선의 방향을 차례로 시험
        near = np.abs((ang - a + 90) % 180 - 90) < 2.5
        g = q[near]
        t = math.radians(a)
        d, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        u = np.sort(np.stack([g[:, :2] @ d, g[:, 2:] @ d], 1), 1)
        v = (g[:, :2] @ n + g[:, 2:] @ n) / 2

        def side(at):                                                     # 한 모서리에서 선이 이어진 구간
            on = np.abs(v - at) < wide * 0.12
            line = np.zeros(int(u.max() - u.min()) + 2, bool)
            for x, y in u[on] - u.min():
                line[int(x):int(y) + 1] = True
            return line

        for v1 in np.unique(np.round(v)):
            one = side(v1)
            if one.sum() < long * 0.4:
                continue
            for v2 in np.unique(np.round(v[(v > v1 + wide * 0.8) & (v < v1 + wide * 1.3)])):
                two = side(v2)
                score = min(one.sum(), two.sum())
                if score >= long * 0.4 and score > best[0]:
                    e = np.nonzero(one | two)[0] + u.min()
                    best = (score, [d * x + n * y for x, y in ((e[0], v1), (e[-1], v1), (e[-1], v2), (e[0], v2))])
    if best[1] is None:
        return None
    out = np.zeros_like(mask)
    cv2.fillPoly(out, [np.intp(np.round(best[1]))], 1)
    return out


class Finder:
    def __init__(self):
        import torch
        from ultralytics import YOLO, YOLOE
        self.device = 0 if torch.cuda.is_available() else "cpu"
        log.info("그래픽카드 사용: " + ("예" if self.device == 0 else "아니요 (느릴 수 있습니다)"))
        self.model = YOLOE(MODEL)
        self.model.set_classes(RULER_WORDS + OTHER_WORDS)
        self.tool_model = YOLO(TOOL_MODEL) if TOOL_MODEL else None
        self.tools = []                                # 마지막 사진에서 찾은 공구 [(이름, 점수, (x1, y1, x2, y2))]

    def find_tools(self, bgr):
        if self.tool_model is None:
            return []
        b = self.tool_model.predict(bgr, conf=TOOL_CONF, imgsz=TOOL_IMGSZ, device=self.device, verbose=False)[0].boxes
        return [(self.tool_model.names[int(c)], s, tuple(int(v) for v in xy))
                for c, s, xy in zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.tolist())]

    def doubt(self, m, shape):
        """v3: 크기 검사를 통과한 자 후보를 공구 모델 결과와 맞춰 본다. 자로 믿을 수 없으면 이유를 돌려준다."""
        if not m["partial"]:                           # 자 전체 길이가 보이면 공구일 수 없다(공구가 더 짧다)
            return ""
        h, w = shape
        ax1, ay1 = np.clip(m["box"].min(0), 0, (w, h))
        ax2, ay2 = np.clip(m["box"].max(0), 0, (w, h))
        for name, _, (x1, y1, x2, y2) in self.tools:
            both = max(0, min(ax2, x2) - max(ax1, x1)) * max(0, min(ay2, y2) - max(ay1, y1))
            if both >= TOOL_OVERLAP * ((ax2 - ax1) * (ay2 - ay1) + (x2 - x1) * (y2 - y1) - both):
                return name
        return "unknown" if m["conf"] < PARTIAL_CONF else ""

    def find(self, bgr, depth=None, fx=None):
        """(찾은 자 또는 None, 크기 검사에서 탈락한 후보들)"""
        good, bad = [], []
        self.tools = self.find_tools(bgr)
        for size in IMGSZ:
            r = self.model.predict(bgr, conf=CONF, imgsz=size, retina_masks=True, agnostic_nms=False,
                                   device=self.device, verbose=False)[0]
            if r.masks is not None:
                self.sort_out(r, bgr, depth, fx, good, bad)
        # v2: 같은 자를 단어마다 따로 찾게 두고(윤곽이 종이로 번진 후보가 섞임), 전체가 보이는 것 중 점수가 높은 것을 고른다
        # 전체가 보이는 것이 여럿이면 길이가 실제 자에 가장 가까운 것을 쓴다. 끝이 잘리면 중앙도 틀어진다
        full = [m for m in good if not m["partial"] and m["mm"]]
        best = min(full, key=lambda m: abs(m["mm"][0] - RULER_LENGTH)) if full else \
            max(good, key=lambda m: (not m["partial"], m["conf"]), default=None)
        if best:                                       # 고른 자와 겹치는 탈락 후보는 화면에 그리지 않는다
            bad = [b for b in bad if cv2.pointPolygonTest(b["box"], best["center"], False) < 0]
        return best, bad

    def sort_out(self, r, bgr, depth, fx, good, bad):
        """모델이 찾은 후보를 크기로 검사해 good과 bad에 나눠 담는다."""
        for cls, conf, mask in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.masks.data):
            if int(cls) >= len(RULER_WORDS):
                continue
            mask = mask.cpu().numpy().astype(np.uint8)
            m = measure(trim(mask), depth, fx)
            if m and m["why"] in ("width", "too long"):
                again = by_edges(bgr, mask, depth, fx)
                m2 = measure(again, depth, fx) if again is not None else None
                if m2 and not m2["why"]:
                    m = m2
            if m:
                m["conf"] = conf
                m["why"] = m["why"] or self.doubt(m, bgr.shape[:2])
                (bad if m["why"] else good).append(m)


class OurFinder(Finder):
    """우리 공구 10개로 학습한 모델로 찾는다. 크기 검사와 공구 겹침 검사는 Finder와 같다."""

    def __init__(self):
        import torch
        from ultralytics import YOLO
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(OUR_MODEL)
        self.ruler = next(k for k, v in self.model.names.items() if v == "ruler")
        self.tools = []

    def find(self, bgr, depth=None, fx=None):
        r = self.model.predict(bgr, conf=OUR_CONF, imgsz=640, retina_masks=True, device=self.device, verbose=False)[0]
        found = list(zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()))
        self.tools = [(self.model.names[int(c)], s, tuple(int(v) for v in xy)) for c, s, xy in found if int(c) != self.ruler]
        good, bad = [], []
        for (c, conf, _), mask in zip(found, r.masks.data if r.masks is not None else ()):
            m = measure(trim(mask.cpu().numpy().astype(np.uint8)), depth, fx) if int(c) == self.ruler else None
            if m:
                m["conf"] = conf
                m["why"] = m["why"] or self.doubt(m, bgr.shape[:2])
                (bad if m["why"] else good).append(m)
        full = [m for m in good if not m["partial"] and m["mm"]]
        best = min(full, key=lambda m: abs(m["mm"][0] - RULER_LENGTH)) if full else \
            max(good, key=lambda m: (not m["partial"], m["conf"]), default=None)
        if best:
            bad = [b for b in bad if cv2.pointPolygonTest(b["box"], best["center"], False) < 0]
        return best, bad


def make_finder(other=Finder):
    """우리 모델 파일이 있으면 그것을, 없으면 YOLOE 방식(other)을 쓴다."""
    ours = bool(OUR_MODEL) and os.path.exists(OUR_MODEL)
    log.info(f"자 인식 모델: {OUR_MODEL if ours else MODEL}")
    return OurFinder() if ours else other()


# ---------------------------------------------------------------- 화면 (창에는 한글을 쓸 수 없어 영어로 표시)

def text(img, s, xy, color=WHITE, size=0.7):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2, cv2.LINE_AA)


def draw(bgr, m, bad, tools=()):
    img = bgr.copy()
    for name, conf, (x1, y1, x2, y2) in tools:
        cv2.rectangle(img, (x1, y1), (x2, y2), BLUE, 2)
        text(img, f"{name} {conf:.2f}", (x1, max(y1 - 6, 90)), BLUE, 0.6)
    for b in bad:
        cv2.polylines(img, [np.intp(b["box"])], True, RED, 1)
        size = f" {b['mm'][0]:.0f}x{b['mm'][1]:.0f}mm" if b["mm"] else ""
        text(img, b["why"] + size, tuple(int(v) for v in b["center"]), RED, 0.5)
    if m is None:
        text(img, "NO RULER", (12, 34), RED, 0.9)
        return img
    color = ORANGE if m["partial"] else GREEN
    cv2.drawContours(img, [m["contour"]], -1, color, 2)
    cx, cy = m["center"]
    dx, dy = math.cos(math.radians(m["angle"])), math.sin(math.radians(m["angle"]))
    h = m["px"][0] / 2
    cv2.line(img, (int(cx - dx * h), int(cy - dy * h)), (int(cx + dx * h), int(cy + dy * h)), color, 1, cv2.LINE_AA)
    cv2.circle(img, (int(cx), int(cy)), 9, RED, -1)
    cv2.circle(img, (int(cx), int(cy)), 9, WHITE, 2)
    s = f"RULER {m['conf']:.2f}  angle {m['angle']:.1f}deg"
    if m["mm"]:
        s += f"  {m['mm'][0]:.0f}x{m['mm'][1]:.0f}mm  dist {m['dist'] / 10:.0f}cm"
    text(img, s, (12, 34), color, 0.9)
    if m["partial"]:
        text(img, "PARTLY HIDDEN: red dot = center of visible part", (12, 66), ORANGE)
    return img


# ---------------------------------------------------------------- 카메라

class Camera:
    """ROS2 카메라 토픽을 뒤에서 받아 최신 것만 들고 있는다."""

    def __init__(self):
        import rclpy
        from sensor_msgs.msg import CameraInfo, Image
        self.rclpy = rclpy
        self.color = self.depth = self.fx = None
        rclpy.init()
        self.node = rclpy.create_node("ruler_detect")
        self.node.create_subscription(Image, COLOR_TOPIC, self._color, 2)
        self.node.create_subscription(Image, DEPTH_TOPIC, self._depth, 2)
        self.node.create_subscription(CameraInfo, INFO_TOPIC, self._info, 2)
        threading.Thread(target=self._spin, daemon=True).start()

    def _spin(self):
        try:
            self.rclpy.spin(self.node)
        except Exception:
            pass

    def _color(self, m):
        self.color = (time.monotonic(), m)

    def _depth(self, m):
        self.depth = m

    def _info(self, m):
        self.fx = m.k[0]

    def frame(self):
        """(받은 시각, 컬러, 거리mm 또는 None). 새 영상이 없으면 None."""
        if self.color is None:
            return None
        t, c = self.color
        rows = np.frombuffer(c.data, np.uint8).reshape(c.height, c.step)
        bgr = rows[:, :c.width * 3].reshape(c.height, c.width, 3)
        bgr = cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR) if c.encoding == "rgb8" else bgr.copy()
        depth, d = None, self.depth
        if d is not None and (d.height, d.width) == (c.height, c.width) and d.encoding in ("16UC1", "mono16"):
            sec = lambda m: m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            if abs(sec(c) - sec(d)) < 0.2:
                depth = np.frombuffer(d.data, np.uint8).reshape(d.height, d.step)[:, :d.width * 2]
                depth = depth.copy().view(np.uint16).reshape(d.height, d.width)
        return t, bgr, depth

    def close(self):
        self.rclpy.try_shutdown()


# ---------------------------------------------------------------- 저장과 집계

class Record:
    """시험 한 번마다 사진, 결과 그림, 정답지(자동 라벨)를 저장한다."""
    NAMES = {"found": "맞게 찾음", "miss": "못 찾음", "wrong": "엉뚱한 곳", "clean": "자 없음, 맞음", "ghost": "자 없는데 찾음"}

    def __init__(self):
        self.dir = os.path.abspath(datetime.datetime.now(KST).strftime("result_%m%d_%H%M%S"))
        self.rows = []

    def path(self, sub, name):
        d = os.path.join(self.dir, sub)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, name)

    def add(self, result, bgr, depth, shown, m):
        n = self.rows[-1]["n"] + 1 if self.rows else 1
        name = f"{os.path.basename(self.dir)}_{n:03d}"
        files = [self.path("images", name + ".png"), self.path("view", f"{name}_{result}.jpg")]
        cv2.imwrite(files[0], bgr)
        cv2.imwrite(files[1], shown)
        if depth is not None:
            files.append(self.path("depth", name + ".png"))
            cv2.imwrite(files[-1], depth)
        if result in ("found", "clean"):               # 맞힌 사진만 라벨을 만든다. clean은 빈 라벨(배경)
            files.append(self.path("labels", name + ".txt"))
            with open(files[-1], "w") as f:
                if result == "found":
                    h, w = bgr.shape[:2]
                    c = cv2.approxPolyDP(m["contour"], 1.5, True).reshape(-1, 2) / (w, h)
                    f.write("0 " + " ".join(f"{v:.6f}" for v in c.ravel()) + "\n")
        row = dict(n=n, result=result, name=name, files=files)
        if m:
            row.update(conf=round(m["conf"], 3), center_x=round(m["center"][0], 1), center_y=round(m["center"][1], 1),
                       angle=round(m["angle"], 2), hidden=int(m["partial"]))
            if m["mm"]:
                row.update(length_mm=round(m["mm"][0]), width_mm=round(m["mm"][1]), dist_mm=round(m["dist"]))
        self.rows.append(row)
        self.save()
        log.info(f"{n}번 저장: {self.NAMES[result]}   ({self.line()})")

    def undo(self):
        if not self.rows:
            return log.info("취소할 기록이 없습니다.")
        r = self.rows.pop()
        for f in r["files"]:
            os.remove(f)
        self.save()
        log.info(f"{r['n']}번 기록을 취소했습니다.")

    def save(self):
        keys = ["n", "result", "conf", "center_x", "center_y", "angle", "length_mm", "width_mm", "dist_mm", "hidden", "name"]
        with open(self.path("", "results.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)

    def count(self, *names):
        return sum(r["result"] in names for r in self.rows)

    def line(self):
        total = self.count("found", "miss", "wrong")
        return f"자 있음 {total}번 중 {self.count('found')}번 찾음, 착각 {self.count('wrong', 'ghost')}번"

    def finish(self):
        if not self.rows:
            return log.info("저장한 시험이 없습니다.")
        total, found = self.count("found", "miss", "wrong"), self.count("found")
        empty, ghost = self.count("clean", "ghost"), self.count("ghost")
        out = ["", "=" * 46]
        if total:
            out.append(f"인식률: {total}번 중 {found}번 찾음 ({found / total * 100:.0f}%)")
            out.append(f"  못 찾음 {self.count('miss')}번, 엉뚱한 것을 자로 착각 {self.count('wrong')}번")
        if empty:
            out.append(f"자가 없을 때: {empty}번 중 {ghost}번 착각")
        ds = [r["dist_mm"] for r in self.rows if "dist_mm" in r]
        if ds:
            out.append(f"카메라와 자 사이 거리: 약 {np.median(ds) / 10:.0f}cm")
        if total < 20:
            out.append(f"판단: 아직 이릅니다. 자를 놓고 20번 이상 시험해 주세요(지금 {total}번).")
        elif found / total * 100 >= GOAL and not ghost:
            out.append("판단: 추가 학습 없이 그대로 써도 됩니다.")
        elif found / total * 100 >= GOAL:
            out.append("판단: 자는 잘 찾지만, 자가 없을 때도 찾았습니다. 추가 학습을 권합니다.")
        else:
            out.append("판단: 추가 학습이 필요합니다. 저장된 사진을 그대로 쓰면 됩니다.")
        out += [f"저장 폴더: {self.dir}", "=" * 46]
        log.info("\n".join(out))
        with open(self.path("", "summary.txt"), "w") as f:
            f.write("\n".join(out).strip() + "\n")
        self.give_back()

    def give_back(self):
        """컨테이너의 root가 만든 파일을 노트북 사용자 것으로 돌려준다."""
        try:
            o = os.stat(os.path.dirname(self.dir))
            for base, _, files in os.walk(self.dir):
                for p in [base] + [os.path.join(base, f) for f in files]:
                    os.chown(p, o.st_uid, o.st_gid)
        except OSError:
            pass


# ---------------------------------------------------------------- 실행

WINDOW = "ruler_detect"
HELP = """
영상 창을 한 번 클릭한 뒤 키를 누르세요. (한/영 키는 영어로)
  Space  자를 놓고 시험 1번. 찾았으면 화면이 멈추고 물어봅니다
           1 = 자를 맞게 찾음    2 = 엉뚱한 것을 자로 착각    Esc = 저장 안 함
  n      자를 치우고 시험 1번 (착각하는지 확인)
  z      방금 기록 취소
  q      끝내고 결과 보기
"""


def ask(shown):
    """찾은 결과가 맞는지 사람에게 묻는다."""
    img = shown.copy()
    text(img, "1: correct   2: wrong object   Esc: cancel", (12, img.shape[0] - 20), (0, 255, 255), 0.9)
    cv2.imshow(WINDOW, img)
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k in (ord("1"), ord("2")):
            return "found" if k == ord("1") else "wrong"
        if k == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return None


def live(finder):
    cam, rec = Camera(), Record()
    log.info("카메라를 기다리는 중...")
    last, started, warned, fps = 0, time.monotonic(), False, 0.0
    m = bgr = depth = shown = None
    try:
        while True:
            f = cam.frame()
            if f is None or f[0] == last:
                if time.monotonic() - max(last, started) > 5 and not warned:
                    warned = True
                    log.info("카메라 영상이 오지 않습니다. 노트북의 다른 터미널에서 realsense가 켜져 있는지 확인하세요.")
                if shown is None:
                    time.sleep(0.02)
                    continue
                if warned:                             # 끊긴 영상으로 시험하지 않는다
                    img = shown.copy()
                    text(img, "CAMERA STOPPED", (12, img.shape[0] - 60), RED, 1.0)
                    cv2.imshow(WINDOW, img)
            else:
                if shown is None:
                    cv2.namedWindow(WINDOW)
                    log.info(HELP)
                elif warned:
                    log.info("카메라 영상이 다시 들어옵니다.")
                warned, t0 = False, time.monotonic()
                last, bgr, depth = f
                m, bad = finder.find(bgr, depth, cam.fx)
                shown = draw(bgr, m, bad, finder.tools)
                fps = 0.8 * fps + 0.2 / max(time.monotonic() - t0, 1e-3)
                img = shown.copy()
                n = rec.count("found", "miss", "wrong")
                text(img, f"{rec.count('found')}/{n} found   {fps:.0f}fps   Space:test  n:no ruler  z:undo  q:quit",
                     (12, img.shape[0] - 20))
                cv2.imshow(WINDOW, img)
            k = cv2.waitKey(5) & 0xFF
            if k == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("z"):
                rec.undo()
            elif k in (ord(" "), ord("n")) and warned:
                log.info("카메라 영상이 멈춰 있어 저장하지 않았습니다.")
            elif k == ord(" "):
                result = ask(shown) if m else "miss"
                if result:
                    rec.add(result, bgr, depth, shown, m)
            elif k == ord("n"):
                rec.add("ghost" if m else "clean", bgr, depth, shown, m)
    except KeyboardInterrupt:
        pass
    finally:
        rec.finish()
        cv2.destroyAllWindows()
        cam.close()


def from_files(finder, folder):
    """저장된 사진으로 찾기만 다시 해 본다. 결과 그림은 폴더 안 recheck에 저장한다."""
    files = sorted(p for e in ("png", "jpg", "jpeg") for p in glob.glob(os.path.join(folder, "*." + e)))
    if not files:
        sys.exit(f"사진이 없습니다: {folder}")
    out = os.path.join(folder, "recheck")
    os.makedirs(out, exist_ok=True)
    found = 0
    for p in files:
        bgr = cv2.imread(p)
        if bgr is None:
            log.info(f"{os.path.basename(p)} 읽을 수 없어 건너뜀")
            continue
        m, bad = finder.find(bgr)
        found += m is not None
        cv2.imwrite(os.path.join(out, os.path.splitext(os.path.basename(p))[0] + ".jpg"), draw(bgr, m, bad, finder.tools))
        log.info(f"{os.path.basename(p)} " + (f"찾음 점수 {m['conf']:.2f} 각도 {m['angle']:.1f}" if m else "못 찾음"))
    log.info(f"사진 {len(files)}장 중 {found}장에서 자를 찾음. 그림: {out}")


def main():
    ap = argparse.ArgumentParser(description="쇠자 인식 시험")
    ap.add_argument("--images", metavar="폴더", help="카메라 대신 저장된 사진으로 확인")
    a = ap.parse_args()
    folder = os.path.abspath(a.images) if a.images else None
    os.chdir(MODEL_DIR)                                # 모델을 읽고 결과를 남기는 곳
    log.info("모델을 불러오는 중입니다. 처음에는 약 330MB를 내려받습니다...")
    finder = make_finder()
    from_files(finder, folder) if folder else live(finder)


if __name__ == "__main__":
    main()
