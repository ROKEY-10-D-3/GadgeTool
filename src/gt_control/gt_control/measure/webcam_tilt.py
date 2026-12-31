#!/usr/bin/env python3
"""
tool_tilt처럼 공구를 들되, 옆모습이 웹캠에 보이게 손목을 돌려 토크와 함께 웹캠으로도 기울기를 잰다. 로봇이 움직인다.

  python3 -m gt_control.measure.webcam_tilt check                              잡을 곳과 돌릴 각만 본다. 로봇은 움직이지 않는다
  robot-run python3 -m gt_control.measure.webcam_tilt run 1 --tool hammer      한 번 들어 본다. 옵션은 tool_tilt와 같다(--click은 빼고)

순서: 잡기 -> 3mm만 띄워 옆모습이 보이게 돌리기 -> 40mm 들기 -> 재기 -> 공중에서 180도 돌려 또 재기 -> 되돌려 내려놓기
-> 빈손으로 같은 자세에서 재기. 들고 있는 채로 옆모습 쪽으로 돌리지 않는다. 공구는 돌린 방향 그대로 놓인다.
들고 나서 놓치거나 멈추면 그때까지의 웹캠 사진과 잰 값을 docs/devlog/files/날짜-시각-tilt-이름-failed/ 에 남긴다.
토크의 판단은 tool_tilt와 같고, 웹캠의 판단은 옆에 적어 견준다. 웹캠은 webcam_calibration으로 맞춰 두어야 한다.
먼저 docker start yolo-detection을 하고, 웹캠을 쓰는 다른 창(webcam_look, ffplay)은 끈다. 저장소 맨 위 폴더에서 실행한다.
"""
import csv
import json
import os
import signal
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from gt_vision.coordinate_transform import BadCalibration, Webcam
from gt_vision.grasp import to_plane
from gt_vision.tool_outline import SHORT, tilt, turn_to_side
from rclpy.logging import get_logger

from gt_control.common import grip, settings, torque_log
from gt_control.common.auto_calib import TCP_LENGTH, forward, joints_for
from gt_control.common.posture import LIMIT, problem
from gt_control.common.robot import Stop
from gt_control.common.space import CELL as SPACE_CELL, between
from gt_control.ruler.ruler_hover import start
from gt_control.measure.tool_balance import Balance
from gt_control.pick.tool_pick import ABOVE, LOWEST, WHOLE
from gt_control.measure.tool_tilt import CELL
from gt_control.common.tool_shoot import TIP, Web
from gt_control.measure.tool_tilt import SPIN as tt_SPIN
from gt_control.measure.tool_tilt import AROUND, PHASES, SIDES, TURNED, UNSEEN, Points, Tilt, parse, turn_way
from gt_control.measure.webcam_calibration import Cam
from gt_control.measure.webcam_look import Yolo, around

log = get_logger("webcam_tilt")

SHOTS, ENOUGH = 7, 4          # 찍는 장수와, 그 가운데 공구를 찾아야 하는 장수
FLOOR_SPIN = 15.0             # 바닥 가까이에서 손목을 돌리는 속도(도/초). 끝이 바닥에 스쳐도 손끝에서 돌지 않게 공중(30)보다 느리게. 임시값
HOVER = 3.0                   # 옆모습 쪽으로 돌리기 전에 띄우는 높이(mm). 2026-12-29 바닥에 댄 채 돌리다 손끝에서 돌아가 놓쳤다
VIEWS = ((368.0, 6.0, 150.0), (368.0, -110.0, 150.0), (368.0, 120.0, 150.0))
                              # 2026-12-29 17:28 사용자 요청: 웹캠 쪽(600, 0)으로 가지 말고 홈 자리에서 돌린다. (368, 6, 216)은
                              # 관절 홈(0, 0, 90, 0, 90, 0)의 TCP다. 그 자리가 막혔을 때만 옆(y -110, +120)을 쓴다
                              # 오가는 높이를 홈 높이(216)로 두었더니 손목을 돌린 자세에서 J4가 범위를 넘었다(17:40 실기). 150으로 낮춘다
                              # 웹캠 앞 보는 자리 후보. TCP의 (x, y, 높이 들고 옮길 때의 z) mm, 베이스 기준. 앞의 것부터, 팔이 닿고 손목을
                              # 돌릴 수 있고 손목 카메라로 비어 있음을 본 곳을 쓴다. 비우면 잡은 자리 위에서 잰다. 임시값
                              # 재는 높이는 z가 아니라 잡은 높이 + VIEW_LIFT다. z는 빈손일 때와 바닥 길이 막혔을 때 옮기는 높이다
                              # 12-28 웹캠 보정으로 계산하면 앞의 것일수록 공구가 화면 아래쪽에 보여 뒤가 흰 판이다(600, 200: 약 637, 260).
                              # 잡은 자리 위에서 재면 빈손 사진에 놓은 공구가 찍혀 윤곽이 두 개가 합쳐졌다(2026-12-29 12:23)
VIEW_LIFT = 15.0              # 보는 자리에서 잡은 높이보다 이만큼(mm)만 들어 잰다. 2026-12-29 사용자 요청.
                              # 40mm(LIFT)로 들면 손끝에서 돌아간 공구가 바닥에 받쳐지지 않고 빠졌다(16:55, 17:28 실기). 낮으면 무거운 끝이
                              # 금방 바닥에 닿아 받쳐진다. 빈손일 때 벌린 손끝은 바닥에서 약 23mm라 놓아 둔 공구(약 12mm) 위로도 지나간다
                              # 220mm로 들면 공구가 웹캠 화면 맨 위에서 로봇 팔과 겹쳐 윤곽이 손까지 잡혔고, 두 번 잰 기울기가
                              # +11.5도와 -7.9도로 엇갈렸다(14:25 실기). 낮게 들면 뒤가 흰 판이고, 끝이 바닥에 닿는지도 판단에 쓴다
CARRY = 10.0                  # 공구를 들고 보는 자리로 오가는 관절 속도(도/초)
SLIDE = 30.0                  # 공구를 HOVER만 띄워 보는 자리 아래까지 옮기는 속도(mm/초). 놓쳐도 3mm만 떨어진다(2026-12-29 사용자 요청)
LYING_PAD = 15                # 빈손 사진에서 놓아 둔 공구를 지울 때 윤곽 바깥으로 더 지우는 폭(픽셀)
SPECK = 10                    # 공구가 돌 자리에서 물건으로 본 칸이 이보다 적으면 잡음으로 본다. 빈 판 (350, -50)에 8칸이 계속 보였다(17:58 실기)
TOOL_EDGE = 25.0              # 옮길 길과 공구가 돌 자리를 볼 때 공구 윤곽에서 이만큼(mm) 안의 점은 그 공구로 본다
NEAR = 60.0                   # 잡은 곳에서 이보다 먼(픽셀) 것은 다른 공구로 본다
CLOSE_UP = 180                # 기록으로 남기는 사진의 절반 크기(픽셀). 공개 저장소에 올리므로 사람이 있는 둘레는 자른다
TILTED, AGREE = 3.0, 8.0      # 기울기가 이보다 작으면(도) 수평으로 보고, 두 번 잰 것이 이보다 다르면 믿지 않는다
DIFF = 35                     # 빈손 사진과 이만큼(0~255) 넘게 다른 픽셀을 공구로 본다. 임시값
REACH, DROOP = 180.0, 70.0    # 잡은 곳에서 좌우로, 위아래로 이만큼(mm)까지만 공구를 찾는다. 뒤에서 사람이 움직여도 덜 섞이게
FINGER = 25.0                 # 잡은 곳 좌우로 이만큼(mm)은 손가락과 손이라 뺀다. 빈손일 때는 손가락을 벌려 모양이 다르다
MIN_AREA = 150.0              # 이보다 작은(mm2) 차이는 잡음으로 본다


def spread(p, floor):
    """점들이 있는 범위를 사람이 읽을 글로. 높이는 바닥에서 잰다."""
    p = np.asarray(p, float)
    if not len(p):
        return "없음"
    lo, hi = p.min(0), p.max(0)
    return f"x {lo[0]:.0f}~{hi[0]:.0f}, y {lo[1]:.0f}~{hi[1]:.0f}, 바닥에서 {lo[2] - floor:.0f}~{hi[2] - floor:.0f}mm"


def side_turns(q, turn):
    """옆모습이 보이게 turn도(위에서 보아 반시계가 +) 돌린 뒤 다시 180도 돌리는 J6의 두 이동량과, J6이 +로 돌 때의 방향.
    관절 범위 안에서 가장 적게 도는 것부터. 반대쪽 옆모습도 같으므로 180도 다른 것도 고른다."""
    way = turn_way(q) * (-1 if q[5] > 0 else 1)
    first = turn * way
    out = [(a, b) for a in (first, first - 180 if first > 0 else first + 180) for b in (180.0, -180.0)
           if max(abs(q[5] + a), abs(q[5] + a + b)) <= LIMIT[5] + 1e-6]
    return sorted(out, key=lambda t: (np.ptp([0, t[0], sum(t)]), abs(t[0]))), way


def held_outline(held, empty, grip, scale):
    """들고 찍은 웹캠 사진과 같은 자세의 빈손 사진의 차이로 잡은 공구의 윤곽(볼록 껍질, 픽셀)을 찾는다. (윤곽 또는 None, 까닭)
    grip: 잡은 곳의 픽셀, scale: 잡은 곳 둘레에서 1mm가 몇 픽셀인지. 그리퍼와 배경은 두 사진에 똑같이 찍혀 빠진다.
    YOLO는 위에서 본 공구로 배워 들린 공구의 옆모습을 찾지 못해(2026-12-29) 이렇게 찾는다."""
    h, w = held.shape[:2]
    u, v = (int(round(c)) for c in grip)
    box = np.zeros((h, w), np.uint8)
    box[max(0, int(v - DROOP * scale)):max(0, int(v + DROOP * scale)), max(0, int(u - REACH * scale)):max(0, int(u + REACH * scale))] = 1
    f = int(FINGER * scale)
    box[:max(0, int(v + 8 * scale)), max(0, u - f):max(0, u + f)] = 0        # 손가락과 손은 잡은 곳 위로 서 있다
    if not box.any():
        return None, "잡은 곳이 웹캠 화면 밖"
    diff = ((cv2.absdiff(held, empty).max(2) > DIFF) & (box > 0)).astype(np.uint8)
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    if diff.sum() > 0.5 * box.sum():
        return None, "빈손 사진과 너무 많이 다름(조명이 바뀌었거나 무엇이 지나갔을 수 있음)"
    n, label, stat, _ = cv2.connectedComponentsWithStats(diff)
    parts = [k for k in range(1, n) if stat[k, 4] >= MIN_AREA * scale ** 2]
    if not parts:
        return None, "빈손 사진과 다른 곳이 없음"
    points = np.column_stack(np.nonzero(np.isin(label, parts)))[:, ::-1]
    if np.ptp(points[:, 0]) < SHORT * scale:
        return None, "공구가 너무 짧게 보임"
    return cv2.convexHull(points.astype(np.int32))[:, 0].astype(float), ""


def save_sample(folder, img, outline, name, info):
    """들린 공구의 옆모습 학습 자료를 남긴다. images/에 그리지 않은 원본, labels/에 YOLO 분할 라벨(번호 x1 y1 x2 y2 ..., 0~1),
    classes.txt에 번호마다의 이름, samples.csv에 잰 값. 윤곽은 빈손 사진과의 차이로 찾은 볼록 껍질이라 실제 모양보다 조금 크다.
    사람이 찍힐 수 있어 저장소에는 넣지 않는다. 학습에 쓰기 전에 사람이 맞는 것만 고른다. 남긴 파일 이름(확장자 없이)."""
    os.makedirs(os.path.join(folder, "images"), exist_ok=True)
    os.makedirs(os.path.join(folder, "labels"), exist_ok=True)
    names_file = os.path.join(folder, "classes.txt")
    names = open(names_file, encoding="utf-8").read().split() if os.path.exists(names_file) else []
    name = name or "tool"
    if name not in names:
        names.append(name)
        with open(names_file, "w", encoding="utf-8") as f:
            f.write("\n".join(names) + "\n")
    stem = datetime.now().strftime("%m%d_%H%M%S_%f")[:-3] + f"_{name}"
    h, w = img.shape[:2]
    cv2.imwrite(os.path.join(folder, "images", stem + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    xy = np.clip(np.asarray(outline, float) / [w, h], 0, 1)
    with open(os.path.join(folder, "labels", stem + ".txt"), "w") as f:
        f.write(f"{names.index(name)} " + " ".join(f"{v:.5f}" for v in xy.ravel()) + "\n")
    table = os.path.join(folder, "samples.csv")
    row = dict(file=stem, tool=name, **info)
    new = not os.path.exists(table)
    with open(table, "a", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(row))
        if new:
            out.writeheader()
        out.writerow(row)
    return stem


def lean(deg):
    """웹캠으로 본 기울기를 사람이 읽을 글로. +면 화살표 쪽이 올라간 것이다."""
    if abs(deg) < TILTED:
        return f"{deg:+.1f}도, 거의 수평"
    return f"{abs(deg):.1f}도, {'화살표 반대쪽' if deg > 0 else '화살표 쪽'}이 내려감"


def see_side(looks):
    """돌리기 전과 뒤에 웹캠으로 본 기울기(화살표 쪽이 올라가면 +)로 무거운 쪽을 정한다. (1 화살표 쪽, -1 반대쪽, 0 모름, 평균, 까닭)
    180도 돌리면 화면에서의 일정한 오차는 부호가 바뀌므로 평균에서 빠진다."""
    a, b = (looks.get(k, (None, "재지 않음")) for k in ("held", "held" + TURNED))
    if a[0] is None or b[0] is None:
        return 0, None, a[1] or b[1]
    mean = (a[0] + b[0]) / 2
    if abs(a[0] - b[0]) > AGREE:
        return 0, mean, "두 번 잰 기울기가 서로 다름"
    if abs(mean) < TILTED:
        return 0, mean, "거의 수평"
    return (-1 if mean > 0 else 1), mean, ""


class LiveCam:
    """웹캠을 뒤에서 계속 읽어 최신 영상을 들고 있는다. 화면에 늘 보여 주면서 재기에도 쓴다.
    read()는 앞서 준 것보다 새 영상을, fresh()는 부른 뒤에 찍힌 영상을 준다."""

    def __init__(self):
        self.cam, self.img, self.n, self.error, self.done = Cam(), None, 0, None, False
        self.new = threading.Condition()
        self.given = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.done:
            try:
                img = self.cam.read()
            except Stop as e:
                with self.new:
                    self.error = e
                    self.new.notify_all()
                time.sleep(0.5)
                continue
            with self.new:
                self.img, self.n, self.error = img, self.n + 1, None
                self.new.notify_all()

    def _after(self, n):
        with self.new:
            if not self.new.wait_for(lambda: self.n > n or self.error, timeout=3.0) or self.n <= n:
                raise self.error or Stop("웹캠 영상이 오지 않습니다.")
            self.given = self.n
            return self.img.copy()

    def read(self):
        return self._after(self.given)

    def fresh(self):
        return self._after(self.n + 1)                       # 부르는 사이에 찍히던 영상은 버린다

    def latest(self):
        with self.new:
            return None if self.img is None else self.img.copy()

    def close(self):
        self.done = True
        self.thread.join(timeout=2.0)                        # 읽는 도중에 닫지 않는다
        self.cam.close()


class SideEye:
    def __init__(self):
        """팔이 움직이기 전에 웹캠과 YOLO를 켜고 한 번 돌려 둔다."""
        self.cam = self.yolo = None
        self.drawn, self.lines = None, []                    # 웹캠 화면에 그릴 마지막 윤곽과 글
        try:
            self.webcam = Webcam.load()
            around(self.webcam, 400.0)                       # 맞춘 값이 모자라면 여기서 멈춘다
            self.cam, self.yolo = LiveCam(), Yolo()
            self.yolo.find(self.cam.fresh(), wait=60.0)
        except BaseException as e:
            self.close()
            if isinstance(e, BadCalibration):
                raise Stop(str(e)) from None
            raise

    def turn(self, heading, x, y):
        """옆모습이 보이려면 위에서 보아 반시계로 돌릴 각"""
        return turn_to_side(heading, x, y, self.webcam)

    def grab(self, x, y, z, heading):
        """지금 웹캠 사진(SHOTS장의 픽셀마다 중앙값)과 그때 잡은 곳 (x, y, z)과 공구의 방향 heading"""
        self.cam.fresh()
        img = np.median(np.stack([self.cam.read() for _ in range(SHOTS)]), axis=0).astype(np.uint8)
        return dict(img=img, at=(x, y, z, heading))

    def measure(self, held, empty):
        """들고 찍은 것(grab)과 같은 자세의 빈손 사진으로 기울기를 잰다. 빈손 사진이 없거나 못 찾으면 YOLO로도 찾아본다.
        dict(deg: 기운 각 또는 None(+면 heading 쪽 끝이 올라감), why: 못 잰 까닭, how: 찾은 방법, full: 그린 전체 사진,
        crop: 기록용으로 잡은 곳 둘레만 자른 사진, outline: 윤곽). 웹캠이 말썽이어도 멈추지 않고 못 쟀다고만 한다."""
        x, y, z, heading = held["at"]
        img, out = held["img"], dict(deg=None, why="", how="", full=None, crop=None, outline=None)
        try:
            a = np.radians(heading)
            grip, end = self.webcam.to_pixel([[x, y], [x + 50 * np.cos(a), y + 50 * np.sin(a)]], z)
            scale = float(np.linalg.norm(end - grip)) / 50
            outline, why = held_outline(img, empty["img"], grip, scale) if empty is not None else (None, "빈손 사진이 없음")
            how = "빈손 사진과 비교"
            if outline is None and self.yolo:
                tools = [(abs(min(0.0, cv2.pointPolygonTest(t["outline"].astype(np.float32), tuple(map(float, grip)), True))), i, t)
                         for i, t in enumerate(self.yolo.find(img, around(self.webcam, x), wait=5.0))]
                far, _, tool = min(tools, default=(np.inf, 0, None))
                if far < NEAR:
                    outline, how = tool["outline"], "YOLO"
            got = tilt(outline, self.webcam, x, y, heading) if outline is not None else None
            shown = img.copy()
            if outline is not None:
                cv2.polylines(shown, [outline.astype(np.int32)], True, (0, 220, 0), 2)
            cv2.circle(shown, tuple(int(c) for c in grip), 7, (0, 140, 255), -1)
            u, v = (int(np.clip(c, CLOSE_UP, n - CLOSE_UP)) for c, n in zip(grip, self.webcam.size))
            out.update(full=shown, crop=shown[v - CLOSE_UP:v + CLOSE_UP, u - CLOSE_UP:u + CLOSE_UP], outline=outline, how=how)
            if got is None:
                out["why"] = why if outline is None else "기울기를 잴 수 없는 모양(옆모습이 아니거나 너무 짧음)"
            else:
                out["deg"] = float(got.degrees)
        except (Stop, BadCalibration, cv2.error) as e:
            log.warning(f"웹캠으로 재지 못했습니다: {e}")
            out["why"] = str(e)
        return out

    def close(self):
        for part in (self.yolo, self.cam):
            if part:
                part.close()


class Side:
    """Tilt나 Points 앞에 끼워 쓴다. 바꾸는 것은 재는 자세와 기록뿐이고, 이동과 감시와 정지는 그대로다."""
    side_eye = None
    wrist_turns = None        # J6을 돌릴 두 이동량. 앞의 것은 잡은 채 바닥에서, 뒤의 것(180도)은 들고 공중에서 돈다
    floor_turned = 0.0        # 이번에 공구를 바닥에서 돌린 각(도, 위에서 보아 반시계가 +). 공구는 그 방향 그대로 놓인다
    view = None               # 보는 자리의 (관절각, 180도 돌리는 J6 이동량, 공구가 돌아간 각, TCP 자리, 잡았던 자리 위의 관절각,
                              # 바닥 가까이 옮기지 못하는 까닭 또는 ""). fits가 정한다
    away = None               # 보는 자리에 가 있는 동안, 놓치면 돌아올 잡았던 자리 위의 관절각
    watch_path = False        # 가는 길을 지켜보다 멈추는 것(scene_scan)을 끈다. 그림자나 케이블에도 자주 멈췄다.
                              # 2026-12-29 사용자 결정: 03 흐름은 깨끗한 작업장에서 돌린다. 본 물건은 지도(space)로 여전히 피한다

    def connect_gripper(self):
        super().connect_gripper()
        log.info("웹캠과 YOLO를 켭니다.")
        self.side_eye = SideEye()

    def close(self):
        if self.side_eye:
            self.side_eye.close()
        super().close()

    def show(self, text, marks=(), draw=None):
        """손목 카메라 화면 오른쪽에 웹캠 화면을 붙여 보인다. 화면에만 보이고 기록 사진에는 넣지 않는다."""
        self.live = True
        try:
            return super().show(text, marks, draw)
        finally:
            self.live = False

    def paint(self, img):
        img = super().paint(img)
        cam = getattr(self.side_eye, "cam", None)
        side = cam.latest() if getattr(self, "live", False) and hasattr(cam, "latest") else None
        if side is None:
            return img
        eye = self.side_eye
        if getattr(eye, "drawn", None) is not None:
            cv2.polylines(side, [eye.drawn], True, (0, 220, 0), 3)
        h = img.shape[0]
        side = cv2.resize(side, (round(side.shape[1] * h / side.shape[0]), h))
        side = self.pen.write(side, [("웹캠", 14, h - 44, (255, 255, 255), 28),
                                     *((text, 14, 14 + 36 * k, (0, 230, 255), 28) for k, text in enumerate(getattr(eye, "lines", [])))])
        return np.hstack([img, side])

    def once(self):
        self.looks, self.pictures, self.rows, self.saved, self.floor_turned = {}, {}, {}, None, 0.0
        self.frames, self.backs, self.captures, self.how = {}, {}, {}, {}
        if self.side_eye and hasattr(self.side_eye, "lines"):
            self.side_eye.lines, self.side_eye.drawn = [], None          # 지난번에 잡았을 때의 글과 윤곽은 지운다
        when, why = datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ""
        try:
            ok, why = super().once()
            self.turned_reference()
            return ok, why
        except BaseException as e:
            why = str(e) or type(e).__name__
            raise
        finally:
            if self.saved is None and (self.pictures or self.rows or self.frames):
                try:
                    self.keep(when, why)
                except Exception as e:                       # 기록을 못 해도 멈춘 까닭을 가리지 않는다
                    log.warning(f"실패한 기록을 남기지 못했습니다: {e}")

    def view_pose(self, down):
        """웹캠 앞 보는 자리(VIEWS 가운데 하나)의 관절각. 잡을 때와 같은 손목 방향으로 옮긴 뒤, 옆모습이 보이게 J6만 돌린다.
        재는 자리는 잡은 높이 + VIEW_LIFT이고, VIEWS의 z는 높이 들고 옮길 때 쓴다.
        ((관절각, 180도 돌리는 J6 이동량, 위에서 보아 공구가 돌아간 각, 재는 TCP 자리, 잡았던 자리 위 옮기는 높이의 관절각,
          바닥 가까이 옮기지 못하는 까닭, 보는 자리 위 옮기는 높이의 관절각(손목을 돌린 것), 옮기는 높이), "") 또는 (None, 까닭)"""
        why = []
        for x, y, carry_z in VIEWS:
            where = (x, y, self.view_height())
            carry_z = max(carry_z, where[2])
            T = forward(down)[-1].copy()
            T[:3, 3] = np.array(where) - T[:3, 2] * TCP_LENGTH   # 손끝이 where에 오는 플랜지 자리
            q = joints_for(T, down)
            if q is None:
                why.append(f"{where[:2]}: 팔이 닿지 않음")
                continue
            if not self.in_webcam(where):
                why.append(f"{where[:2]}: 웹캠 화면 밖")
                continue
            T[:3, 3] = np.r_[self.found.grasp.point, carry_z] - T[:3, 2] * TCP_LENGTH
            top, bad = self.reach_from(T, (down, q))          # 잡았던 자리 위, 옮기는 높이. 빈손은 여기서 옮긴다
            if bad:
                why.append(f"{where[:2]}: 잡았던 자리 위 {carry_z:.0f}mm로 팔이 닿지 않음({bad})")
                continue
            T[:3, 3] = np.r_[where[:2], carry_z] - T[:3, 2] * TCP_LENGTH
            high, bad = self.reach_from(T, (q, top, down))     # 보는 자리 위, 옮기는 높이. 여기서 VIEW_LIFT 높이로 내려온다
            if bad:
                why.append(f"{where[:2]}: 보는 자리 위 {carry_z:.0f}mm로 팔이 닿지 않음({bad})")
                continue
            if not self.space.clear([high], seen_only=True):  # 낮은 곳은 책상과 가까워 여유 검사 대신 view_sweep_blocked로 본다
                why.append(f"{where[:2]}: 보는 자리 위에 물건이 있음")
                continue
            blocked = self.view_sweep_blocked(where, carry_z)
            if blocked and self.checking and "보이지 않음" in blocked:      # check는 run보다 낮은 데서 볼 때가 많다
                log.info(f"{where[:2]}: {blocked}. run은 더 위에서 다시 확인합니다.")
                blocked = ""
            if blocked:
                why.append(f"{where[:2]}: {blocked}")
                continue
            plans, way = side_turns(q, self.side_eye.turn(self.found.grasp.handle_deg, *where[:2]))
            for first, second in plans:
                at, above = q + [0, 0, 0, 0, 0, first], high + [0, 0, 0, 0, 0, first]
                if any(problem(v, self.table) for v in (at, at + [0, 0, 0, 0, 0, second], above)):
                    continue
                if not self.space.clear(between(top, above), seen_only=True):
                    why.append(f"{where[:2]}: 빈손으로 오갈 길에 여유가 없음")
                    break
                return (at, second, first * way, where, top, self.slide_blocked(down, where), above, carry_z), ""
            else:
                why.append(f"{where[:2]}: 손목을 돌릴 수 없음")
        return None, "웹캠 앞 보는 자리로 갈 수 없습니다(" + ", ".join(why) + ")."

    def view_height(self):
        """보는 자리에서 잴 TCP 높이(mm). 잡은 높이 + VIEW_LIFT. 뒤에 끼는 클래스가 view_z를 정하면 그 높이(tool_grab은 홈 자세 높이).
        Side는 앞에 끼므로 view_z를 여기서 정하지 않는다(정하면 뒤 클래스의 값을 가린다)."""
        return max(self.z + VIEW_LIFT, getattr(self, "view_z", 0.0) or 0.0)

    def reach_from(self, T, seeds):
        """T에 닿는 관절각을 여러 시작 자세에서 찾아, 쓸 수 있는 첫 것. (관절각, "") 또는 (마지막 풀이, 까닭).
        한 시작 자세에서만 풀면 손목이 ±180도 가까이에서 시작할 때 J4가 범위를 넘었다(2026-12-29 17:40 실기)."""
        last = None
        for s in seeds:
            q = joints_for(T, s)
            if q is not None and not problem(q, self.table):
                return q, ""
            last = q if q is not None else last
        if last is None:
            return None, "풀이 없음"
        return last, f"{problem(last, self.table)}, 관절 {np.round(last).astype(int).tolist()}"

    def slide_blocked(self, down, where):
        """잡은 공구를 HOVER만 띄운 채 보는 자리 아래까지 옆으로 옮길 수 있으면 "", 아니면 까닭.
        팔이 그 직선을 따라갈 수 있는지와, 공구와 손끝이 쓸고 지나갈 띠에 손목 카메라로 본 LOWEST보다 높은 물건이 없는지 본다.
        띠가 손목 카메라에 다 보이지 않아도 된다(깨끗한 작업장, 2026-12-29 사용자 결정)."""
        g = np.array(self.found.grasp.point, float)
        go = np.array(where[:2]) - g
        T, q = forward(down)[-1].copy(), down
        start = T[:3, 3].copy()
        for t in np.linspace(0, 1, 9)[1:]:
            T[:3, 3] = start + np.r_[go * t, HOVER]
            q = joints_for(T, q)
            if q is None or problem(q, self.table):
                return "바닥 가까이 옆으로 옮길 수 없음(팔이 닿지 않음)"
        f, ((P, u, v), shape, cq) = self.found, self.scene
        K = self.camera(cq)
        flat = to_plane(f.outline, self.K, K, f.floor + f.top)
        steps = [t * go for t in np.linspace(0, 1, 21)]
        lo = np.min([flat.min(0), g - FINGER], 0) + np.minimum(go, 0) - AROUND - 10
        hi = np.max([flat.max(0), g + FINGER], 0) + np.maximum(go, 0) + AROUND + 10
        n = np.int32(np.ceil((hi - lo) / CELL)) + 1
        area = np.zeros((n[1], n[0]), np.uint8)
        for s in steps:
            cv2.fillPoly(area, [np.int32(np.round((flat + s - lo) / CELL))], 1)
            cv2.circle(area, tuple(int(c) for c in np.round((g + s - lo) / CELL)), int(FINGER / CELL), 1, -1)   # 손끝. 손은 그보다 높다
        d = int(AROUND / CELL)
        area = cv2.dilate(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1,) * 2))
        at = np.int32(np.round((P[:, :2] - lo) / CELL))
        near = ((at >= 0) & (at < n)).all(1) & (P[:, 2] - f.floor > LOWEST)
        near[near] = area[at[near, 1], at[near, 0]] > 0
        idx = np.flatnonzero(near)                           # 옮길 공구 자신은 뺀다. 윤곽이 끝까지 안 잡혀 끝이 20mm쯤 밖에 남았다(17:53 실기)
        near[idx[self.on_tool(P[idx], flat, TOOL_EDGE)]] = False
        mine = cv2.dilate(cv2.fillPoly(np.zeros(shape, np.uint8), [np.int32(f.outline)], 1), np.ones((31, 31)))
        high = np.zeros(shape, np.uint8)
        high[v[near], u[near]] = 1
        high[mine > 0] = 0
        if cv2.morphologyEx(high, cv2.MORPH_OPEN, np.ones((5, 5))).sum() > 30:
            idx = np.flatnonzero(near)
            p = P[idx[mine[v[idx], u[idx]] == 0]]
            log.info(f"{where[:2]}: 옮길 길에서 물건으로 본 점 {len(p)}개: " + spread(p, f.floor))
            return "바닥 가까이 옮길 길에 다른 물건이 있음"
        return ""

    def slide(self, xy, text):
        """지금 높이 그대로 (x, y)까지 직선으로 SLIDE(mm/초). 들고 있으면 가는 동안 놓쳤는지도 본다."""
        pose = self.robot.posx()
        pose[0], pose[1] = float(xy[0]), float(xy[1])
        far = float(np.linalg.norm(np.subtract(self.robot.posx()[:2], xy)))

        def left():
            self.check_held()
            return float(np.linalg.norm(np.subtract(self.robot.posx()[:3], pose[:3]))), 0.0
        if far > 0.3:
            self.watch(lambda: self.robot.start_line(pose, SLIDE), left, far / SLIDE * 2 + 8, text)

    def lifted(self):
        """웹캠 앞 보는 자리에서도 VIEW_LIFT만 들고 재므로, 많이 기울면 끝이 바닥에 닿을 수 있다"""
        return self.view[3][2] - self.z if self.view is not None else super().lifted()

    def lift_to(self):
        """보는 자리로 갈 때는 HOVER만 띄워 옆으로 옮기므로 그만큼만 든다."""
        return self.z + HOVER if self.view is not None else super().lift_to()

    def view_sweep_blocked(self, where, carry_z=None):
        """보는 자리에서 공구가 한 바퀴 돌며 지나갈 원기둥(잡은 곳에서 가장 먼 끝까지 + AROUND, 높이는 DROOP만큼 처진 끝부터 손끝까지)에
        손목 카메라로 본 물건이 없으면 "", 있으면 까닭. 손목 카메라 지도(space)로 본다. 보는 자리는 손목 카메라 사진 한 장에는
        다 들어오지 않는다(2026-12-29 가상 시험). 손이 갈 자리가 비어 있는지는 view_pose가 따로 본다.
        carry_z를 주면 손이 그 높이에서 재는 높이로 내려올 기둥(손끝 둘레 FINGER + AROUND)도 본다. 재는 높이는 책상과 가까워
        여유 검사(space.clear)를 쓰지 못하므로 손목 카메라로 본 물건만 본다. 보지 못한 곳은 비었다고 본다(깨끗한 작업장, 2026-12-29 사용자 결정)."""
        f, q = self.found, self.scene[2]
        flat = to_plane(f.outline, self.K, self.camera(q), f.floor + f.top)
        r = np.linalg.norm(flat - f.grasp.point, axis=1).max() + AROUND
        x, y = np.meshgrid(*[np.arange(-r, r + 1, 10.0)] * 2)
        inside_ = np.hypot(x, y) <= r
        top = where[2] - TIP + 20
        low = max(where[2] - TIP - DROOP - AROUND, self.table + 10)   # 책상 면은 빼고 본다
        pts = np.array([[where[0] + a, where[1] + b, z] for a, b in zip(x[inside_], y[inside_]) for z in np.arange(low, top + 1, 10.0)])
        pts = pts[~self.on_tool(pts, flat, TOOL_EDGE)]
        i, ok = self.space.cells(pts)
        hit = self.space.solid[tuple(i[ok].T)]
        if hit.sum() >= SPECK:
            log.info(f"{where[:2]}: 공구가 돌 자리에서 물건으로 본 칸 {int(hit.sum())}개: " + spread(pts[ok][hit], self.table))
            return "공구가 돌 자리에 물건이 있음"
        if carry_z is None:
            return ""
        hand = np.hypot(x, y) <= FINGER + AROUND
        col = np.array([[where[0] + a, where[1] + b, z] for a, b in zip(x[hand], y[hand]) for z in np.arange(where[2] - TIP, carry_z + 1, 10.0)])
        col = col[~self.on_tool(col, flat, TOOL_EDGE)]
        i, ok = self.space.cells(col)
        if self.space.solid[tuple(i[ok].T)].sum() >= SPECK:
            return "손이 보는 높이로 내려갈 자리에 물건이 있음"
        return ""

    def on_tool(self, pts, flat, margin=None):
        """들고 갈 공구가 놓여 있던 자리(윤곽에서 지도 칸 1.5개 안, 공구 윗면 + 40mm 아래)의 점. 지도에는 그 공구가 물건으로 남아 있지만
        보는 자리에 갈 때는 손에 들려 있다. 보는 자리가 잡은 곳과 가까우면 낮게 잴 때 이 자리가 돌 원에 든다(2026-12-29 가상 시험)."""
        if not len(pts):
            return np.zeros(0, bool)
        line = np.float32(flat).reshape(-1, 1, 2)
        margin = 1.5 * SPACE_CELL if margin is None else margin
        near = np.array([cv2.pointPolygonTest(line, (float(a), float(b)), True) for a, b in pts[:, :2]]) > -margin
        return near & (pts[:, 2] < self.found.floor + self.found.top + 40)

    def rise_empty(self):
        """보는 자리에서, 또는 거기로 옮기거나 올리다 놓쳤으면 그 자리에서 옮기는 높이로 올라가 잡았던 자리 위로 천천히 돌아온 뒤 올라간다. 거기서 바로 올라가거나 홈포즈로 가면
        보는 자리 둘레만 비어 있음을 확인했으므로 막힌다(2026-12-29 가상 시험)."""
        if self.away is None:
            return super().rise_empty()
        up, self.away = self.away, None
        self.settle_drop()
        q = self.robot.posj()
        if np.abs(q[:5] - self.view[0][:5]).max() <= 0.5 and abs(q[5] - self.view[0][5]) > 0.5:
            self.spin(self.view[0], "이동: 놓친 뒤 손목 되돌리기")   # 보는 자리에서 180도 돌린 채였으면 손목만 되돌린다. 옮기거나 올리던 중이면 그대로 올라간다
        self.line(max(self.view[7], self.robot.posx()[2]), "이동: 놓친 뒤 옮기는 높이로 올라가기")
        self.carry(up, "이동: 놓친 뒤 잡았던 자리 위로 돌아가기")
        self.line(max(self.z + ABOVE, self.robot.posx()[2]), "이동: 올라가기")

    def photo_overlap(self, where):
        """보는 자리에서 든 공구가 돌며 지날 자리와, 잡았던 자리에 놓아 둔 공구가 웹캠 사진에서 겹치는지.
        겹치면 빈손 사진에 놓아 둔 공구가 찍혀 윤곽 두 개가 합쳐진다(2026-12-29 12:23). 웹캠 보정이 없으면(시험) False"""
        cam = getattr(self.side_eye, "webcam", None)
        if cam is None:
            return False
        f = self.found
        flat = to_plane(f.outline, self.K, self.camera(self.scene[2]), f.floor + f.top)
        r = np.linalg.norm(flat - f.grasp.point, axis=1).max()
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.c_[where[0] + r * np.cos(a), where[1] + r * np.sin(a)]
        try:
            held = np.vstack([cam.to_pixel(ring, z) for z in (where[2] - TIP - DROOP, where[2] - TIP + f.top)])
            lying = np.vstack([cam.to_pixel(flat, z) for z in (f.floor, f.floor + f.top)])
        except BadCalibration:
            return False
        if not (np.isfinite(held).all() and np.isfinite(lying).all()):
            return False
        area, _ = cv2.intersectConvexConvex(cv2.convexHull(np.float32(held)), cv2.convexHull(np.float32(lying)))
        return area > 0

    def without_lying(self, back):
        """빈손 사진에서 잡았던 자리에 놓아 둔 공구를 흰 판으로 지운다(cv2.inpaint). 지우지 않으면 든 공구 사진과 견줄 때
        놓아 둔 공구까지 윤곽에 합쳐진다(2026-12-29 12:23). 미리 찍어도 공구는 판 위에 있어 같다. 판이 흰색이라 지울 수 있다.
        든 공구가 그 자리 앞을 지나도, 든 사진에는 공구가 있고 지운 빈손 사진은 흰 판이라 윤곽이 남는다."""
        cam = getattr(self.side_eye, "webcam", None)
        if cam is None or back is None:
            return back
        f, img = self.found, back["img"]
        flat = to_plane(f.outline, self.K, self.camera(self.scene[2]), f.floor + f.top)
        try:
            polys = [np.asarray(cam.to_pixel(flat, z), float) for z in (f.floor, f.floor + f.top)]
        except BadCalibration:
            return back
        scale = np.array([img.shape[1] / cam.size[0], img.shape[0] / cam.size[1]])
        mask = np.zeros(img.shape[:2], np.uint8)
        for p in polys:
            if np.isfinite(p).all():
                cv2.fillPoly(mask, [np.int32(np.round(p * scale))], 255)
        if not mask.any():
            return back
        mask = cv2.dilate(mask, np.ones((2 * LYING_PAD + 1,) * 2, np.uint8))   # 내려놓을 때 조금 옮겨지고, 윤곽도 끝이 덜 잡힌다
        log.info(f"빈손 사진에서 놓아 둔 공구 자리({int((mask > 0).sum())}픽셀)를 흰 판으로 지웠습니다.")
        return dict(back, img=cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA))

    def in_webcam(self, where, half=120.0):
        """보는 자리에 든 공구의 가운데와 양 끝(좌우 half mm)이 웹캠 화면 안에 드는지. 웹캠 보정이 없으면(시험) True"""
        cam = getattr(self.side_eye, "webcam", None)
        if cam is None:
            return True
        x, y, z = where
        try:
            uv = np.asarray(cam.to_pixel(np.array([[x, y - half], [x, y], [x, y + half]]), z - TIP), float)
        except BadCalibration:
            return False
        w, h = cam.size
        return bool(np.isfinite(uv).all() and (uv[:, 0] > 0).all() and (uv[:, 0] < w).all() and (uv[:, 1] > 0).all() and (uv[:, 1] < h).all())

    def carry(self, goal, text):
        """관절 이동으로 CARRY(도/초)만큼 천천히. 들고 있으면 가는 동안 놓쳤는지도 본다."""
        path = between(self.robot.posj(), goal)
        if not self.space.clear(path, seen_only=True):          # 본 물건만 피한다. 보지 못한 곳은 비었다고 본다
            raise Stop("웹캠 앞 보는 자리로 오가는 길에 여유가 부족해 멈췄습니다. 직접교시로 옮겨 주세요.")
        turn = float(np.abs(np.subtract(goal, self.robot.posj())).max())

        def left():
            self.check_held()
            return float(np.abs(self.robot.posj() - goal).max()) * 5, 0.0
        self.watch(lambda: self.robot.start_joint(goal, CARRY), left, turn / CARRY * 2 + 8, text)

    def fits(self, above, down):
        """옆모습이 보이게 돌리고 또 180도 돌릴 수 있으면 그 이동량을 정해 둔다.
        VIEW가 있으면 바닥에서 돌리지 않고 웹캠 앞 보는 자리로 옮겨 거기서 돌린다."""
        g = self.found.grasp
        if VIEWS:
            got, why = self.view_pose(down)
            self.view, self.no_turn = got, why
            if got is None:
                return False
            self.wrist_turns, self.yawed = (0.0, got[1]), got[2]
            self.erase_lying = self.photo_overlap(got[3])
            if self.erase_lying:
                log.info("놓아 둔 공구가 웹캠 사진에서 든 공구와 겹쳐 보이는 자리라, 빈손 사진에서는 놓아 둔 공구를 흰 판으로 지우고 견줍니다.")
            how = (f"잡고 {HOVER:.0f}mm만 띄운 채 보는 자리 {got[3][:2]}까지 옆으로 옮기고, {VIEW_LIFT:.0f}mm만 들어" if not got[5] else
                   f"바닥 가까이 옮길 수 없어({got[5]}) 잡은 자리에서 높이 {got[7]:.0f}mm로 올려 보는 자리 {got[3][:2]} 위로 천천히 옮긴 뒤 "
                   f"잡은 높이 + {VIEW_LIFT:.0f}mm로 내려와,")
            log.info(f"{how} 손목을 {self.yawed:+.0f}도 돌려 옆모습을 보인 뒤 잽니다. 빈손 사진도 같은 자리에서 찍습니다.")
            return True
        plans, way = side_turns(down, self.side_eye.turn(g.handle_deg, *g.point))
        for first, second in plans:
            low, high = min(0, first, first + second), max(0, first, first + second)
            if any(problem(q + [0, 0, 0, 0, 0, d], self.table) for q in (above, down) for d in np.linspace(low, high, 10)):
                continue
            floor = self.sweep_blocked(way, (min(0, first), max(0, first)), LOWEST)    # 조금만 띄워 돌므로 낮은 물건에도 닿는다
            if floor and floor != UNSEEN:
                floor = floor.replace("들고 돌릴 때", "바닥 가까이에서 돌릴 때")
            self.no_turn = floor or self.sweep_blocked(way, (low, high))
            if self.checking and self.no_turn == UNSEEN:     # check는 run보다 낮은 데서 볼 때가 많다
                self.no_turn = ""
                log.info("공구가 돌 자리가 이 화면에는 다 보이지 않습니다. run은 더 위에서 다시 확인합니다.")
            if not self.no_turn:
                self.wrist_turns, self.yawed = (first, second), first * way
                log.info(f"잡고 {HOVER:.0f}mm만 띄워 손목을 {self.yawed:+.0f}도 돌려 웹캠에 옆모습을 보이고, 든 뒤 180도 더 돌립니다.")
                return True
        return False

    def turn_on_floor(self):
        """들기 전에 HOVER만 띄워 옆모습이 웹캠에 보이게 돌린다. 바닥에 댄 채 돌리면 마찰로 공구가 손끝에서 돌아간다.
        내려놓은 뒤 되돌리지는 않는다."""
        first = self.wrist_turns[0]
        if abs(first) > 0.5:
            self.line(self.z + HOVER, f"이동: {HOVER:.0f}mm 띄우기")
            self.spin(self.robot.posj() + [0, 0, 0, 0, 0, first], "이동: 띄운 채 옆모습이 보이게 돌리기", FLOOR_SPIN)
            self.floor_turned = self.yawed

    def turned_reference(self):
        """공구를 돌린 채 놓았으니, 다음에 잡을 때 '공구가 옮겨졌는지' 견줄 기준(axis, middle)도 그만큼 돌려 둔다.
        잡은 곳을 가운데로 돌았으므로 공구의 가운데도 잡은 곳 둘레로 돈다."""
        if not self.floor_turned or getattr(self, "axis", None) is None:
            return
        a, grip_at = np.radians(self.floor_turned), np.array(self.found.grasp.point)
        self.axis = (self.axis + self.floor_turned) % 360
        self.middle = tuple(grip_at + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ (np.array(self.middle) - grip_at))

    def both(self, rows, key):
        """옆모습이 웹캠에 보이는 방향에서 재고, 거기서 180도 돌려 또 재고, 처음으로 되돌아온다.
        VIEW가 있으면 웹캠 앞 보는 자리로 옮겨 잡은 높이 + VIEW_LIFT에서 재고, 같은 길로 돌아와 원래 높이로 내려간다.
        들고 바닥 가까이 옮길 수 있으면 HOVER만 띄워 옆으로 옮긴 뒤 VIEW_LIFT만 올린다. 아니면(빈손이거나 바닥 길이 막혔으면)
        옮기는 높이로 올라가 보는 자리 위로 옮긴 뒤 내려온다.
        들고 잴 때와 빈손으로 잴 때 같은 관절각이라 토크도 웹캠 사진도 그대로 견줄 수 있고, 빈손 사진에 놓은 공구가 찍히지 않는다.
        VIEW가 없으면 공구는 들기 전에 바닥에서 돌려 두었고, 그 방향 그대로 놓았으므로 빈손도 같은 자세에서 잰다."""
        self.rows = rows                                     # 도중에 놓쳐도 그때까지 잰 것을 남긴다
        if self.view is not None:
            at, _, _, where, top, no_slide, above, carry_z = self.view
            low = self.robot.posx()[2]
            sliding = key == "held" and not no_slide
            holding = " (공구를 들고 천천히)" if key == "held" else " (빈손)"
            if sliding:                                      # 놓쳐도 HOVER만 떨어지게 바닥 가까이에서 옮긴 뒤 올린다
                self.away = top                              # 옮기거나 올리다 놓쳐도 잡았던 자리 위로 천천히 돌아온다(rise_empty).
                # 2026-12-29 실기: 40mm 올리다 놓쳤는데 이 값이 아직 없어 홈포즈로 바로 가려다 '돌아가는 길에 여유가 부족'으로 멈췄다
                self.slide(where[:2], f"이동: {HOVER:.0f}mm 띄운 채 웹캠 앞으로 옮기기")
                self.line(where[2], f"이동: {where[2] - low:.0f}mm만 똑바로 올리기 (공구를 들고)")
            else:                                            # 빈손이거나 바닥 길을 확인하지 못했으면 먼저 올라가 옮긴 뒤 내려온다
                self.line(max(carry_z, low), "이동: 옮기는 높이로 똑바로 올리기")
                self.carry(top, "이동: 잡았던 자리 위로")
            if key == "held":
                self.away = top
            if not sliding:
                self.carry(above, "이동: 웹캠 앞 보는 자리 위로" + holding)
                self.line(where[2], f"이동: 잡은 높이 + {VIEW_LIFT:.0f}mm로 내려가기")
            up = self.robot.posj()                           # 낮은 곳이라 여유 검사(carry) 대신, view_sweep_blocked로 본 자리에서 손목만 돌린다
            self.spin(at, "이동: 웹캠 앞에서 손목 돌리기" + holding, FLOOR_SPIN)
        here, second = self.robot.posj(), self.wrist_turns[1]
        speed = FLOOR_SPIN if self.view is not None else tt_SPIN   # VIEW_LIFT만 들었으면 끝이 바닥에 스칠 수 있어 천천히
        for turned, by in (("", 0.0), (TURNED, second)):
            if turned:
                self.spin(here + [0, 0, 0, 0, 0, by], "이동: 손목 180도 돌리기", speed)
            rows[key + turned] = self.measure(f"재는 중: {PHASES[key]}{', 돌림' if turned else ''}")
            if key == "held":
                self.see(turned)
            elif turned in self.frames:                      # 들고 찍은 것과 같은 자세의 빈손 사진
                back = self.side_eye.grab(*self.frames[turned]["at"])
                self.backs[turned] = self.without_lying(back) if getattr(self, "erase_lying", False) else back
        self.spin(here, "이동: 손목 되돌리기", speed)
        if self.view is not None:
            self.spin(up, "이동: 손목 되돌리기 전 자세로", FLOOR_SPIN)
            if sliding:
                self.line(low, f"이동: {HOVER:.0f}mm 높이로 내려가기")
                self.slide(self.found.grasp.point, f"이동: {HOVER:.0f}mm 띄운 채 잡았던 자리로 돌아가기")
                self.away = None                             # 돌아오는 길에 놓쳐도 위의 길로 돌아온다
            else:
                self.line(max(carry_z, self.robot.posx()[2]), "이동: 옮기는 높이로 올라가기")
                self.carry(top, "이동: 잡았던 자리 위로 돌아가기")
                if key == "held":
                    self.away = None
                    self.line(low, "이동: 원래 높이로 내려가기")

    def webcam_angles(self):
        """돌리기 전과 180도 돌린 뒤 웹캠으로 본 기울기(도, 화살표 쪽이 올라가면 +). 못 쟀으면 None"""
        return tuple(getattr(self, "looks", {}).get(k, (None, ""))[0] for k in ("held", "held" + TURNED))

    def see(self, turned):
        """들고 있는 공구를 웹캠으로 찍어 둔다. 기울기는 놓은 뒤 같은 자세의 빈손 사진과 견줘 잰다(webcam_now)."""
        self.check_held()
        x, y, z = self.robot.posx()[:3]
        heading = self.found.grasp.handle_deg + self.yawed + (180 if turned else 0)
        eye = self.side_eye
        self.frames[turned] = eye.grab(x, y, z - TIP, heading)
        name = "180도 돌린 뒤: " if turned else "돌리기 전: "
        eye.lines = [*(eye.lines[:1] if turned else []), name + "찍음. 놓은 뒤 빈손 사진과 견줘 잽니다"]
        eye.drawn = None
        self.check_held()
        log.info(f"웹캠 사진을 찍었습니다({name[:-2]}). 놓은 뒤 같은 자세의 빈손 사진과 견줘 기울기를 잽니다.")

    def webcam_now(self):
        """찍어 둔 사진으로 기울기를 잰다. 빈손 사진이 없으면(도중에 놓쳤으면) YOLO로만 찾아본다."""
        eye, lines = self.side_eye, []
        for turned in ("", TURNED):
            if turned not in self.frames or "held" + turned in self.looks:
                continue
            got = eye.measure(self.frames[turned], self.backs.get(turned))
            deg, why = got["deg"], got["why"]
            self.looks["held" + turned] = deg, why
            self.how[turned] = got["how"]
            self.pictures["webcam" + turned] = got["crop"]
            self.captures[turned] = got["full"]
            if got["outline"] is not None:
                eye.drawn = got["outline"].astype(np.int32)
            if deg is not None and got["how"] == "빈손 사진과 비교":      # 사람이 표시하지 않아도 되는 옆모습 학습 자료
                try:
                    x, y, z, heading = self.frames[turned]["at"]
                    stem = save_sample(os.path.join(settings.DATA_DIR, "webcam_dataset"), self.frames[turned]["img"], got["outline"],
                                       self.options.tool, dict(time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), degrees=round(deg, 2),
                                                               turned=bool(turned), grip_mm=round(self.offset(), 1), x=round(x, 1),
                                                               y=round(y, 1), z=round(z, 1), heading=round(heading, 1)))
                    log.info(f"학습 자료를 남겼습니다: webcam_dataset/images/{stem}.jpg")
                except Exception as e:                       # 자료를 못 남겨도 재기는 계속한다
                    log.warning(f"학습 자료를 남기지 못했습니다: {e}")
            name = "180도 돌린 뒤: " if turned else "돌리기 전: "
            lines.append(name + (lean(deg) + f" ({got['how']})" if deg is not None else f"못 잼 ({why})"))
            log.info(f"웹캠으로 본 기울기({name[:-2]}): " + (f"{deg:+.1f}도 (화살표 쪽이 올라가면 +, {got['how']})" if deg is not None else f"못 잼, {why}"))
        if lines:
            heavy, mean, note = see_side(self.looks)
            eye.lines = [*lines, "둘의 평균: " + (lean(mean) if mean is not None else "모름") + (f" ({note})" if note else "")]

    def save_captures(self, extra=()):
        """잴 때의 웹캠 화면 전체를, 잰 값과 판단을 적어 ~/gadgetool_data/webcam_captures/에 남긴다.
        사람이 찍힐 수 있어 저장소(docs/devlog/files)에는 넣지 않는다. 저장소에는 잡은 곳 둘레만 자른 사진이 들어간다."""
        if not self.captures:
            return
        try:
            folder = os.path.join(settings.DATA_DIR, "webcam_captures")
            os.makedirs(folder, exist_ok=True)
            v, o = getattr(self, "verdict", None), self.options
            heavy, mean, note = see_side(self.looks)
            common = [f"{o.tool or '공구'}  {datetime.now():%Y-%m-%d %H:%M:%S}",
                      f"잡은 곳: 가운데에서 화살표 쪽으로 {self.offset():+.0f}mm, 쥐는 힘 {self.force:g}N",
                      f"기우는 힘 {v.moment:+.3f}Nm (오차 {v.limit:.3f}), 느껴진 무게 {v.weight / 9.80665e-3:.0f}g" if v else "토크: 판단 못 함",
                      "웹캠 평균: " + (lean(mean) if mean is not None else "모름") + (f" ({note})" if note else ""), *extra]
            stamp = datetime.now().strftime("%m%d_%H%M%S")
            for turned, img in self.captures.items():
                if img is None:
                    continue
                deg, why = self.looks.get("held" + turned, (None, ""))
                head = ("180도 돌린 뒤: " if turned else "돌리기 전: ") + (lean(deg) + f" ({self.how.get(turned, '')})" if deg is not None else f"못 잼 ({why})")
                shown = self.pen.write(img.copy(), [(t, 14, 10 + 34 * k, (0, 230, 255), 28) for k, t in enumerate([head, *common])])
                file = os.path.join(folder, f"{stamp}_{o.tool or 'tool'}_{self.offset():+.0f}mm_{'turned' if turned else 'before'}.jpg")
                cv2.imwrite(file, shown, [cv2.IMWRITE_JPEG_QUALITY, 90])
                log.info(f"웹캠 화면 저장: {file}")
        except Exception as e:                               # 사진을 못 남겨도 재기는 계속한다
            log.warning(f"웹캠 화면을 저장하지 못했습니다: {e}")

    def conclude(self, when, rows, width):
        self.webcam_now()
        answer = super().conclude(when, rows, width)
        self.record()
        if not getattr(self, "capture_later", False):        # tool_balance는 판단까지 적어 따로 남긴다
            self.save_captures()
        return answer

    def record(self):
        """tool_tilt가 저장한 기록에 웹캠의 결과를 더한다."""
        file, text = self.saved / "meta.json", self.saved / "result.md"
        meta = json.loads(file.read_text(encoding="utf-8"))
        meta["webcam"], lines = self.webcam_result(meta["head"], meta["side"])
        file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        old = text.read_text(encoding="utf-8").replace("관절 토크만 썼고 카메라로 기울기를 보지 않았다.", "관절 토크로 판단하고, 웹캠으로 본 기울기와 견주었다.")
        text.write_text(old + "\n".join(["", *lines]), encoding="utf-8")
        self.save_pictures()

    def webcam_result(self, head, torque_side=None):
        """(meta.json에 넣을 것, result.md에 넣을 줄들)"""
        seen, mean, why = see_side(self.looks)
        side = None if not seen else (("head", "handle") if head else ("arrow", "back"))[seen < 0]
        before, after = (self.looks.get(k, (None, "재지 않음")) for k in ("held", "held" + TURNED))
        said = [f"{d:+.1f}도" if d is not None else f"못 잼({w})" for d, w in (before, after)]
        same = "" if not (side and torque_side) else " → 토크와 같음" if side == torque_side else " → **토크와 다름**"
        log.info(f"웹캠의 판단: {SIDES[side]}{' - ' + why if why else ''}{same}")
        return dict(side=side, degrees=mean, why=why, before=before, after=after, turned=self.yawed), [
            "## 웹캠으로 본 기울기", "", f"- **무거운 쪽: {SIDES[side]}**" + (f" ({why})" if why else "") + same,
            f"- 돌리기 전 {said[0]}, 180도 돌린 뒤 {said[1]} (화살표 쪽이 올라가면 +)",
            f"- 옆모습이 보이게 먼저 돌린 각: {self.yawed:+.0f}도(위에서 보아 반시계가 +)", ""]

    def save_pictures(self):
        for name, picture in self.pictures.items():
            if picture is not None:
                cv2.imwrite(str(self.saved / f"{name}.png"), picture)

    def keep(self, when, why):
        """끝까지 못 했을 때, 그때까지의 웹캠 사진과 잰 토크를 따로 남긴다. 토크로 무거운 쪽을 판단하지는 않는다."""
        self.webcam_now()
        self.save_captures([f"끝까지 못 함: {why}"])
        g, o = self.found.grasp, self.options
        meta = dict(name=f"tilt-{o.tool or 'tool'}-failed", time=when, commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g,
                    note=o.note, force=self.force, clear=self.clear, axis_deg=g.handle_deg, head=g.head, grip_offset=self.offset(),
                    failed=why, measured=list(self.rows))
        meta["webcam"], lines = self.webcam_result(g.head)
        self.saved = torque_log.OUT / f"{when.replace(':', '').replace(' ', '-')}-{meta['name']}"
        self.saved.mkdir()
        self.save_pictures()
        with open(self.saved / "data.csv", "w", newline="", encoding="utf-8") as f:      # tool_tilt의 기록과 같은 꼴
            w = csv.writer(f)
            w.writerow(["phase", "time"] + [f"{n}{i}" for n in ("q", "jts") for i in range(1, 7)])
            for k, v in self.rows.items():
                w.writerows([k, f"{r[0]:.3f}", *(f"{x:.5g}" for x in r[1:])] for r in v)
        (self.saved / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (self.saved / "result.md").write_text("\n".join([
            f"# {o.tool or '공구'} 기울기 재기: 끝까지 못 함", "", f"- 시각: {when}", f"- **까닭: {why}**",
            f"- 잡은 곳: 가운데에서 {self.offset():+.0f}mm(화살표 쪽이 +), 쥐는 힘 {self.force}N, 바닥 여유 {self.clear}mm",
            f"- 토크를 잰 횟수: 4번 가운데 {len(self.rows)}번(data.csv). 빈손과 견주지 못하면 무거운 쪽을 판단할 수 없다", "", *lines]), encoding="utf-8")
        log.info(f"끝까지 못 했지만 그때까지의 기록을 남겼습니다: {self.saved}")


class SideTilt(Side, Tilt):
    pass


class SidePoints(Side, Points):
    pass


class SideBalance(Side, Balance):
    """옮겨 잡으며 무게중심을 찾되, 잡을 때마다 웹캠으로 처진 쪽을 보고 그쪽으로 토크만큼 옮긴다. tool_balance run --webcam"""


def main():
    a = parse()
    if a.click:
        raise Stop("--click은 tool_tilt에서만 쓸 수 있습니다.")
    if not torque_log.OUT.is_dir():
        raise Stop(f"{torque_log.OUT} 폴더가 없습니다. 저장소 맨 위 폴더에서 실행하세요.")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    t = (SidePoints if a.points else SideTilt)(settings.load())
    t.options, t.roi, t.force, t.clear, t.yolo = a, WHOLE, a.force, a.clear, not a.no_yolo
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            t.web = Web(t.ros.node)
        t.check() if a.what == "check" else t.run(a.times)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        t.close()


def cli():
    start(main)


if __name__ == "__main__":
    cli()
