#!/usr/bin/env python3
"""
바닥에 누운 공구를 집어 3cm 들었다가 제자리에 내려놓는다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy)

  ros2 run gt_control tool_pick check      지금 화면에서 공구를 찾아 잡을 곳과 높이를 보여 준다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_pick run        3번 집는다. 횟수는 run 5처럼 바꾼다.
  --roi x,y,w,h                            공구를 찾을 상자(1280x720 화면의 픽셀)
  --force 30 --clear 0.5                   더 세게, 바닥 여유를 줄여 더 깊게 문다. 책상 높이(table_z)가 맞아야 한다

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
from gt_control.grasp import CLEAR, grip_height, tip_length
from gt_control.posture import candidates, follow
from gt_control.robot import Stop
from gt_control.ruler_hover import note, start
from gt_control.auto_calib import forward
from gt_control.scene_scan import GOOD, Scan
from gt_control.space import Space, between, inside
from gt_control.tool_shoot import HOME, TIP, Web

log = get_logger("tool_pick")

ROI = (160, 60, 960, 580)     # 공구를 찾을 상자: x, y, 너비, 높이(픽셀)
WHOLE = (0, 0, 1280, 720)     # 상자 없이 화면 전체에서 찾을 때 roi에 넣는다
LOWEST, TALLEST = 8.0, 120.0  # 바닥에서 이만큼(mm) 솟은 것을 공구로 본다
RAISED = 0.3                  # 화면에서 찾은 윤곽 안이 이만큼은 솟아 있어야 공구로 본다
SMALLEST = 600.0              # 이보다 작은 덩어리(mm2)는 버린다
HOLE_MISS = 0.35              # 찾은 구멍의 지름이 등록한 지름과 이 비율까지 달라도 받는다. 깊이 가장자리가 번져 작게 보인다
DARK = 18.0                   # 컬러로 찾을 때 책상보다 이만큼(회색 단계) 어두우면 공구로 본다
RING_END = 0.25               # 컬러 윤곽의 양 끝에서 길이의 이 비율 안을 고리 바깥 원으로 본다
RING_MISS = 3.5               # 컬러로 잰 큰 고리의 구멍이 등록한 지름과 이만큼(mm) 넘게 다르면 다른 공구로 본다
MARGIN = 6                    # YOLO 윤곽을 이만큼(픽셀) 넓혀 그 안에서 고리를 찾는다
RING_GAP = 3.0                # 두 고리 안쪽 밝은 곳의 지름이 이만큼(mm) 넘게 달라야 큰 고리를 고른다
FLOOR_GAP = 15.0              # 카메라로 본 바닥과 설정한 책상 높이의 허용 차이
UP = 150.0                    # 홈포즈에서 이만큼 올라가 바닥을 본다. 홈포즈에서는 19cm 망치가 화면에 겨우 들어온다
ABOVE = 150.0                 # 잡을 높이보다 이만큼 위에서 똑바로 내려간다
RAISE = 30.0                  # 집은 뒤 드는 높이
HOLD = 3.0                    # 든 채로 떨어지지 않는지 보는 시간(초)
DOWN = 30.0                   # 오르내리는 속도(mm/초)
FORCE = 20                    # 쥐는 힘(N)
EMPTY = 4.0                   # 오므린 폭이 이보다 작으면 못 잡은 것이다
SLIP = 3.0                    # 드는 동안 폭이 이만큼 변하면 미끄러진 것이다


class Dropped(Stop):
    """들고 있던 공구를 놓쳤다. 닫힌 손가락으로 내려가면 떨어진 공구를 누른다."""


class Several(Stop):
    """물건이 여럿인데 찾는 공구를 고르지 못했다. 깊이로 가장 큰 것을 잡으면 다른 공구일 수 있다."""


class Found(NamedTuple):
    grasp: object             # gt_vision의 Grasp
    outline: np.ndarray       # 화면 속 윤곽(픽셀)
    top: float                # 바닥에서 잡을 곳의 윗면까지
    floor: float              # 잡을 곳의 바닥 높이(로봇 좌표)
    middle: tuple             # 공구 길이의 가운데(로봇 좌표). 공구가 움직였는지 볼 때 쓴다
    hole: tuple = None        # 찾은 구멍 (x, y, 지름 mm). 구멍에 거는 공구만
    by_eye: bool = False      # 화면에서 찾은 윤곽을 썼는지. 아니면 깊이로만 찾은 것이다


def central(x, y):
    """화면 가운데 쪽(ROI)인가. 가장자리에는 로봇 받침이나 치워 둔 공구가 보인다."""
    return ROI[0] <= x < ROI[0] + ROI[2] and ROI[1] <= y < ROI[1] + ROI[3]


def choose(outlines, high, roi):
    """화면에서 찾은 윤곽들 가운데 상자 안에 있고 바닥에서 솟은 가장 큰 것. (상자 안의 마스크, 윤곽). 없으면 None.
    화면 전체(WHOLE)를 볼 때는 화면 가운데 쪽(ROI)에 있는 것이 먼저다."""
    x0, y0, w, h = roi
    best = None
    order = 0, 0
    for line in outlines:
        line = np.int32(line)
        mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [line - [x0, y0]], 1) > 0
        cx, cy = line.mean(0) - [x0, y0]
        if not (0 <= cx < w and 0 <= cy < h) or (mask & high).sum() < RAISED * mask.sum():
            continue                                         # 상자 밖의 공구, 그림이나 그림자처럼 납작한 것
        rank = central(cx + x0, cy + y0), mask.sum()
        if best is None or rank > order:
            best, order = (mask, line), rank
    return best


def holes(me, K, T, z, x0=0, y0=0):
    """덩어리 안에 뚫린 구멍들 [(x, y, 지름 mm)]. 구멍 너머로 바닥이 보이는 곳이다. 열린 입(스패너 끝)은 막혀 있지 않아 빠진다"""
    contours, tree = cv2.findContours(me.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c, (_, _, _, parent) in zip(contours, tree[0] if tree is not None else []):
        if parent < 0 or len(c) < 8:
            continue
        flat = to_plane(c[:, 0] + [x0, y0], K, T, z)
        area = abs(cv2.contourArea(flat.astype(np.float32)))
        if area > 10:
            out.append((*map(float, flat.mean(0)), float(2 * np.sqrt(area / np.pi))))
    return out


def ground(dep, K, T, table, roi):
    """상자 안의 점(로봇 좌표), 깊이가 믿을 만한 곳, 바닥 면 [기울기 x, 기울기 y, 높이], 바닥에서 잰 높이"""
    x0, y0, w, h = roi
    where = "화면" if tuple(roi) == WHOLE else "노란 상자"
    v, u = np.mgrid[y0:y0 + h, x0:x0 + w]
    z = dep[y0:y0 + h, x0:x0 + w].astype(float)
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1) @ T[:3, :3].T + T[:3, 3]
    seen = (z > GOOD[0]) & (z < GOOD[1])
    near = (u >= ROI[0]) & (u < ROI[0] + ROI[2]) & (v >= ROI[1]) & (v < ROI[1] + ROI[3]) if tuple(roi) == WHOLE else np.ones_like(seen)
    low = P[seen & near & (np.abs(P[..., 2] - table) < 40)]  # 가장자리의 나무판과 받침은 책상 면과 높이가 달라 바닥을 맞출 때 뺀다
    if len(low) < 0.1 * near.sum():
        raise Stop(f"{where} 안에서 바닥이 보이지 않습니다. 카메라가 바닥에서 30~90cm 위에서 내려다보는지 확인하세요.")
    flat = [0.0, 0.0, float(np.median(low[:, 2]))]
    for _ in range(4):                                       # 공구를 빼고 바닥 면을 맞춘다
        on = low[np.abs(low[:, 2] - low[:, :2] @ flat[:2] - flat[2]) < 6]
        flat = np.linalg.lstsq(np.c_[on[:, :2], np.ones(len(on))], on[:, 2], rcond=None)[0]
    return P, seen, flat, P[..., 2] - P[..., :2] @ flat[:2] - flat[2]


def find(dep, K, T, table, q, roi=ROI, outlines=(), at=None, exact=False, within=None, from_head=None, hole=None, lowest=LOWEST, bgr=None, regions=None):
    """outlines(화면에서 찾은 공구 윤곽들, 픽셀)가 있으면 그 가운데 하나를, 없으면 상자 안에서 바닥보다 솟은 가장 큰 덩어리를 찾아, 가운데 근처에서 손끝 면이 넓게 닿는 곳을 잡을 점으로 정한다.
    at=(거리, 방향)을 주면 가운데 대신 그만큼 떨어진 곳을 잡는다. exact면 닿는 넓이를 따지지 않고, within이면 그 사이의 넓게 닿는 곳을 고른다(gt_vision.grasp.plan).
    from_head가 있으면 머리 끝에서 그만큼(mm) 떨어진 손잡이를 잡는다.
    hole(지름 size, 구멍에서 잡을 곳까지 grip, 두께 thick, mm)이 있으면 구멍에서 grip만큼 떨어진 손잡이를 잡는다.
    구멍은 컬러 사진(bgr)이 있으면 컬러로 먼저 찾는다. 얇은 렌치는 깊이로는 고리와 구멍이 뭉개져 보이지 않는다.
    컬러로 못 찾으면 깊이로 다시 찾는다. regions(YOLO가 그 공구라고 본 윤곽들)가 있으면 컬러로는 그 안에서만 찾는다."""
    by_depth = dict(outlines=outlines, at=at, exact=exact, within=within)
    if hole and bgr is not None:
        try:
            return find_ring(bgr, dep, K, T, table, q, roi, hole, regions)
        except Several:
            raise
        except Stop as e:
            first = e
        try:
            return find_depth(dep, K, T, table, q, roi, from_head, hole, lowest, **by_depth)
        except Stop:
            raise first
    return find_depth(dep, K, T, table, q, roi, from_head, hole, lowest, **by_depth)


def find_depth(dep, K, T, table, q, roi, from_head, hole, lowest, outlines=(), at=None, exact=False, within=None):
    """깊이로 솟은 덩어리를 찾는다. outlines가 있으면 화면에서 찾은 윤곽을 먼저 쓴다"""
    x0, y0, w, h = roi
    where = "화면" if tuple(roi) == WHOLE else "노란 상자"
    P, seen, flat, height = ground(dep, K, T, table, roi)
    z = dep[y0:y0 + h, x0:x0 + w].astype(float)

    up = seen & (height > lowest)                           # 얇은 렌치(7mm)는 lowest를 낮춰야 보인다
    up[up] = ~inside(P[up], q, 25)                           # 화면에 보이는 그리퍼는 뺀다
    mask = cv2.morphologyEx(up.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9)))
    seen_by_eye = choose(outlines, cv2.dilate(mask, np.ones((9, 9))) > 0, roi)
    if seen_by_eye:
        mask = seen_by_eye[0].astype(np.uint8)
    n, name, stat, center = cv2.connectedComponentsWithStats(mask)
    size = [stat[k, 4] * (np.median(z[(name == k) & seen]) / K[0, 0]) ** 2 for k in range(1, n)]
    if not size or max(size) < SMALLEST:
        raise Stop(f"{where} 안에 솟은 물건이 없습니다. 공구를 {where} 안에 놓아 주세요.")
    k = max((k for k in range(1, n) if size[k - 1] >= SMALLEST), key=lambda k: (central(*(center[k] + [x0, y0])), size[k - 1]))
    x, y, bw, bh = stat[k, :4]
    if seen_by_eye:
        (x, y), (bw, bh) = seen_by_eye[1].min(0) - [x0, y0], np.ptp(seen_by_eye[1], axis=0)
    if x < 3 or y < 3 or x + bw > w - 3 or y + bh > h - 3:
        raise Stop(f"물건이 {where} 밖으로 나갔습니다. 공구 전체를 {where} 안에 놓아 주세요.")
    me = name == k
    if np.percentile(height[me & up], 95) > TALLEST:
        raise Stop("물건이 너무 높습니다. 공구를 눕혀 놓았는지, 손이 보이지 않는지 확인하세요.")

    outline = max(cv2.findContours(me.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0] + [x0, y0]
    base = float(np.median(P[me & up][:, 2]))                # 윤곽을 이 높이의 면에 놓고 mm로 바꾼다
    spot = None
    try:
        flat_outline = to_plane(outline, K, T, base)
        if hole:
            near = [h for h in holes(me, K, T, base, x0, y0) if abs(h[2] - hole["size"]) <= HOLE_MISS * hole["size"]]
            if not near:
                seen_holes = ", ".join(f"{h[2]:.0f}" for h in holes(me, K, T, base, x0, y0)) or "없음"
                raise Stop(f"지름 {hole['size']:.0f}mm쯤인 구멍을 찾지 못했습니다(본 구멍: {seen_holes}). 구멍이 위로 뚫려 보이게 눕혀 주세요.")
            spot = min(near, key=lambda h: abs(h[2] - hole["size"]))
            g = plan(flat_outline, hole=spot[:2], grip=hole["grip"])
        elif from_head:
            g = plan(flat_outline)
            if not g.head:
                raise Stop("어느 쪽이 머리인지 가리지 못했습니다. 공구 전체가 상자 안에 보이게 놓아 주세요.")
            g = plan(flat_outline, ratio=from_head / g.length)
        else:
            g = plan(flat_outline, tops=np.c_[P[me & up][:, :2], height[me & up]], at=at, exact=exact, within=within)
    except CannotGrasp as e:
        raise Stop(f"{e}.")
    return finish(g, flat_outline, outline, me & up, me, P, seen, flat, height, spot, by_eye=bool(seen_by_eye))


def circle(pts):
    """점들에 맞춘 원 (가운데 x, y, 반지름). 손잡이로 이어지는 점은 두 번째에 뺀다"""
    A, b = np.c_[2 * pts, np.ones(len(pts))], (pts ** 2).sum(1)
    keep = np.ones(len(pts), bool)
    for _ in range(2):
        cx, cy, k = np.linalg.lstsq(A[keep], b[keep], rcond=None)[0]
        r = float(np.sqrt(max(k + cx * cx + cy * cy, 0)))
        keep = np.abs(np.hypot(*(pts - [cx, cy]).T) - r) < max(3.0, 0.1 * r)
    return float(cx), float(cy), r, int(keep.sum())


def near_region(outline, shape, x0, y0):
    """YOLO 윤곽을 조금 넓힌 자리. 윤곽이 고리 끝을 몇 픽셀 놓쳐도 고리의 바깥 원이 잘리지 않게 한다."""
    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [np.rint(np.asarray(outline) - [x0, y0]).astype(np.int32)], 1)
    return cv2.dilate(out, np.ones((2 * MARGIN + 1,) * 2))


def two_ends(part, box, dark, px, hole):
    """덩어리 하나의 양 끝에서 고리를 찾아 (덩어리, 윤곽, 큰 고리). 등록한 공구가 아니면 Stop"""
    h, w = part.shape
    x, y, bw, bh = box
    if x < 3 or y < 3 or x + bw > w - 3 or y + bh > h - 3:
        raise Stop("물건이 상자 밖으로 나갔습니다. 공구 전체를 노란 상자 안에 놓아 주세요.")
    me = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15))).astype(bool)
    outline = max(cv2.findContours(me.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    body = float(np.median(dark[part]))                      # 공구 몸통이 책상보다 어두운 정도
    pts = outline.astype(float)                              # 픽셀에서 고리 원을 맞춘다
    mid = pts.mean(0)
    along = (pts - mid) @ np.linalg.svd(pts - mid)[2][0]
    length = along.max() - along.min()
    rings = []
    for side in (1, -1):
        cx, cy, r, used = circle(pts[side * along > (side * along).max() - RING_END * length])
        yy, xx = np.mgrid[0:h, 0:w]
        inner = np.hypot(xx - cx, yy - cy) < 0.8 * r
        light = inner & (dark < 0.65 * body)                 # 고리 안에서 공구보다 밝은 곳 = 구멍. 구멍 안은 그늘져 책상보다는 어둡다
        rings.append((cx, cy, 2 * r * px, 2 * np.sqrt(light.sum() / np.pi) * px, used))
    for _, _, outer, _, used in rings:
        if used < 20 or not hole["size"] * 0.9 < outer < hole["size"] + 30:
            raise Stop(f"양 끝에서 고리 모양을 찾지 못했습니다(바깥 지름 {', '.join(f'{r[2]:.0f}' for r in rings)}mm). 고리가 위로 보이게 눕혀 주세요.")
    big, small = sorted(rings, key=lambda r: -r[3])
    if big[3] - small[3] < RING_GAP:
        raise Stop(f"어느 고리가 큰 구멍인지 가리지 못했습니다(안쪽 {big[3]:.0f}, {small[3]:.0f}mm). 조명이나 그림자를 확인하세요.")
    if abs(big[3] - hole["size"]) > RING_MISS:
        raise Stop(f"큰 구멍이 {big[3]:.0f}mm라 등록한 {hole['size']:.0f}mm와 다릅니다. 다른 공구로 봅니다.")
    return me, outline, big


def find_ring(bgr, dep, K, T, table, q, roi, hole, regions=None):
    """컬러 사진에서 책상보다 어두운 덩어리를 공구로 보고, 양 끝 고리 원의 가운데를 구멍으로 본다.
    두 고리 가운데 안쪽 밝은 곳(구멍으로 보이는 책상)이 더 넓은 쪽, 즉 큰 구멍을 고른다.
    물건이 여럿이면 큰 구멍의 지름이 등록한 값과 맞는 하나를 고른다. 없거나 둘 이상이면 집지 않는다.
    regions는 YOLO가 그 공구라고 본 윤곽들(화면 픽셀)이다. None이면 YOLO 없이 찾는다."""
    x0, y0, w, h = roi
    P, seen, flat, height = ground(dep, K, T, table, roi)
    gray = cv2.cvtColor(bgr[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2GRAY)
    dark = cv2.medianBlur(gray, 101).astype(float) - gray   # 책상의 밝기를 빼서 그림자와 조명 차이를 없앤다
    mask = dark > DARK
    near_hand = np.zeros_like(mask)
    near_hand[seen] = inside(P[seen], q, 25)                 # 화면에 보이는 그리퍼는 뺀다
    mask &= ~near_hand
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5)))
    parts = [mask] if regions is None else [mask & near_region(p, mask.shape, x0, y0) for p in regions]
    dist = float(np.median(np.linalg.norm(P[seen] - T[:3, 3], axis=1)))
    px = dist / K[0, 0]                                      # 바닥에서 한 픽셀의 길이(mm)
    big_ones = []
    for part in parts:
        n, name, stat, _ = cv2.connectedComponentsWithStats(part)
        order = sorted((k for k in range(1, n) if stat[k, 4] * px * px >= SMALLEST), key=lambda k: -stat[k, 4])
        big_ones += [(name == k, stat[k, :4]) for k in (order if regions is None else order[:1])]
    if not big_ones and regions is not None:
        raise Several("YOLO가 찾은 공구가 상자 안에 없습니다. 공구 전체를 노란 상자 안에 놓아 주세요.")
    if not big_ones:
        raise Stop("컬러 사진에서 책상보다 어두운 공구가 보이지 않습니다. 공구를 노란 상자 안에 놓아 주세요.")
    good, why = [], []
    for part, box in big_ones:
        try:
            good.append(two_ends(part, box, dark, px, hole))
        except Stop as e:
            why.append(e)
    if len(big_ones) == 1 and why:
        raise why[0] if regions is None else Several(str(why[0]))
    if len(good) != 1:
        raise Several(f"물건 {len(big_ones)}개 가운데 구멍이 {hole['size']:.0f}mm인 공구가 {len(good)}개입니다. "
                      + ("하나만 남겨 주세요." if good else "공구끼리 떨어뜨리고, 고리가 보이게 상자 안에 놓아 주세요. " + " / ".join(map(str, why))))
    me, outline, big = good[0]

    floor = float(np.median(P[seen & ~cv2.dilate(me.astype(np.uint8), np.ones((15, 15))).astype(bool)][:, 2]))
    base = floor + hole.get("thick", 0.0)                    # 윤곽과 고리는 공구 윗면에 있다
    try:
        flat_outline = to_plane(outline + [x0, y0], K, T, base)
        cx, cy = to_plane(np.array([[big[0] + x0, big[1] + y0]]), K, T, base)[0]
        spot = (float(cx), float(cy), float(big[3]))
        g = plan(flat_outline, hole=spot[:2], grip=hole["grip"])
    except CannotGrasp as e:
        raise Stop(f"{e}.")
    return finish(g, flat_outline, outline + [x0, y0], me & seen, me, P, seen, flat, height, spot, hole.get("thick", 0.0))


def finish(g, flat_outline, outline, body, me, P, seen, flat, height, spot, thick=0.0, by_eye=False):
    """잡을 곳의 높이를 재고, 손가락이 내려갈 자리에 다른 물건이 없는지 본다.
    thick이 있으면 잰 높이가 그보다 낮아도 thick으로 본다. 얇은 공구는 깊이로 낮게 보인다.
    by_eye면 화면에서 찾은 윤곽을 쓴 것이다."""
    way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
    ends = (flat_outline - g.point) @ way
    middle = tuple(g.point + way * (ends.min() + ends.max()) / 2)
    a, off = np.radians(g.close_deg), P[..., :2] - g.point
    across = np.abs(off @ [np.cos(a), np.sin(a)])
    along = np.abs(off @ [-np.sin(a), np.cos(a)])
    here = body & (along < 8) & (across < g.width / 2)
    if here.sum() < 20:
        raise Stop("잡을 곳의 높이를 잴 수 없습니다. 공구를 조금 돌려 놓아 주세요.")
    edge = 31 if by_eye else 9                          # 깊이는 물체 밖으로 번진다. 화면 윤곽은 번짐이 없어 더 넓게 뺀다
    other = seen & ~cv2.dilate(me.astype(np.uint8), np.ones((edge, edge))).astype(bool)
    finger = (along < 15) & (across > g.width / 2) & (across < g.open_to / 2 + 25)
    if (other & finger & (height > LOWEST)).sum() > 30 or (other & (np.hypot(*np.moveaxis(off, -1, 0)) < 90) & (height > 60)).sum() > 30:
        raise Stop("손가락이 내려갈 자리에 다른 물건이 있습니다. 치워 주세요.")
    top = max(float(np.percentile(height[here], 90)), thick)
    return Found(g, outline, top, float(flat[2] + np.dot(g.point, flat[:2])), middle, spot, by_eye)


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
    from_head = None          # 머리 끝에서 잡을 곳까지(mm). 걸이판에 거는 프로그램이 정한다
    regions = None            # YOLO가 찾는 공구라고 본 윤곽들. None이면 쓰지 않는다
    hole = None               # 구멍에 거는 공구면 {"size": 지름, "grip": 구멍에서 잡을 곳까지}(mm)
    marks = None              # 화면에 겹쳐 그릴 (윤곽, 벌릴 폭, 긴 방향). 로봇 좌표
    force = FORCE             # 쥐는 힘(N)
    clear = CLEAR             # 공구를 놓쳤을 때 손끝과 바닥 사이(mm)
    min_rise = LOWEST         # 바닥에서 이만큼(mm) 솟은 것을 공구로 본다
    bgr = None                # 마지막으로 찍은 컬러 사진. 구멍에 거는 공구는 컬러로 찾는다
    held = None               # 공구를 들고 있으면 처음 잡은 폭(mm). 이동하고 재는 내내 이 폭을 확인한다

    def connect_gripper(self):
        os.environ.setdefault("GT_RULER_CONFIG", settings.config_file())
        self.rg = grip.Rg2(grip.connect())
        log.info(f"그리퍼 폭 {self.rg.width():.0f}mm")

    def show(self, text, marks=(), draw=None):
        return super().show(text, marks, self.paint)

    def paint(self, img):
        x, y, w, h = self.roi
        if tuple(self.roi) != WHOLE:
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 220, 255), 2)
        if self.found and self.marks:                        # 팔이 움직여도 공구를 따라가게 지금 카메라 자리에서 다시 그린다
            T = self.camera(self.robot.posj())
            if min(((P - T[:3, 3]) @ T[:3, 2]).min() for P in self.marks) < 50:
                return img                                   # 카메라 옆이나 뒤에 있어 그릴 수 없다
            outline, bar, long = (np.clip(self.project(T, P), -5000, 5000) for P in self.marks)
            cv2.polylines(img, [np.int32(outline)], True, (0, 220, 0), 2)
            cv2.polylines(img, [np.int32(bar)], False, (255, 80, 0), 5)
            cv2.arrowedLine(img, *[tuple(int(t) for t in p) for p in long], (0, 0, 255), 3, tipLength=0.2)
            cv2.circle(img, tuple(int(t) for t in bar.mean(0)), 7, (0, 140, 255), -1)
            f = self.found                                   # 흰 점: 공구 길이의 가운데. 잡은 곳을 여기서부터 센다
            at = tuple(int(t) for t in np.clip(self.project(T, np.array([[*f.middle, f.floor + f.top]])), -5000, 5000)[0])
            cv2.circle(img, at, 7, (0, 0, 0), -1)
            cv2.circle(img, at, 5, (255, 255, 255), -1)
        return img

    outlines = ()             # 화면에서 찾은 공구 윤곽들. 비어 있으면 깊이로만 찾는다
    done = False              # 남은 횟수가 있어도 끝내려면 참으로 바꾼다

    def look(self, note):
        bgr, dep, q = super().look(note)
        self.bgr = bgr
        return bgr, dep, q

    def find(self, dep, q):
        return find(dep, self.K, self.camera(q), self.table, q, self.roi, self.outlines,
                    from_head=self.from_head, hole=self.hole, lowest=self.min_rise, bgr=self.bgr, regions=self.regions)

    def aim(self, dep, q):
        """공구를 찾고, 잡을 높이와 팔 자세를 정한다."""
        T = self.camera(q)
        found = self.find(dep, q)
        g, gap = found.grasp, found.floor - self.table
        log.info(f"공구: x {g.point[0]:.0f}, y {g.point[1]:.0f}, x축 {g.handle_deg:.0f}도, 길이 {g.length:.0f}, 가운데에서 {np.hypot(*np.subtract(g.point, found.middle)):.0f} 옆, 잡을 폭 {g.width:.0f}, 높이 {found.top:.0f}mm ({'화면 윤곽' if found.by_eye else '깊이 윤곽'})")
        if abs(gap) > FLOOR_GAP:
            raise Stop(f"카메라로 본 바닥이 설정한 책상 높이와 {gap:+.0f}mm 다릅니다. 판을 깔았으면 table_z를 다시 재세요.")
        got = grip_height(self.cfg["table_z"], self.cfg["table_width"], g.width, g.close_to, found.top, max(gap, 0.0), self.clear)   # 둘 중 높은 바닥을 믿는다
        if got is None:
            raise Stop(f"높이가 {found.top:.0f}mm뿐이라, 바닥에 닿지 않고는 잡을 수 없습니다.")
        z, tip, raised = got
        opened = tip + tip_length(g.width, self.cfg["table_width"]) - tip_length(g.open_to, self.cfg["table_width"])
        log.info(f"손끝 높이(바닥에서): 벌리고 내려가면 {opened:.0f}mm, 오므리면 {tip:.1f}mm. 공구를 위에서 {found.top - tip:.1f}mm 깊이로 뭅니다"
                 + (" (더 내려가면 놓쳤을 때 바닥에 닿습니다)." if raised else "."))
        first = self.shots[0]                                # 처음 자리 둘레는 사람이 비었다고 확인한 곳이다
        self.space = Space(self.table, first[2])
        for d, j in ((first[1], first[2]), (dep, q)):
            self.space.add(d, self.K, self.camera(j), j)
        self.space.stand(q)
        self.path, self.found, self.z = None, found, z
        ways = candidates(*g.point, g.close_deg, self.table, q, (0,), z - TIP - self.table, ABOVE)
        for _, name, above, down, why in ways:
            path = between(q, above)
            if not why and self.fits(above, down) and self.space.clear(path):
                self.path = path
                break
        a = np.radians(g.close_deg)
        ends = [[*(np.array(g.point) + s * g.open_to / 2 * np.array([np.cos(a), np.sin(a)])), found.floor + found.top] for s in (-1, 1)]
        b = np.radians(g.handle_deg)                         # 물체의 x축: 긴 방향, 머리 쪽이 +
        long = [[*(np.array(g.point) + d * np.array([np.cos(b), np.sin(b)])), found.floor + found.top] for d in (0, 50)]
        flat = to_plane(found.outline, self.K, T, found.floor + found.top)
        self.marks = np.c_[flat, np.full(len(flat), found.floor + found.top)], np.array(ends), np.array(long)
        if self.path is None:
            why = next((w for *_, w in ways if w), "") if all(w[4] for w in ways) else "가는 길이 비어 있는지 확인하지 못했습니다"
            raise Stop(f"그 자리까지 안전하게 갈 수 없습니다({why}). 공구를 화면 가운데 가까이 옮겨 주세요.")
        log.info(f"팔 자세: {name}, 가장 많이 도는 관절 {np.abs(self.path[-1] - q).max():.0f}도")

    def fits(self, above, down):
        """이 팔 자세로 하려는 일을 다 할 수 있는지. 잡은 뒤 더 움직이는 프로그램이 바꿔 쓴다."""
        return True

    def check_held(self):
        """들고 있어야 하는데 놓쳤으면 Dropped. '잡음' 신호는 손가락끼리 닿아도 켜질 수 있어 폭도 본다."""
        if self.held is None:
            return
        gripped, now = bool(self.rg.status() & grip.GRIPPED), self.rg.width()
        if not gripped or now <= EMPTY or abs(now - self.held) >= SLIP:
            raise Dropped(f"공구를 놓쳤습니다(폭 {self.held:.1f}mm -> {now:.1f}mm).")

    def rise_empty(self):
        """놓친 뒤에 닫힌 채로 올라간다. 내려가거나 그 자리에서 벌리면 떨어진 공구를 건드린다."""
        status, now = self.rg.wait(), self.rg.width()        # 놓친 직후에는 아직 오므라드는 중일 수 있다
        end = time.monotonic() + 3.0
        while self.robot.busy():                             # 정지 명령을 받은 팔이 다 멈춘 뒤에 올라간다
            if time.monotonic() > end:
                raise Stop("공구를 놓쳤는데 팔이 멈추지 않습니다. 비상정지 버튼을 누르세요.")
            time.sleep(0.05)
        self.held = None
        if status & grip.GRIPPED and now > EMPTY:            # 높이 들었다가 떨어뜨릴 수 있으니 사람에게 맡긴다
            raise Stop(f"공구가 손가락에서 미끄러져 멈췄습니다(지금 폭 {now:.1f}mm). 공구를 받치고 그리퍼를 벌려 주세요.")
        self.line(self.z + ABOVE, "이동: 올라가기")

    def line(self, z, text):
        """그 자리에서 수직으로 z까지. 공구를 들고 있으면 가는 동안 놓쳤는지도 본다."""
        pose = self.robot.posx()
        pose[2] = float(z)
        far = abs(self.robot.posx()[2] - z)

        def left():
            self.check_held()
            return float(np.linalg.norm(np.subtract(self.robot.posx()[:3], pose[:3]))), 0.0
        if far > 0.3:
            self.watch(lambda: self.robot.start_line(pose, DOWN), left, far / DOWN * 2 + 8, text)

    def fingers(self, width):
        """(움직인 뒤의 폭, 무언가를 잡았는지)"""
        self.rg.check_ready()
        self.rg.move(width, self.force)
        status = self.rg.wait()
        return self.rg.width(), bool(status & grip.GRIPPED)

    def caught(self, width, gripped):
        """잡았는지. '잡음' 신호가 켜져도 오므리라고 한 폭까지 다 닫혔으면 못 잡은 것이다."""
        self.marks = None                                    # 오므리면 공구가 움직이므로 찾은 자리를 더는 그리지 않는다
        return gripped and width > max(EMPTY, self.found.grasp.close_to + 2)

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
        width, gripped = self.fingers(self.found.grasp.close_to)     # 다 오므리지 않아 더 낮게 잡을 수 있다
        ok, why = self.caught(width, gripped), f"오므린 폭 {width:.1f}mm"
        if ok:
            self.held = width
            try:
                self.line(self.z + RAISE, "이동: 들기")
                end = time.monotonic() + HOLD
                while time.monotonic() < end:
                    self.show("들고 있는지 확인하는 중")
                    self.check_held()
                why += f", 든 뒤 {self.rg.width():.1f}mm"
                self.line(self.z, "이동: 내려놓기")
            except Dropped as e:
                self.rise_empty()
                return False, f"{why}, {e}"
            self.held = None
        self.fingers(open_to)
        self.line(self.z + ABOVE, "이동: 올라가기")
        return ok, why

    def check(self):
        self.connect_gripper()
        self.begin()
        self.bgr, dep, q = self.shots[0]
        self.aim(dep, q)
        self.ask("  화면의 파란 막대가 잡을 곳, 흰 점이 공구의 가운데, 빨간 화살표가 공구의 긴 방향(x)입니다. 다 봤으면 Enter: ", "잡을 곳")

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
        while tried < times and not self.done:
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
                moved = np.linalg.norm(np.subtract(self.find(dep, q).middle, self.found.middle))
            except Stop:
                moved = np.inf
            if moved > 5:
                log.info("찾은 뒤에 공구가 움직였습니다. 다시 찾습니다.")
                continue
            tried += 1
            cv2.imwrite(f"{folder}/{tried:02d}.png", self.paint(bgr.copy()))
            cv2.imwrite(f"{folder}/{tried:02d}_raw.png", bgr)   # 그림을 덧그리지 않은 것. 윤곽 찾기를 다시 시험할 때 쓴다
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


def parse_clear(text):
    try:
        clear = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"바닥 여유는 숫자(mm)로 쓰세요: {text}")
    if not 0.5 <= clear <= 10:
        raise argparse.ArgumentTypeError(f"바닥 여유는 0.5~10mm입니다: {text}")
    return clear


def grip_options(parser):
    """누운 공구를 잡는 프로그램이 함께 쓰는 옵션"""
    parser.add_argument("--force", type=grip.parse_force, default=FORCE, help=f"쥐는 힘(N), 기본 {FORCE}")
    parser.add_argument("--clear", type=parse_clear, default=CLEAR,
                        help=f"공구를 놓쳐 다 오므라들었을 때 손끝과 바닥 사이(mm), 기본 {CLEAR:g}. 작을수록 깊게 문다")


def main():
    parser = argparse.ArgumentParser(prog="tool_pick", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("times", nargs="?", type=int, default=3)
    parser.add_argument("--roi", type=lambda s: tuple(int(v) for v in s.split(",")), default=ROI)
    grip_options(parser)
    parser.add_argument("--web", action="store_true")
    a = parser.parse_args()
    if len(a.roi) != 4 or min(a.roi) < 0 or a.roi[2] < 50 or a.roi[3] < 50 or a.roi[0] + a.roi[2] > 1280 or a.roi[1] + a.roi[3] > 720:
        parser.error("--roi는 1280x720 화면 안의 x,y,너비,높이입니다")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    p = Pick(settings.load())
    p.roi, p.force, p.clear = a.roi, a.force, a.clear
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
