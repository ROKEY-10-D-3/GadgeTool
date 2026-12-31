#!/usr/bin/env python3
"""
바닥에 누운 공구를 집어 3cm 들었다가 제자리에 내려놓는다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy)

  ros2 run gt_control tool_pick check      지금 화면에서 공구를 찾아 잡을 곳과 높이를 보여 준다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_pick run        3번 집는다. 횟수는 run 5처럼 바꾼다.
  --roi x,y,w,h                            공구를 찾을 상자(1280x720 화면의 픽셀)
  --pliers                                 롱노즈처럼 손잡이가 벌어진 공구의 한쪽 손잡이를 집는다
  --force 30 --clear 0.5                   더 세게, 바닥 여유를 줄여 더 깊게 문다. 책상 높이(table_z)가 맞아야 한다

화면의 찾는 범위 안에 공구를 하나만 놓는다. 무슨 공구인지는 보지 않고, 상자에서 솟은 것 가운데 가장 큰 것을 집는다.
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
from gt_vision import plier
from gt_vision.grasp import HEAD, CannotGrasp, _profile, plan, to_plane
from rclpy.logging import get_logger

from gt_control.common import grip, settings
from gt_control.common.grasp import grip_height, tip_length
from gt_control.common.posture import candidates, follow
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import note, start
from gt_control.common.auto_calib import forward
from gt_control.common.scene_scan import GOOD, Scan
from gt_control.common.space import Space, between, inside
from gt_control.common.tool_shoot import HOME, HOME_WRIST, TIP, Web

log = get_logger("tool_pick")

ROI = (160, 60, 960, 580)     # 공구를 찾을 상자: x, y, 너비, 높이(픽셀)
WHOLE = (0, 0, 1280, 720)     # 상자 없이 화면 전체에서 찾을 때 roi에 넣는다
LOWEST, TALLEST = 8.0, 120.0  # 바닥에서 이만큼(mm) 솟은 것을 공구로 본다
RAISED = 0.3                  # 화면에서 찾은 윤곽 안이 이만큼은 솟아 있어야 공구로 본다
THIN_LOW = 3.0                # 롱노즈는 깊이로 5~8mm로 보인다(2026-12-29 실제 카메라). 그때 빈 책상은 3mm를 넘지 않았다
CONTRAST = 0.35               # 롱노즈를 색으로 딸 때, 가장 진한 곳과 책상의 차이에서 이 배수를 넘으면 공구로 본다. 그림자는 그보다 옅다
SMALLEST = 600.0              # 이보다 작은 덩어리(mm2)는 버린다
HOLE_MISS = 0.35              # 찾은 구멍의 지름이 등록한 지름과 이 비율까지 달라도 받는다. 깊이 가장자리가 번져 작게 보인다
DARK = 18.0                   # 컬러로 찾을 때 책상보다 이만큼(회색 단계) 어두우면 공구로 본다
RING_END = 0.25               # 컬러 윤곽의 양 끝에서 길이의 이 비율 안을 고리 바깥 원으로 본다
RING_MISS = 3.5               # 컬러로 잰 큰 고리의 구멍이 등록한 지름과 이만큼(mm) 넘게 다르면 다른 공구로 본다
MARGIN = 6                    # YOLO 윤곽을 이만큼(픽셀) 넓혀 그 안에서 고리를 찾는다
HOLE_LIGHT = 12.0             # 고리 안의 구멍은 고리보다 적어도 이만큼(회색 단계) 밝다
RING_GAP = 3.0                # 두 고리 안쪽 밝은 곳의 지름이 이만큼(mm) 넘게 달라야 큰 고리를 고른다
FLOOR_GAP = 15.0              # 카메라로 본 바닥과 설정한 책상 높이의 허용 차이
UP = 150.0                    # 홈포즈에서 이만큼 올라가 바닥을 본다. 홈포즈에서는 19cm 망치가 화면에 겨우 들어온다
ABOVE = 150.0                 # 잡을 높이보다 이만큼 위에서 똑바로 내려간다
RAISE = 30.0                  # 집은 뒤 드는 높이
HOLD = 3.0                    # 든 채로 떨어지지 않는지 보는 시간(초)
DOWN = 30.0                   # 오르내리는 속도(mm/초)
DEEP = 0.5                    # 다 오므라들었을 때 손끝과 바닥 사이(mm). 최대한 깊게 문다. board_take는 grasp.CLEAR(3mm)를 그대로 쓴다
FORCE = 40                    # 쥐는 힘(N). RG2의 최대. 2026-12-29 20N으로 들고 돌리다 손끝에서 돌아가 놓쳐 올렸다
NARROW = 10.0, 7.0            # 옆에 물건이 있을 때 공구와 손가락 사이의 한쪽 여유(mm). 보통은 grasp.SPARE
EMPTY = 4.0                   # 오므린 폭이 이보다 작으면 못 잡은 것이다
SLIP = 3.0                    # 드는 동안 폭이 이만큼 변하면 미끄러진 것이다


class Dropped(Stop):
    """들고 있던 공구를 놓쳤다. 닫힌 손가락으로 내려가면 떨어진 공구를 누른다."""


class Blocked(Stop):
    """손가락 자리가 막혔다. 다른 방법으로 다시 찾아도 집으면 안 된다."""


class Unclear(Stop):
    """화면을 넓혀도 집을 공구와 둘레를 확인하지 못했다."""


class Several(Stop):
    """물건이 여럿인데 찾는 공구를 고르지 못했다. 깊이로 가장 큰 것을 잡으면 다른 공구일 수 있다."""


class Found(NamedTuple):
    grasp: object             # gt_vision의 Grasp
    outline: np.ndarray       # 화면 속 윤곽(픽셀)
    top: float                # 바닥에서 잡을 곳의 윗면까지
    floor: float              # 잡을 곳의 바닥 높이(로봇 좌표)
    middle: tuple             # 공구 길이의 가운데(로봇 좌표). 공구가 움직였는지 볼 때 쓴다
    hole: tuple = None        # 찾은 구멍 (x, y, 지름 mm). 구멍에 거는 공구만
    seat: object = None       # 벌어진 손잡이 사이에서 후크가 받칠 곳(gt_vision.plier.Seat). 집게류만
    by_eye: bool = False      # 화면에서 찾은 윤곽을 썼는지. 아니면 깊이로만 찾은 것이다


def central(x, y):
    """화면 가운데 쪽(ROI)인가. 가장자리에는 로봇 받침이나 치워 둔 공구가 보인다."""
    return ROI[0] <= x < ROI[0] + ROI[2] and ROI[1] <= y < ROI[1] + ROI[3]


def most_overlap(choices):
    """(기본 상자와 겹친 픽셀 수, 후보) 중 가장 많이 겹친 것. 비슷한 것이 둘이면 멈춘다."""
    choices.sort(key=lambda pair: pair[0], reverse=True)
    if not choices or not choices[0][0]:
        return None
    if len(choices) > 1 and choices[1][0] * 2 >= choices[0][0]:
        raise Unclear("기본 상자에 걸친 공구 후보가 여러 개입니다. 집을 공구만 놓아 주세요.")
    return choices[0][1]


def choose(outlines, depth, roi, *, wide=False, size=None):
    """화면에서 고른 (마스크, 윤곽)과 넓힌 뒤 상자에 걸친 후보 수. 없으면 None과 0.
    처음부터 화면 전체를 보면 가운데 쪽이 먼저다. 넓혀 찾을 때는 기본 상자와 겹친 넓이로 고른다."""
    x0, y0, w, h = roi
    high = cv2.dilate(depth, np.ones((9, 9))) > 0
    choices = []
    best = None
    order = 0, 0
    for line in outlines:
        line = np.int32(line)
        mask = cv2.fillPoly(np.zeros((h, w), np.uint8), [line - [x0, y0]], 1) > 0
        cx, cy = line.mean(0) - [x0, y0]
        pixels = mask.sum()
        if not (0 <= cx < w and 0 <= cy < h) or (mask & high).sum() < RAISED * pixels:
            continue                                         # 상자 밖의 공구, 그림이나 그림자처럼 납작한 것
        if wide:
            x, y, rw, rh = ROI
            overlap = mask[y:y + rh, x:x + rw].sum()
            if overlap and size(mask, pixels) >= SMALLEST:
                choices.append((overlap, (mask, line)))
            continue
        rank = central(cx + x0, cy + y0), pixels
        if best is None or rank > order:
            best, order = (mask, line), rank
    return (most_overlap(choices) if wide else best), len(choices)


def holes(me, desk, K, T, z, x0=0, y0=0):
    """덩어리 안에 뚫린 구멍들 [(x, y, 지름 mm)]. 구멍 너머로 바닥이 보이는 곳이다. 열린 입(스패너 끝)은 막혀 있지 않아 빠진다"""
    contours, tree = cv2.findContours(me.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c, (_, _, _, parent) in zip(contours, tree[0] if tree is not None else []):
        if parent < 0 or len(c) < 8:
            continue
        x, y, w, h = cv2.boundingRect(c)
        region = np.s_[y:y + h, x:x + w]
        inner = cv2.fillPoly(np.zeros((h, w), np.uint8), [c - [x, y]], 1).astype(bool) & ~me[region]
        if (inner & desk[region]).sum() < 0.5 * inner.sum():
            continue                                         # 깊이가 빠진 곳을 구멍으로 세지 않는다
        flat = to_plane(c[:, 0] + [x0, y0], K, T, z)
        area = abs(cv2.contourArea(flat.astype(np.float32)))
        if area > 10:
            out.append((*map(float, flat.mean(0)), float(2 * np.sqrt(area / np.pi))))
    return out


def ground(dep, K, T, table, roi):
    """상자 안의 점(로봇 좌표), 깊이가 믿을 만한 곳, 바닥 면 [기울기 x, 기울기 y, 높이], 바닥에서 잰 높이"""
    x0, y0, w, h = roi
    where = "화면" if tuple(roi) == WHOLE else "찾는 범위"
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


def find(dep, K, T, table, q, roi=ROI, outlines=(), at=None, exact=False, within=None, from_head=None, hole=None, lowest=LOWEST, bgr=None, regions=None,
         *, widen=False, refine=False, on_roi=None, side=None):
    """outlines(화면에서 찾은 공구 윤곽들, 픽셀)가 있으면 그 가운데 하나를, 없으면 상자 안에서 바닥보다 솟은 가장 큰 덩어리를 찾아, 가운데 근처에서 손끝 면이 넓게 닿는 곳을 잡을 점으로 정한다.
    at=(거리, 방향)을 주면 가운데 대신 그만큼 떨어진 곳을 잡는다. exact면 닿는 넓이를 따지지 않고, within이면 그 사이의 넓게 닿는 곳을 고른다(gt_vision.grasp.plan).
    from_head가 있으면 머리 끝에서 그만큼(mm) 떨어진 손잡이를 잡는다.
    hole(지름 size, 구멍에서 잡을 곳까지 grip, 두께 thick, mm)이 있으면 구멍에서 grip만큼 떨어진 손잡이를 잡는다.
    구멍은 컬러 사진(bgr)이 있으면 컬러로 먼저 찾는다. 얇은 렌치는 깊이로는 고리와 구멍이 뭉개져 보이지 않는다.
    side(left, right)가 있으면 벌어진 두 손잡이 가운데 그쪽을 잡는다(gt_vision.plier).
    컬러로 못 찾으면 깊이로 다시 찾는다. regions(YOLO가 그 공구라고 본 윤곽들)가 있으면 컬러로는 그 안에서만 찾는다."""
    first = None
    if hole and bgr is not None:
        try:
            return find_ring(bgr, dep, K, T, table, q, roi, hole, regions, widen=widen, on_roi=on_roi)
        except (Blocked, Unclear, Several):
            raise
        except Stop as e:
            first = e
    try:
        return find_depth(dep, K, T, table, q, roi, from_head, hole, lowest, outlines, at, exact, within,
                          widen=widen, refine=refine, bgr=bgr, on_roi=on_roi, side=side)
    except Blocked:
        raise
    except Stop as e:
        if first:
            raise Stop(f"{first} 깊이로 다시 찾은 결과: {e}") from e
        raise


def close_gaps(mask, side, pad=True):
    """틈을 메울 때 상자 끝까지 번지지 않게 바깥에 여백을 둔다."""
    if not pad:
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((side, side)))
    n = side // 2
    closed = cv2.morphologyEx(np.pad(mask, n), cv2.MORPH_CLOSE, np.ones((side, side)))
    return closed[n:-n, n:-n]


def color_outline(bgr, me, desk, outline):
    """깊이 윤곽 안팎 10픽셀에서만 색으로 테두리를 고친다."""
    mask = me.astype(np.uint8)
    outer = cv2.dilate(mask, np.ones((21, 21))).astype(bool)
    around = cv2.dilate(mask, np.ones((41, 41))).astype(bool) & ~outer & desk
    if around.sum() < 100:
        return None
    table = np.median(bgr[around], axis=0)
    diff = np.zeros(me.shape, np.float32)
    diff[outer] = np.max(np.abs(bgr[outer] - table), axis=1)
    # 옅은 그림자는 빼고, 띠보다 안쪽은 깊이 그대로 둔다.
    edge = diff > max(32, np.median(diff[me]) * 0.68)
    if (edge & me).sum() < 0.55 * me.sum():
        return None
    core = cv2.erode(mask, np.ones((21, 21)))
    color = close_gaps(edge.astype(np.uint8) | core, 3)
    c = max(cv2.findContours(color, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    a, b = cv2.moments(outline), cv2.moments(c)
    if not 0.75 * a["m00"] < b["m00"] < 1.25 * a["m00"]:
        return None
    shift = [a[k] / a["m00"] - b[k] / b["m00"] for k in ("m10", "m01")]
    if np.hypot(*shift) > 0.05 * max(cv2.boundingRect(outline)[2:]):
        return None
    return c[:, 0]


def pliers_outline(bgr, dep, K, T, table):
    """화면 속 롱노즈의 윤곽(픽셀). 깊이로는 가장자리가 번져 손잡이 사이가 뭉개지므로 색으로 딴다.
    깊이로 솟은 곳과 이어진 것만 보므로 그림은 빠진다. 다른 공구가 옆에 있어도 손잡이가 벌어진 모양만 고른다."""
    _, seen, _, height = ground(dep, K, T, table, WHOLE)
    x, y, w, h = ROI
    near = np.zeros(seen.shape, np.uint8)                    # 가운데 쪽과 그 둘레. 로봇 받침과 책상 밖은 보지 않는다
    near[max(y - 60, 0):y + h + 60, max(x - 40, 0):x + w + 40] = 1
    up = cv2.morphologyEx((seen & (height > THIN_LOW)).astype(np.uint8) & near, cv2.MORPH_OPEN, np.ones((5, 5)))
    around = cv2.dilate(up, np.ones((41, 41))) & near
    desk = (near > 0) & (around == 0) & seen & (np.abs(height) < 3)
    if up.sum() < 500 or desk.sum() < 5000:
        raise Stop("책상에서 솟은 물건이 보이지 않습니다. 롱노즈를 화면 가운데에 놓아 주세요.")
    P = cv2.GaussianBlur(bgr, (3, 3), 0).astype(np.float32)
    v, u = np.nonzero(desk)
    pick = slice(None, None, max(len(v) // 20000, 1))        # 조명 때문에 책상 밝기가 한쪽으로 변하는 것을 면으로 맞춘다
    fit = np.linalg.lstsq(np.c_[u, v, np.ones(len(v))][pick], P[v, u][pick], rcond=None)[0]
    vv, uu = np.mgrid[:seen.shape[0], :seen.shape[1]]
    diff = np.abs(P - (uu[..., None] * fit[0] + vv[..., None] * fit[1] + fit[2])).max(2)
    n, spot = cv2.connectedComponents(around)                # 공구마다 색이 달라 문턱도 따로 정한다
    pale, found = True, []
    for k in range(1, n):
        here = spot == k
        if (here & (up > 0)).sum() < 500:
            continue
        deep = np.percentile(diff[here & (up > 0)], 90)
        if deep < 40:
            continue
        pale = False
        mask = close_gaps(((diff > CONTRAST * deep) & here).astype(np.uint8), 5)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(c) < 500:
                continue
            try:
                plier.fork(to_plane(c[:, 0], K, T, table + THIN_LOW))
            except CannotGrasp:
                continue
            found.append(c[:, 0])
    if pale:
        raise Stop("공구와 책상의 색이 비슷해 윤곽을 딸 수 없습니다.")
    if not found:
        raise Stop("손잡이가 벌어진 공구가 보이지 않습니다. 롱노즈를 벌어진 채로, 다른 공구와 닿지 않게 놓아 주세요.")
    if len(found) > 1:
        raise Several("손잡이가 벌어진 공구가 여러 개입니다. 집을 것만 남겨 주세요.")
    return found[0]


def areas(dep, K, T, table, roi, widen, on_roi):
    """공구는 기본 상자에서 먼저 찾고, 손가락 자리는 상자 밖까지 확인한다."""
    auto = widen and tuple(roi) == ROI
    scene = None
    for area in (roi, WHOLE) if auto else (roi,):
        if on_roi:
            on_roi(area)
        if scene is None:
            scene = ground(dep, K, T, table, WHOLE if auto else roi)
        P, seen, _, height = scene
        x, y, w, h = area
        part = np.s_[y:y + h, x:x + w] if auto else np.s_[:, :]
        yield area, P[part], seen[part], height[part], scene


def parts(mask, size_of):
    n, name, stat, center = cv2.connectedComponentsWithStats(mask)
    size = {k: size_of(name == k, stat[k, 4]) for k in range(1, n)}
    return name, size, stat, center


def overlaps(name, size):
    x, y, w, h = ROI
    overlap = np.bincount(name[y:y + h, x:x + w].ravel(), minlength=len(size) + 1)
    return [(overlap[k], k) for k in size if size[k] >= SMALLEST]


def candidate(name, size, center, roi, wide, empty):
    if wide:
        chosen = most_overlap(overlaps(name, size))
        if chosen is None:
            raise Unclear(empty)
        return chosen
    choices = [k for k in size if size[k] >= SMALLEST]
    if not choices:
        raise Stop(empty)
    if center is None:                                       # 컬러로 찾은 렌치
        return max(choices, key=size.get)
    return max(choices, key=lambda k: (central(*(center[k] + roi[:2])), size[k]))


def clipped(bounds, area, widen):
    x, y, bw, bh = bounds
    w, h = area[2:]
    if widen and tuple(area) == ROI:
        return x <= 0 or y <= 0 or x + bw >= w or y + bh >= h
    if x >= 3 and y >= 3 and x + bw <= w - 3 and y + bh <= h - 3:
        return False
    where = "화면" if tuple(area) == WHOLE else "찾는 범위"
    error = Unclear if widen and tuple(area) == WHOLE else Stop
    raise error(f"물건이 {where} 밖으로 나갔습니다. 공구 전체를 {where} 안에 놓아 주세요.")


def check_desk(me, desk):
    rim = cv2.dilate(me.astype(np.uint8), np.ones((31, 31))).astype(bool) & ~me
    if (rim & desk).sum() < 0.6 * rim.sum():
        raise Unclear("공구 둘레에 책상 면이 충분히 보이지 않습니다.")


def find_depth(dep, K, T, table, q, roi, from_head, hole, lowest, outlines=(), at=None, exact=False, within=None,
               *, widen=False, refine=False, on_roi=None, bgr=None, side=None):
    """깊이로 솟은 덩어리를 찾는다. outlines가 있으면 화면에서 찾은 윤곽을 먼저 쓴다"""
    auto = widen and tuple(roi) == ROI
    for area, P, seen, height, scene in areas(dep, K, T, table, roi, widen, on_roi):
        x0, y0, w, h = area
        wide = tuple(area) != tuple(roi)
        where = "화면" if tuple(area) == WHOLE else "찾는 범위"
        z = dep[y0:y0 + h, x0:x0 + w].astype(float)
        up = seen & (height > lowest)                        # 얇은 렌치(7mm)는 lowest를 낮춰야 보인다
        up[up] = ~inside(P[up], q, 25)                       # 화면에 보이는 그리퍼는 뺀다
        mask = cv2.morphologyEx(up.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5)))
        depth = close_gaps(mask, 9, auto and not wide)

        def size_of(part, pixels):
            return pixels * (np.median(z[part & seen]) / K[0, 0]) ** 2

        seen_by_eye, count = choose(outlines, depth, area, wide=wide, size=size_of)
        if seen_by_eye and (hole or auto):
            # 화면에서 한쪽 끝을 놓쳐도 같은 공구의 깊이로 잘린 곳과 구멍을 본다.
            labels, sizes, stat, _ = parts(depth, size_of)
            hits = np.bincount(labels[seen_by_eye[0]])[1:]
            match = hits.argmax() + 1 if len(hits) else None
            chosen = most_overlap(overlaps(labels, sizes)) if wide and count == 1 and not side else None
            if match is None or chosen is not None and chosen != match:
                seen_by_eye = None
            elif auto and clipped(stat[match, :4], area, widen):
                continue
        if side and outlines and not seen_by_eye:            # 깊이로 고르면 옆의 다른 공구를 잡을 수 있다
            if auto and not wide:
                continue
            raise Stop("롱노즈가 책상에서 솟아 보이지 않습니다. 화면 가운데에 놓아 주세요.")
        mask = seen_by_eye[0].astype(np.uint8) if seen_by_eye else depth
        name, size, stat, center = parts(mask, size_of)
        k = candidate(name, size, center, area, wide, f"{where} 안에 솟은 물건이 없습니다. 공구를 {where} 안에 놓아 주세요.")
        me = name == k
        desk = seen & (np.abs(height) < 6)
        outline = max(cv2.findContours(me.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
        bounds = stat[k, :4]
        if seen_by_eye:
            line = seen_by_eye[1]
            span = np.ptp(line, axis=0)
            if auto and not wide:
                span += 1                                    #  끝 픽셀까지 세어 깊이 윤곽의 폭과 맞춘다
            bounds = (*line.min(0) - [x0, y0], *span)
        elif refine and bgr is not None and bgr.shape == (*dep.shape, 3):
            color = color_outline(bgr[y0:y0 + h, x0:x0 + w], me, desk, outline)
            if color is not None:
                bounds = cv2.boundingRect(np.vstack((outline, color)))
                outline = color
        if clipped(bounds, area, widen):
            if not seen_by_eye:
                outlines = ()                                # 깊이로 찾았으면 넓힌 뒤에도 깊이로 고른다
            continue
        if wide:
            check_desk(me, desk)
        break
    if np.percentile(height[me & up], 95) > TALLEST:
        raise Stop("물건이 너무 높습니다. 공구를 눕혀 놓았는지, 손이 보이지 않는지 확인하세요.")

    outline = outline + [x0, y0]
    base = float(np.median(P[me & up][:, 2]))                # 윤곽을 이 높이의 면에 놓고 mm로 바꾼다
    spot = rest = None
    try:
        flat_outline = to_plane(outline, K, T, base)
        if hole:
            found = holes(labels == match if seen_by_eye else me, desk, K, T, base, x0, y0)
            axis = np.linalg.svd(flat_outline - flat_outline.mean(0), full_matrices=False)[2][0]
            along = flat_outline @ axis
            ends = []
            for side in (1, -1):
                edge = (side * along).max() - RING_END * np.ptp(along)
                end = [h for h in found if side * (h[:2] @ axis) > edge]
                if not end:
                    raise Stop("양 끝의 구멍이 모두 보이게 눕혀 주세요.")
                ends.append(max(end, key=lambda h: h[2]))
            spot, small = sorted(ends, key=lambda h: -h[2])
            if spot[2] - small[2] < RING_GAP:
                raise Stop(f"어느 고리가 큰 구멍인지 가리지 못했습니다(안쪽 {spot[2]:.0f}, {small[2]:.0f}mm).")
            if abs(spot[2] - hole["size"]) > HOLE_MISS * hole["size"]:
                raise Stop(f"지름 {hole['size']:.0f}mm쯤인 구멍을 찾지 못했습니다(큰 구멍: {spot[2]:.0f}mm).")
            g = plan(flat_outline, hole=spot[:2], grip=hole["grip"])
        elif side:
            g, rest = plier.plan(flat_outline, side), plier.seat(flat_outline)
        elif from_head:
            g = plan(flat_outline)
            if not g.head:
                raise Stop("어느 쪽이 머리인지 가리지 못했습니다. 공구 전체가 상자 안에 보이게 놓아 주세요.")
            g = plan(flat_outline, ratio=from_head / g.length)
        else:
            g = plan(flat_outline, tops=np.c_[P[me & up][:, :2], height[me & up]], at=at, exact=exact, within=within)
    except CannotGrasp as e:
        raise Stop(f"{e}.")
    found = finish(g, flat_outline, outline, me & up, me, *scene, spot, by_eye=bool(seen_by_eye))
    return found._replace(seat=rest)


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


def opening(gray, inner):
    """고리 안에서 구멍의 넓이(픽셀). 구멍 안도 그늘져서, 정해 둔 밝기가 아니라 그 고리 안의 밝은 쪽과 어두운 쪽을 가른다."""
    split = cv2.threshold(gray[inner].reshape(-1, 1), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    light = inner & (gray > split)
    if not light.any() or not (inner & ~light).any() or np.median(gray[light]) - np.median(gray[inner & ~light]) < HOLE_LIGHT:
        return 0
    return int(cv2.connectedComponentsWithStats(light.astype(np.uint8))[2][1:, 4].max())


def two_ends(part, gray, px, hole):
    """덩어리 하나의 양 끝에서 고리를 찾아 (덩어리, 윤곽, 큰 고리). 등록한 공구가 아니면 Stop"""
    h, w = part.shape
    me = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15))).astype(bool)
    outline = max(cv2.findContours(me.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    pts = outline.astype(float)                              # 픽셀에서 고리 원을 맞춘다
    mid = pts.mean(0)
    along = (pts - mid) @ np.linalg.svd(pts - mid)[2][0]
    length = along.max() - along.min()
    rings = []
    for side in (1, -1):
        cx, cy, r, used = circle(pts[side * along > (side * along).max() - RING_END * length])
        yy, xx = np.mgrid[0:h, 0:w]
        inner = np.hypot(xx - cx, yy - cy) < 0.85 * r
        rings.append((cx, cy, 2 * r * px, 2 * np.sqrt(opening(gray, inner) / np.pi) * px, used))
    for _, _, outer, _, used in rings:
        if used < 20 or not hole["size"] * 0.9 < outer < hole["size"] + 30:
            raise Stop(f"양 끝에서 고리 모양을 찾지 못했습니다(바깥 지름 {', '.join(f'{r[2]:.0f}' for r in rings)}mm). 고리가 위로 보이게 눕혀 주세요.")
    big, small = sorted(rings, key=lambda r: -r[3])
    if big[3] - small[3] < RING_GAP:
        raise Stop(f"어느 고리가 큰 구멍인지 가리지 못했습니다(안쪽 {big[3]:.0f}, {small[3]:.0f}mm). 조명이나 그림자를 확인하세요.")
    if abs(big[3] - hole["size"]) > RING_MISS:
        raise Stop(f"큰 구멍이 {big[3]:.0f}mm라 등록한 {hole['size']:.0f}mm와 다릅니다. 다른 공구로 봅니다.")
    return me, outline, big


def find_ring(bgr, dep, K, T, table, q, roi, hole, regions=None, *, widen=False, on_roi=None):
    """컬러 사진에서 책상보다 어두운 덩어리를 공구로 보고, 양 끝 고리 원의 가운데를 구멍으로 본다.
    두 고리 가운데 안쪽 밝은 곳(구멍으로 보이는 책상)이 더 넓은 쪽, 즉 큰 구멍을 고른다.
    물건이 여럿이면 큰 구멍의 지름이 등록한 값과 맞는 하나를 고른다. 없거나 둘 이상이면 집지 않는다.
    regions는 YOLO가 그 공구라고 본 윤곽들(화면 픽셀)이다. None이면 YOLO 없이 찾는다.
    widen이면 기본 상자에 걸친 물건이 있을 때 화면 전체에서, 상자에 닿은 것만 다시 본다."""
    auto = widen and tuple(roi) == ROI
    for area, P, seen, height, scene in areas(dep, K, T, table, roi, widen, on_roi):
        wide = tuple(area) != tuple(roi)
        x0, y0, w, h = area
        gray = cv2.cvtColor(bgr[y0:y0 + h, x0:x0 + w], cv2.COLOR_BGR2GRAY)
        dark = cv2.medianBlur(gray, 101).astype(float) - gray   # 책상의 밝기를 빼서 그림자와 조명 차이를 없앤다
        mask = dark > DARK
        near_hand = np.zeros_like(mask)
        near_hand[seen] = inside(P[seen], q, 25)                 # 화면에 보이는 그리퍼는 뺀다
        mask &= ~near_hand
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
        mask = close_gaps(mask, 5, auto and not wide)
        dist = float(np.median(np.linalg.norm(P[seen] - T[:3, 3], axis=1)))
        px = dist / K[0, 0]                                      # 바닥에서 한 픽셀의 길이(mm)
        big_ones = []
        for part in [mask] if regions is None else [mask & near_region(p, mask.shape, x0, y0) for p in regions]:
            n, name, stat, _ = cv2.connectedComponentsWithStats(part)
            size = {k: stat[k, 4] * px * px for k in range(1, n)}
            order = [k for k in size if size[k] >= SMALLEST]
            if wide:
                order = [k for overlap, k in overlaps(name, size) if overlap]
            order.sort(key=lambda k: -size[k])
            big_ones += [(name == k, stat[k, :4]) for k in (order if regions is None else order[:1])]
        if auto and not wide and (regions is not None and len(big_ones) < len(regions) or any(clipped(box, area, widen) for _, box in big_ones)):
            continue
        break
    if not big_ones:
        if regions is not None:
            raise Several("YOLO가 찾은 공구가 상자 안에 없습니다. 공구 전체를 찾는 범위 안에 놓아 주세요.")
        raise (Unclear if wide else Stop)("컬러 사진에서 책상보다 어두운 공구가 보이지 않습니다. 공구를 찾는 범위 안에 놓아 주세요.")
    good, why = [], []
    for part, box in big_ones:
        try:
            clipped(box, area, widen)                            # 화면이나 직접 준 상자 밖으로 나갔으면 Stop
            good.append(two_ends(part, gray, px, hole))
        except Stop as e:
            why.append(e)
    if len(big_ones) == 1 and why:
        raise why[0] if regions is None else Several(str(why[0]))
    if len(good) != 1:
        raise Several(f"물건 {len(big_ones)}개 가운데 구멍이 {hole['size']:.0f}mm인 공구가 {len(good)}개입니다. "
                      + ("하나만 남겨 주세요." if good else "공구끼리 떨어뜨리고, 고리가 보이게 상자 안에 놓아 주세요. " + " / ".join(map(str, why))))
    me, outline, big = good[0]
    if wide:
        check_desk(me, seen & (np.abs(height) < 6))

    floor = float(np.median(P[seen & ~cv2.dilate(me.astype(np.uint8), np.ones((15, 15))).astype(bool)][:, 2]))
    base = floor + hole.get("thick", 0.0)                    # 윤곽과 고리는 공구 윗면에 있다
    try:
        flat_outline = to_plane(outline + [x0, y0], K, T, base)
        cx, cy = to_plane(np.array([[big[0] + x0, big[1] + y0]]), K, T, base)[0]
        spot = (float(cx), float(cy), float(big[3]))
        g = plan(flat_outline, hole=spot[:2], grip=hole["grip"])
    except CannotGrasp as e:
        raise Stop(f"{e}.")
    return finish(g, flat_outline, outline + [x0, y0], me & seen, me, *scene, spot, hole.get("thick", 0.0))


def finish(g, flat_outline, outline, body, me, P, seen, flat, height, spot, thick=0.0, by_eye=False):
    """잡을 곳의 높이를 재고, 손가락이 내려갈 자리에 다른 물건이 없는지 본다.
    thick이 있으면 잰 높이가 그보다 낮아도 thick으로 본다. 얇은 공구는 깊이로 낮게 보인다.
    by_eye면 화면에서 찾은 윤곽을 쓴 것이다."""
    way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
    ends = (flat_outline - g.point) @ way
    middle = tuple(g.point + way * (ends.min() + ends.max()) / 2)
    if me.shape != seen.shape:
        x, y, w, h = ROI
        pad = ((y, seen.shape[0] - y - h), (x, seen.shape[1] - x - w))
        body, me = np.pad(body, pad), np.pad(me, pad)
    a, off = np.radians(g.close_deg), P[..., :2] - g.point
    across = np.abs(off @ [np.cos(a), np.sin(a)])
    along = np.abs(off @ [-np.sin(a), np.cos(a)])
    here = body & (along < 8) & (across < g.width / 2)
    if here.sum() < 20:
        raise Stop("잡을 곳의 높이를 잴 수 없습니다. 공구를 조금 돌려 놓아 주세요.")
    edge = 31 if by_eye else 9                          # 깊이는 물체 밖으로 번진다. 화면 윤곽은 번짐이 없어 더 넓게 뺀다
    other = seen & ~cv2.dilate(me.astype(np.uint8), np.ones((edge, edge))).astype(bool)
    beside = across[other & (along < 15) & (across > g.width / 2) & (height > LOWEST)]
    # 옆에 다른 물건이 있으면 덜 벌리고 들어간다
    wide = next((w for w in (g.open_to, *(g.width + 2 * k for k in NARROW)) if w <= g.open_to and (beside < w / 2 + 25).sum() <= 30), None)
    if wide is None or (other & (np.hypot(*np.moveaxis(off, -1, 0)) < 90) & (height > 60)).sum() > 30:
        raise Blocked("손가락이 내려갈 자리에 다른 물건이 있습니다. 치워 주세요.")
    if wide < g.open_to:
        log.info(f"옆에 물건이 있어 손가락을 {wide:.0f}mm만 벌리고 들어갑니다(보통 {g.open_to:.0f}mm).")
        g = g._replace(open_to=wide)
    top = max(float(np.percentile(height[here], 90)), thick)
    return Found(g, outline, top, float(flat[2] + np.dot(g.point, flat[:2])), middle, spot, by_eye=by_eye)


def end_ratio(outline, deg):
    """같은 화면 방향에서 본 양 끝의 폭 비율."""
    _, width, _ = _profile(outline, outline.mean(0), deg)
    n = max(len(width) // 4, 1)
    return width[:n].mean() / width[-n:].mean()


def same_tool(before, now):
    """Enter를 기다리는 동안 공구와 잡을 곳이 그대로인지 본다."""
    a, b = before.grasp, now.grasp
    if np.linalg.norm(np.subtract(before.middle, now.middle)) > 5 or np.linalg.norm(np.subtract(a.point, b.point)) > 5:
        return False
    if before.hole or now.hole:
        if not (before.hole and now.hole) or np.linalg.norm(np.subtract(before.hole[:2], now.hole[:2])) > 5:
            return False
    turn = 360 if a.head or b.head or before.hole else 180
    if a.head != b.head and not before.hole:
        _, (w, h), deg = cv2.minAreaRect(np.float32(before.outline))
        deg += 90 if h > w else 0
        low, high = sorted(end_ratio(f.outline, deg) for f in (before, now))
        if low <= 1 / HEAD and high >= HEAD:                 # 클릭한 방향이 같아도 뚜렷한 머리가 반대로 갔다
            return False
        if 1 < low < HEAD or 1 / HEAD < high < 1:            # 넓은 쪽은 그대로인데 한 번은 문턱에 못 미쳤다
            turn = 180
    return abs((a.handle_deg - b.handle_deg + turn / 2) % turn - turn / 2) <= 5


def look_pose():
    """홈포즈에서 똑바로 UP만큼 올라간 관절각. 새 홈은 카메라가 반대쪽이라 J6을 반 바퀴 더 돌려 지금 홈과 똑같은 사진을 찍는다."""
    steps = []
    for up in np.linspace(0, UP, 11)[1:]:
        T = forward(HOME)[-1].copy()
        T[2, 3] += up
        steps.append(T)
    return follow(HOME, steps)[-1] + [0, 0, 0, 0, 0, 0 if HOME_WRIST > 0 else 180]


def low_look():
    """홈포즈 높이에서 책상을 보는 관절각. 롱노즈는 낮아서, 올라가면 깊이로 책상과 가리기 어렵다. 지금 홈에서는 홈포즈 그대로다."""
    return np.array(HOME, float) + [0, 0, 0, 0, 0, 0 if HOME_WRIST > 0 else 180]


class Pick(Scan):
    """연결, 지도, 이동 감시는 scene_scan의 것을 쓴다."""
    front_only, skipped = False, False      # front_only면 팔을 뒤로 넘겨(어깨 뒤) 집는 자세를 쓰지 않는다. skipped: 그래서 뺀 자세가 있었는지
    roi, found = ROI, None
    widen = True              # --roi를 주지 않았을 때만 상자에 걸친 공구를 화면 전체에서 다시 찾는다
    from_head = None          # 머리 끝에서 잡을 곳까지(mm). 걸이판에 거는 프로그램이 정한다
    regions = None            # YOLO가 찾는 공구라고 본 윤곽들. None이면 쓰지 않는다
    hole = None               # 구멍에 거는 공구면 {"size": 지름, "grip": 구멍에서 잡을 곳까지}(mm)
    pliers = False            # 벌어진 두 손잡이 가운데 하나를 잡는다(롱노즈)
    chosen = "side", "path", "found", "z", "marks", "space"      # 두 손잡이를 견준 뒤 고른 쪽의 것으로 되돌릴 값들
    side = None               # 잡기로 한 손잡이. left나 right
    marks = None              # 화면에 겹쳐 그릴 (윤곽, 벌릴 폭, 긴 방향). 로봇 좌표
    force = FORCE             # 쥐는 힘(N)
    clear = DEEP              # 공구를 놓쳤을 때 손끝과 바닥 사이(mm)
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
        outlines, lowest = self.outlines, self.min_rise
        if self.side:
            outlines, lowest = (pliers_outline(self.bgr, dep, self.K, self.camera(q), self.table),), min(lowest, THIN_LOW)
        return find(dep, self.K, self.camera(q), self.table, q, self.roi, outlines,
                    from_head=self.from_head, hole=self.hole, lowest=lowest, bgr=self.bgr, regions=self.regions,
                    widen=self.widen, refine=tuple(self.roi) != WHOLE and not self.side, side=self.side)

    def same(self, before, now):
        return same_tool(before, now)

    def aim(self, dep, q):
        """공구를 찾고, 잡을 높이와 팔 자세를 정한다. 집게류는 두 손잡이를 다 해 보고 팔이 덜 도는 쪽을 고른다."""
        if not self.pliers:
            return self.aim_one(dep, q)
        best, why = None, []
        for self.side in plier.SIDES:
            name = "왼쪽" if self.side == "left" else "오른쪽"
            log.info(f"{name} 손잡이(날을 위로 두고 볼 때)")
            self.path = None
            try:
                self.aim_one(dep, q)
            except Stop as e:
                why.append(f"{name}: {e}")
                continue
            turn = float(np.abs(self.path[-1] - q).max())
            if best is None or turn < best[0]:
                best = turn, {k: getattr(self, k) for k in self.chosen}
        if best is None:
            self.path = None
            raise Stop(" / ".join(why))
        for k, v in best[1].items():
            setattr(self, k, v)
        log.info(f"{'왼쪽' if self.side == 'left' else '오른쪽'} 손잡이를 잡습니다.")

    def aim_one(self, dep, q):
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
        self.space.trust = self.home_first
        for d, j in ((first[1], first[2]), (dep, q)):
            self.space.add(d, self.K, self.camera(j), j)
        self.space.stand(q)
        self.path, self.found, self.z = None, found, z
        ways = candidates(*g.point, g.close_deg, self.table, q, (0,), z - TIP - self.table, ABOVE)
        for _, name, above, down, why in ways:
            if self.front_only and "어깨 뒤" in name:
                self.skipped = True
                continue
            path = between(q, above)
            if not why and self.fits(above, down) and self.open_way(path):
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

    def open_way(self, path):
        """빈손으로 가는 길에 여유가 있는지"""
        return self.space.clear(path)

    def check_held(self):
        """들고 있어야 하는데 놓쳤으면 Dropped. '잡음' 신호는 손가락끼리 닿아도 켜질 수 있어 폭도 본다."""
        if self.held is None:
            return
        gripped, now = bool(self.rg.status() & grip.GRIPPED), self.rg.width()
        if not gripped or now <= EMPTY or abs(now - self.held) >= SLIP:
            raise Dropped(f"공구를 놓쳤습니다(폭 {self.held:.1f}mm -> {now:.1f}mm).")

    def rise_empty(self):
        """놓친 뒤에 닫힌 채로 올라간다. 내려가거나 그 자리에서 벌리면 떨어진 공구를 건드린다."""
        self.settle_drop()
        self.line(max(self.z + ABOVE, self.robot.posx()[2]), "이동: 올라가기")     # 이미 더 높으면 내려가지 않는다

    def settle_drop(self):
        """놓친 뒤 팔이 다 멈추기를 기다린다. 손가락 사이에 아직 걸려 있으면 사람에게 맡긴다."""
        status, now = self.rg.wait(), self.rg.width()        # 놓친 직후에는 아직 오므라드는 중일 수 있다
        end = time.monotonic() + 3.0
        while self.robot.busy():                             # 정지 명령을 받은 팔이 다 멈춘 뒤에 올라간다
            if time.monotonic() > end:
                raise Stop("공구를 놓쳤는데 팔이 멈추지 않습니다. 비상정지 버튼을 누르세요.")
            time.sleep(0.05)
        self.held = None
        if status & grip.GRIPPED and now > EMPTY:            # 높이 들었다가 떨어뜨릴 수 있으니 사람에게 맡긴다
            raise Stop(f"공구가 손가락에서 미끄러져 멈췄습니다(지금 폭 {now:.1f}mm). 공구를 받치고 그리퍼를 벌려 주세요.")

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
        self.check_viewer()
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
        if not self.open_way(path):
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
        self.watching = low_look() if self.pliers else look_pose()
        if not np.allclose(self.watching, HOME):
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
                same = self.same(self.found, self.find(dep, q))
            except Stop:
                same = False
            if not same:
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


def parse_clear(text, low=0.5):
    try:
        clear = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"바닥 여유는 숫자(mm)로 쓰세요: {text}")
    if not low <= clear <= 10:
        raise argparse.ArgumentTypeError(f"바닥 여유는 {low:g}~10mm입니다: {text}")
    return clear


def grip_options(parser, deep=DEEP, low=0.5):
    """누운 공구를 잡는 프로그램이 함께 쓰는 옵션. deep: 바닥 여유의 기본값, low: 받을 수 있는 가장 작은 바닥 여유(mm)"""
    parser.add_argument("--force", type=grip.parse_force, default=FORCE, help=f"쥐는 힘(N), 기본 {FORCE}")
    parser.add_argument("--clear", type=lambda text: parse_clear(text, low), default=deep,
                        help=f"공구를 놓쳐 다 오므라들었을 때 손끝과 바닥 사이(mm), 기본 {deep:g}. 작을수록 깊게 문다")


def main():
    parser = argparse.ArgumentParser(prog="tool_pick", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("times", nargs="?", type=int, default=3)
    parser.add_argument("--roi", type=lambda s: tuple(int(v) for v in s.split(",")), default=None)
    parser.add_argument("--pliers", action="store_true", help="롱노즈처럼 손잡이가 벌어진 공구. 한쪽 손잡이를 잡는다")
    grip_options(parser)
    parser.add_argument("--web", action="store_true")
    a = parser.parse_args()
    roi = a.roi or ROI
    if len(roi) != 4 or min(roi) < 0 or roi[2] < 50 or roi[3] < 50 or roi[0] + roi[2] > 1280 or roi[1] + roi[3] > 720:
        parser.error("--roi는 1280x720 화면 안의 x,y,너비,높이입니다")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    p = Pick(settings.load())
    p.roi, p.widen = roi, a.roi is None
    p.force, p.clear, p.pliers = a.force, a.clear, a.pliers
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web(p.ros.node)
        p.check() if a.what == "check" else p.run(a.times)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
