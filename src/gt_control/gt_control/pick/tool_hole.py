"""몽키 손잡이 끝에 뚫린 구멍의 자리와 크기를 컬러 사진에서 잰다(docs/hang.md).

YOLO가 준 윤곽(photo_eyes)에서 머리 반대쪽 끝만 펴 보고, 손잡이와 색이 다른 곳을 구멍으로 본다.
구멍 너머 책상은 청록색 손잡이보다 붉고, 비스듬히 볼 때 보이는 구멍 안쪽 벽은 더 어둡다. 둘을 합치면 윗면의 구멍 전체가 된다."""
from typing import NamedTuple

import cv2
import numpy as np

from gt_control.common.robot import Stop
from gt_control.pick.tool_pick import finish, ground
from gt_vision.grasp import CannotGrasp, plan, to_plane

# ---------------------------------------------------------------- 물방울 구멍 몽키 찾기
# 물방울 구멍이 있는 몽키(PLAY TOOL)를 YOLO 윤곽으로 찾아, 막대가 지나갈 점과 잡을 곳을 정한다(docs/hang.md).
#
# 물방울은 둥근 끝이 손잡이 끝 쪽이다. 걸면 둥근 끝이 막대에 얹힌다. 막대가 지나갈 때 여유가 가장 큰 점은
# 구멍의 가운데가 아니라 둥근 끝에서 6mm 안쪽이다. 이 점에서는 지름 12mm인 둥근 구멍과 여유가 같다(hooks.json의 hole).
SHORT = 1.0             # 사진에서는 둥근 끝이 실제보다 이만큼(mm) 안쪽으로 보인다. 자와 찍은 사진과 비교했다
WIDTH_MISS = 5.0        # 잡을 곳의 폭이 등록한 값과 이만큼(mm) 넘게 다르면 다른 공구이거나 가려진 것이다


def find_drop(regions, bgr, dep, K, T, table, roi, tool):
    """regions(YOLO가 몽키라고 본 윤곽들, 화면 픽셀)에서 구멍을 잴 수 있는 하나를 찾는다. 하나가 아니면 Stop"""
    P, seen, flat, height = ground(dep, K, T, table, roi)
    good, why = [], []
    for outline in regions:
        try:
            good.append(measure(np.asarray(outline, float), bgr, K, T, P, seen, roi, tool))
        except (Stop, NoHole, CannotGrasp) as e:
            why.append(str(e))
    if len(good) != 1:
        raise Stop(f"몽키가 {len(good)}개로 보입니다. 하나만 남겨 주세요." if good else f"몽키의 구멍을 찾지 못했습니다({' / '.join(why)}).")
    g, flat_outline, outline, me, spot = good[0]
    return finish(g, flat_outline, outline, me & seen, me, P, seen, flat, height, spot, tool["thick"])


def measure(outline, bgr, K, T, P, seen, roi, tool):
    x0, y0, w, h = roi
    if len(outline) < 20:
        raise Stop("윤곽이 너무 작습니다")
    low, high = outline.min(0), outline.max(0)
    if low[0] < x0 + 3 or low[1] < y0 + 3 or high[0] > x0 + w - 4 or high[1] > y0 + h - 4:
        raise Stop("공구가 상자 밖으로 나갔습니다")
    me = np.zeros((h, w), np.uint8)
    cv2.fillPoly(me, [np.rint(outline - [x0, y0]).astype(np.int32)], 1)
    around = seen & (cv2.dilate(me, np.ones((61, 61))) > 0) & (cv2.dilate(me, np.ones((15, 15))) == 0)
    if around.sum() < 500:
        raise Stop("공구 둘레의 바닥이 보이지 않습니다")
    floor = float(np.median(P[around][:, 2]))
    hole = find_hole(bgr, outline, K, T, floor, tool["thick"])
    flat_outline = to_plane(outline, K, T, floor + tool["thick"])    # 윤곽은 공구 윗면에 있다
    g = plan(flat_outline, hole=(hole.x, hole.y), grip=tool["grip"])
    way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])      # 구멍 쪽
    side = np.array([-way[1], way[0]])
    along, across = hole.outline @ way, hole.outline @ side
    spot = way * (along.max() + SHORT - tool["hole"] / 2) + side * (across.min() + across.max()) / 2
    g = plan(flat_outline, hole=tuple(spot), grip=tool["grip"])
    if abs(g.width - tool["width"]) > WIDTH_MISS:
        raise Stop(f"잡을 곳의 폭이 {g.width:.0f}mm라 등록한 {tool['width']:.0f}mm와 다릅니다")
    return g, flat_outline, outline, me.astype(bool), (float(spot[0]), float(spot[1]), float(hole.width))


# ---------------------------------------------------------------- tool_hole
THICK = 9.0             # 몽키 손잡이의 두께(mm)
STEP = 0.2              # 펴 본 그림의 한 픽셀(mm)
REACH = 28.0            # 손잡이 끝에서 이만큼(mm) 안에서만 찾는다. 더 들어가면 스티커의 흰 글자가 있다
AHEAD = 6.0             # 손잡이 끝 바깥의 책상도 이만큼(mm) 함께 본다
RIM = 3.0               # 윤곽에서 이만큼(mm) 안쪽부터 본다. 가장자리에는 책상과 반사가 섞인다
RED = 0.20              # 붉은 정도(로그 비율)가 손잡이보다 이만큼은 커야 구멍 너머 책상으로 본다
BLACK = 0.20            # 밝기(로그)가 손잡이보다 이만큼은 어두워야 구멍 안쪽 벽으로 본다
SMALL, LARGE = 4.0, 25.0   # 구멍의 폭과 길이로 받는 범위(mm)


class NoHole(Exception):
    """구멍을 재지 못했다"""


class Hole(NamedTuple):
    x: float            # 구멍의 가운데(로봇 좌표 mm)
    y: float
    width: float        # 좁은 쪽 폭(mm). 후크가 들어갈지는 이 값으로 본다
    length: float       # 긴 쪽 길이(mm)
    edge: float         # 손잡이 끝에서 구멍까지의 살(mm)
    through: float      # 구멍에서 책상이 비쳐 보인 넓이의 비율. 작으면 많이 비스듬히 본 것이다
    outline: np.ndarray # 구멍의 테두리 Nx2(로봇 좌표 mm)


def handle_end(flat):
    """윤곽(mm)에서 손잡이 끝의 자리와, 그쪽을 가리키는 방향. 양 끝에서 좁은 쪽이 손잡이다"""
    mid = flat.mean(0)
    way = np.linalg.svd(flat - mid, full_matrices=False)[2][0]
    t, n = (flat - mid) @ way, (flat - mid) @ [-way[1], way[0]]
    quarter = 0.25 * np.ptp(t)
    far, near = np.ptp(n[t > t.max() - quarter]), np.ptp(n[t < t.min() + quarter])
    if max(far, near) < 1.2 * min(far, near):
        raise NoHole("어느 쪽이 손잡이인지 가리지 못했습니다")
    if far > near:
        way, t, n = -way, -t, -n
    last = t > t.max() - 15
    return mid + way * t.max() + np.array([-way[1], way[0]]) * (n[last].min() + n[last].max()) / 2, way


def find_hole(bgr, outline, K, T, floor, thick=THICK):
    """bgr 사진과 그 사진의 몽키 윤곽(픽셀 Nx2)에서 구멍을 잰다. T는 카메라의 자리(로봇 좌표), floor는 책상 높이(mm)"""
    top = floor + thick
    outline = np.asarray(outline, float)
    if len(outline) < 20:
        raise NoHole("윤곽이 너무 작습니다")
    flat = to_plane(outline, K, T, top)
    end, way = handle_end(flat)
    side = np.array([-way[1], way[0]])

    # 손잡이 끝을 위에서 똑바로 내려다본 그림으로 편다. 가로는 끝에서 안쪽으로, 세로는 폭 방향
    w, h = int((REACH + AHEAD) / STEP), int(44 / STEP)
    mm = lambda uv: end + way * AHEAD - np.outer(np.atleast_2d(uv)[:, 0] * STEP, way) + np.outer((np.atleast_2d(uv)[:, 1] - h / 2) * STEP, side)
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    P = (np.c_[mm(corners), np.full(4, top)] - T[:3, 3]) @ T[:3, :3]
    pixel = np.stack([P[:, 0] / P[:, 2] * K[0, 0] + K[0, 2], P[:, 1] / P[:, 2] * K[1, 1] + K[1, 2]], 1)
    if (pixel < 0).any() or (pixel > [bgr.shape[1] - 1, bgr.shape[0] - 1]).any():
        raise NoHole("손잡이 끝이 화면 가장자리에 있습니다")
    H = cv2.getPerspectiveTransform(corners.astype(np.float32), pixel.astype(np.float32))
    view = cv2.warpPerspective(bgr, H, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    view = cv2.GaussianBlur(view, (0, 0), 1.5).astype(float)
    shape = cv2.perspectiveTransform(outline[None].astype(np.float32), np.linalg.inv(H).astype(np.float32))[0]
    tool = np.zeros((h, w), np.uint8)
    cv2.fillPoly(tool, [np.rint(shape).astype(np.int32)], 1)

    far = cv2.distanceTransform(1 - tool, cv2.DIST_L2, 5) * STEP
    deep = cv2.distanceTransform(cv2.copyMakeBorder(tool, 0, 0, 0, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[:, :w] * STEP
    around = (far > 2) & (far < 6)
    if around.sum() < 200 or (deep > RIM).sum() < 2000:
        raise NoHole("손잡이 끝이 잘 보이지 않습니다")
    deep_in = deep > RIM
    ink = np.log(view + 1)
    red, bright = ink[..., 2] - ink[..., 0], ink.mean(-1)
    if np.median(red[around]) - np.median(red[deep_in]) < 1.3 * RED:
        raise NoHole("손잡이와 책상의 색이 비슷해 구멍을 가릴 수 없습니다")
    red, black = red - np.median(red[deep_in]), np.median(bright[deep_in]) - bright
    level = lambda x, least: max(least, np.percentile(x[deep_in & (x > least)], 90) / 2) if (deep_in & (x > least)).sum() > 50 else least
    desk = red > level(red, RED)                             # 테두리는 구멍 안과 손잡이의 가운데 값인 곳
    mask = deep_in & (desk | (black > level(black, BLACK)))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))

    n, name, stat, _ = cv2.connectedComponentsWithStats(mask)
    edge = cv2.dilate((~deep_in).astype(np.uint8), np.ones((3, 3))).astype(bool)
    edge[:, -1] = True                                       # 살펴본 곳의 끝에 닿은 것은 구멍이 아니라 스티커나 반사다
    whole = [k for k in range(1, n) if not edge[name == k].any()]
    if not whole:
        raise NoHole("손잡이 끝에서 구멍이 보이지 않습니다")
    k = max(whole, key=lambda k: stat[k, 4])
    rim = max(cv2.findContours((name == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    rim = mm(rim)
    (cx, cy), size, _ = cv2.minAreaRect((rim - end).astype(np.float32))
    width, length = min(size) + STEP, max(size) + STEP
    if width < SMALL or length > LARGE:
        raise NoHole(f"구멍의 크기가 {width:.0f} x {length:.0f}mm라 구멍으로 보지 않습니다")
    return Hole(float(cx + end[0]), float(cy + end[1]), float(width), float(length), float(-((rim - end) @ way).max()),
                float(desk[name == k].mean()), rim)
