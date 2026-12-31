"""새 공구를 등록할 때 공구에 뚫린 구멍을 찾고, 걸 때 쓸 값(hang)을 만든다.

걸기(docs/hang.md)는 공구마다 거는 점에서 잡을 곳까지의 거리(tools.json의 grip)를 쓴다.
구멍이 있으면 구멍 가운데가 거는 점이고, 없으면 머리를 걸치거나(망치, head) 갈라진 사이를 얹는다(롱노즈, fork).
등록할 때는 무게중심을 잡을 곳으로 보므로, grip은 구멍 가운데에서 무게중심까지의 거리다.

구멍은 처음 잡기 전에 손목 카메라로 내려다본 컬러 사진에서 찾는다. 공구 윤곽 안에서 책상과 색이 같고,
둘레가 모두 공구로 막힌 곳이 구멍이다. 열린 입(스패너 끝)은 윤곽 가장자리에 닿아 빠진다.
컬러로 못 찾으면 깊이로 다시 찾는다. 두꺼운 공구에서만 구멍 너머 책상이 깊이로 보인다.
구멍을 찾은 것은 가상 시험으로만 확인했다. 실기에서는 등록할 때 사람이 사진을 보고 맞는지 답한다."""
from typing import NamedTuple

import cv2
import numpy as np
from gt_vision.grasp import to_plane

SMALL, LARGE = 4.0, 40.0   # 구멍의 좁은 쪽 폭과 긴 쪽 길이로 받는 범위(mm). 몽키 12, 렌치 22.6mm
RIM = 1.5                  # 구멍은 윤곽에서 이만큼(mm) 넘게 안쪽에 있어야 한다. 가장자리에는 책상과 그림자가 섞인다
AROUND = (4.0, 15.0)       # 윤곽 바깥 이 사이(mm)의 색을 책상 색으로 본다
DESK = 22.0                # 책상 색과의 차이(Lab 거리)가 이보다 작으면 책상으로 본다
CLOSE_DESK = 45.0          # 가까이 찍은 사진에서 쓰는 DESK. 구멍 너머 책상은 공구 그림자에 어두워 16~32였고, 둘레 쇠는 60이 넘었다(12-29 실기).
                           # 이렇게 넓히면 은색 공구 면도 들어오지만 깊이(through_depth)로 거른다
THROUGH = 3.0              # 깊이로 찾을 때 책상에서 이만큼(mm) 안이면 구멍 너머 책상으로 본다
LOW_PART = 0.6             # through_depth: 구멍 너머가 공구 높이의 이 몫보다 낮으면 구멍으로 본다
DEEP_ONLY = 10.0           # 이보다 얇은 공구는 깊이로 구멍을 찾지 않는다. 깊이 잡음에 공구 면이 책상처럼 보인다


class Hole(NamedTuple):
    x: float               # 구멍 가운데(로봇 좌표 mm)
    y: float
    width: float           # 좁은 쪽 폭(mm). 후크가 들어갈지는 이 값으로 본다
    length: float          # 긴 쪽 길이(mm)
    area: float            # 넓이(mm2)
    by: str                # 찾은 방법: color, depth
    pixels: np.ndarray     # 구멍의 테두리(화면 픽셀 Nx2). 사진에 그릴 때 쓴다


def _size(outline, K, T, z):
    """윤곽(픽셀)의 넓이(mm2), 한 픽셀의 길이(mm)"""
    flat = to_plane(outline, K, T, z)
    mm2 = abs(cv2.contourArea(flat.astype(np.float32)))
    px2 = abs(cv2.contourArea(np.asarray(outline, np.float32)))
    return mm2, float(np.sqrt(mm2 / px2)) if px2 > 0 else 1.0


def _disk(r):
    r = max(int(round(r)), 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _holes(candidate, tool, K, T, top, mm, by):
    """candidate(공구 안에서 책상으로 보이는 곳) 가운데, 공구에 둘러싸인 덩어리들"""
    edge = tool & ~cv2.erode(tool.astype(np.uint8), _disk(RIM / mm)).astype(bool)
    candidate = cv2.morphologyEx((candidate & tool).astype(np.uint8), cv2.MORPH_OPEN, _disk(0.6 / mm))
    n, name, stat, _ = cv2.connectedComponentsWithStats(candidate)
    out = []
    for k in range(1, n):
        part = name == k
        if stat[k, 4] < 12 or (part & edge).any():        # 너무 작거나 윤곽 가장자리에 닿으면(열린 입) 구멍이 아니다
            continue
        line = max(cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
        if len(line) < 6:
            continue
        flat = to_plane(line, K, T, top)
        area = abs(cv2.contourArea(flat.astype(np.float32)))
        w, h = np.add(sorted(cv2.minAreaRect(flat.astype(np.float32))[1]), mm)   # 테두리는 픽셀 가운데를 지나 한 픽셀 작게 잰다
        if area < 12 or w < SMALL or h > LARGE:
            continue
        x, y = to_plane(np.argwhere(part)[:, ::-1].mean(0), K, T, top)[0]
        out.append(Hole(float(x), float(y), float(w), float(h), float(area), by, line))
    return sorted(out, key=lambda h: -h.area)


def find_holes(bgr, dep, outline, K, T, table, top, desk_gap=DESK):
    """공구 윤곽(픽셀 Nx2) 안의 구멍들을 넓은 차례로. table은 책상 높이, top은 공구 윗면 높이(로봇 좌표 mm). 없으면 []"""
    outline = np.asarray(outline, float)
    if len(outline) < 8:
        return []
    shape = (bgr if bgr is not None else dep).shape[:2]
    tool = cv2.fillPoly(np.zeros(shape, np.uint8), [np.rint(outline).astype(np.int32)], 1).astype(bool)
    _, mm = _size(outline, K, T, top)
    found = []
    if bgr is not None:
        near = cv2.dilate(tool.astype(np.uint8), _disk(AROUND[0] / mm)).astype(bool)
        ring = cv2.dilate(tool.astype(np.uint8), _disk(AROUND[1] / mm)).astype(bool) & ~near
        if ring.sum() > 50:
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(float)
            desk = np.median(lab[ring], 0)
            found = _holes(np.linalg.norm(lab - desk, axis=-1) < desk_gap, tool, K, T, top, mm, "color")
    if not found and dep is not None and top - table >= DEEP_ONLY:
        height = height_map(dep, K, T)
        found = _holes(np.isfinite(height) & (np.abs(height - table) < THROUGH), tool, K, T, top, mm, "depth")
    return found


def height_map(dep, K, T):
    """깊이 사진의 픽셀마다 로봇 좌표 높이(mm). 깊이가 없는 곳은 nan"""
    shape = dep.shape[:2]
    v, u = np.mgrid[0:shape[0], 0:shape[1]]
    z = dep.astype(float)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(shape)], -1)
    height = (ray * z[..., None]) @ T[2, :3] + T[2, 3]
    height[z <= 0] = np.nan
    return height


def through_depth(holes, dep, K, T, floor, top):
    """컬러로 찾은 구멍 가운데 깊이로 보아도 그 너머가 바닥에 가까운 것만 [(Hole, 깊이로 본 높이 - floor 또는 None)].
    floor는 공구 둘레에서 깊이로 잰 바닥, top은 공구 윗면 높이(로봇 좌표 mm). 깊이가 거의 없는 구멍은 그대로 둔다.
    공구 면의 반짝임이 책상 색으로 보여 구멍으로 잡혔다(2026-12-29 실기, 몽키 턱 끝). 그런 곳은 깊이가 공구 윗면 쪽이다.
    구멍 너머 바닥은 둘레 쇠와 섞여 높게 나온다(지름 12mm 구멍의 가운데값이 바닥 위 6mm, 12-29 실기).
    그래서 낮은 쪽(20%)의 높이를 보고, 공구 높이의 LOW_PART보다 낮으면 받는다. 은색 공구 면은 같은 값이 8mm 넘었다."""
    if dep is None or not holes:
        return [(h, None) for h in holes]
    height, out = height_map(dep, K, T), []
    for h in holes:
        inside = cv2.fillPoly(np.zeros(dep.shape[:2], np.uint8), [np.int32(h.pixels)], 1).astype(bool)
        inside &= ~cv2.dilate((~inside).astype(np.uint8), _disk(2)).astype(bool)   # 가장자리 깊이는 공구와 섞인다
        got = height[inside]
        got = got[np.isfinite(got)]
        if len(got) < 0.3 * max(inside.sum(), 1) or len(got) < 5:
            out.append((h, None))                            # 깊이로 판단할 수 없다
            continue
        rise = float(np.percentile(got, 20)) - floor
        if rise < max(THROUGH + 2, LOW_PART * (top - floor)):
            out.append((h._replace(by=h.by + "+depth"), rise))
        else:
            out.append((None, rise))
    return out


def ring_floor(dep, outline, K, T, top):
    """공구 윤곽(픽셀) 바깥 AROUND 사이에서 깊이로 잰 바닥 높이(로봇 좌표 mm). 못 재면 None"""
    if dep is None:
        return None
    _, mm = _size(outline, K, T, top)
    tool = cv2.fillPoly(np.zeros(dep.shape[:2], np.uint8), [np.rint(outline).astype(np.int32)], 1)
    ring = cv2.dilate(tool, _disk(AROUND[1] / mm)).astype(bool) & ~cv2.dilate(tool, _disk(AROUND[0] / mm)).astype(bool)
    got = height_map(dep, K, T)[ring]
    got = got[np.isfinite(got)]
    return float(np.median(got)) if len(got) > 50 else None


def along(xy, middle, deg):
    """점 xy가 middle에서 deg 방향으로 떨어진 거리(mm)"""
    a = np.radians(deg)
    return float(np.subtract(xy, middle) @ [np.cos(a), np.sin(a)])


def draw(bgr, holes, outline=None):
    """찾은 구멍을 그린 사진. 가장 넓은 것(걸 때 쓸 구멍)은 초록, 나머지는 노랑"""
    img = bgr.copy()
    if outline is not None:
        cv2.polylines(img, [np.rint(outline).astype(np.int32)], True, (255, 160, 0), 2)
    for i, h in enumerate(holes):
        cv2.polylines(img, [h.pixels.astype(np.int32)], True, (0, 220, 0) if i == 0 else (0, 220, 220), 2)
    return img


def hang_entry(way, center_mm, hole=None, hole_at=None, from_head=None, thick=None, confirmed=False):
    """등록 파일에 넣을 걸기 값. 키 이름은 docs/scene/tools.json과 같게 한다.
    center_mm, hole_at: 가운데에서 같은 쪽(등록 파일의 center_toward)으로 잰 무게중심과 구멍 가운데(mm).
    grip: 거는 점에서 무게중심(잡을 곳)까지의 거리(mm). grip_from이 그 거는 점이다."""
    r1 = lambda v: None if v is None else round(float(v), 1)      # noqa: E731
    out = dict(way=way, thick=r1(thick), confirmed=confirmed)
    if way == "hole":
        out.update(hole=r1(hole.width), hole_length=r1(hole.length), hole_at_mm=r1(hole_at), grip=r1(abs(center_mm - hole_at)),
                   grip_from="hole_center", found_by=hole.by)
    elif way == "head":                                       # 머리 밑면은 아직 재지 않는다. 머리 끝에서 잰 값을 남긴다
        out.update(grip=r1(from_head), grip_from="head_end")
    else:                                                     # fork이거나 아직 정하지 않음. 거는 점은 실기로 정한다
        out.update(grip=None, grip_from=None)
    return out
