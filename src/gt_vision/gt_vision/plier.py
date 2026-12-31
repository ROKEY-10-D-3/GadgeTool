"""손잡이가 벌어진 집게류(롱노즈)를 한쪽 손잡이로 잡을 곳을 계산한다. 로봇을 움직이지 않는다. 길이는 mm, 각도는 도.

두 손잡이 사이의 갈라진 점을 찾고, 거기서 손잡이를 따라 내려가며 안쪽 손가락이 들어갈 만큼 벌어진 첫 자리를 고른다.
날은 쓰지 않는다. 쇠라서 깊이 윤곽에서 자주 빠진다.
"""
from typing import NamedTuple

import cv2
import numpy as np

from gt_vision.grasp import FACE, MISS, PX, SQUEEZE, CannotGrasp, Grasp

DEEP, MOUTH = 40.0, 35.0      # 손잡이 사이가 이만큼 깊고 넓게 벌어져야 한다. 다문 공구와 다른 모양을 거른다
SPARES = (12.0, 10.0, 8.0)    # 벌린 손가락과 손잡이 사이의 한쪽 여유. 넉넉한 것부터 써 본다
FINGER = 17.0                 # 고무를 붙인 손가락의 두께(오므리는 방향)
ROOM = 3.0                    # 손가락과 반대쪽 손잡이 사이에 더 남기는 거리
THICK = (6.0, 25.0)           # 손잡이 하나의 폭
REACH = 60.0                  # 갈라진 점에서 이보다 먼 곳은 무게중심에서 멀어 많이 기운다
BENT = 2.0                    # 손끝이 닿는 길이 안에서 손잡이가 이보다 휘었으면 피한다
ENTER = 15.0                  # 후크에 걸 때 막대가 갈라진 점보다 이만큼 아래를 지난다. 위쪽은 틈이 좁다
AWAY = 24.5                   # 걸 때 손가락의 중심과 막대의 중심 사이. gt_control.rack.hang의 FINGER + ROD / 2 + BESIDE에 1mm쯤 더했다
INNER = 10.7                  # 손잡이 옆면에서 손가락의 중심까지(고무 5 + 손가락 반 5.7)
LOOSE = 6.0                   # 걸고 놓을 때 한쪽으로 벌리는 거리(hang.OPEN의 절반)
SIDES = ("left", "right")     # 날을 위로 두고 볼 때의 왼쪽, 오른쪽 손잡이


class Seat(NamedTuple):
    point: tuple              # 후크가 받칠 점. 갈라진 높이에서 두 손잡이의 한가운데
    way: tuple                # 손잡이에서 날로 가는 방향(단위 벡터)
    gap: float                # 막대가 지나는 곳(갈라진 점에서 ENTER만큼 아래)에서 두 손잡이 사이의 틈


class Fork(NamedTuple):
    crotch: np.ndarray        # 두 손잡이가 갈라진 점
    way: np.ndarray           # 손잡이에서 날로 가는 방향(단위 벡터)
    mouth: float              # 손잡이 끝 사이의 거리


def fork(outline):
    """윤곽에서 가장 깊게 들어간 곳을 두 손잡이 사이로 본다. 날도 벌어져 있지만 손잡이 사이보다 얕다."""
    line = np.round(np.asarray(outline, float).reshape(-1, 2) * 10).astype(np.int32)     # 0.1mm 단위
    try:
        dents = cv2.convexityDefects(line, cv2.convexHull(line, returnPoints=False)) if len(line) > 3 else None
    except cv2.error as e:
        raise CannotGrasp("윤곽이 꼬여 있어 손잡이를 찾지 못했습니다") from e
    if dents is None:
        raise CannotGrasp("벌어진 두 손잡이가 보이지 않습니다")
    a, b, far, deep = max(dents[:, 0], key=lambda d: d[3])
    a, b, crotch = line[a] / 10, line[b] / 10, line[far] / 10
    mouth, deep = float(np.linalg.norm(a - b)), deep / 2560
    if deep < DEEP or mouth < MOUTH:
        raise CannotGrasp(f"벌어진 두 손잡이가 보이지 않습니다(깊이 {deep:.0f}, 벌어진 폭 {mouth:.0f}mm)")
    way = crotch - (a + b) / 2
    return Fork(crotch, way / np.linalg.norm(way), mouth)


def handles(img, low):
    """갈라진 점 아래의 줄마다 {쪽: [(아래로 간 거리, 가운데, 폭)]}. img의 세로가 손잡이 쪽, 갈라진 점은 (0, 0)"""
    out = {s: [] for s in SIDES}
    for row in range(max(int(np.ceil((2.0 - low[1]) / PX)), 0), img.shape[0]):
        edge = np.flatnonzero(np.diff(np.r_[0, img[row], 0].astype(int)))
        runs = [(p, q) for p, q in edge.reshape(-1, 2) if (q - p) * PX > 3]
        middle = -low[0] / PX
        left, right = [r for r in runs if r[1] <= middle + 4], [r for r in runs if r[0] >= middle - 4]
        for side, near in (("left", left[-1:]), ("right", right[:1])):
            for p, q in near:
                out[side].append((row * PX + low[1], (p + q - 1) / 2 * PX + low[0], (q - p) * PX))
    return {s: np.array(v).reshape(-1, 3) for s, v in out.items()}


def raster(P, f):
    """공구 좌표(원점은 갈라진 점, x는 날을 위로 둘 때 오른쪽, y는 손잡이 쪽)의 (그림, 왼쪽 위 좌표, 회전, 점들)"""
    # 로봇의 XY는 위에서 볼 때 반시계가 +다. 날을 위로 둘 때 오른쪽(x), 손잡이 쪽(y)
    R = np.stack([[f.way[1], -f.way[0]], -f.way], 1)
    Q = (P - f.crotch) @ R
    low = Q.min(0) - 2 * PX
    size = np.ceil((Q.max(0) - low) / PX).astype(int) + 3
    img = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(img, [np.round((Q - low) / PX).astype(np.int32)], 1)
    return img, low, R, Q


def seat(outline):
    """윤곽 -> Seat. 갈라진 점은 틈의 한쪽 구석일 수 있어, 두 손잡이의 안쪽 가장자리로 가운뎃줄을 다시 맞춘다."""
    P = np.asarray(outline, float).reshape(-1, 2)
    f = fork(P)
    img, low, R, _ = raster(P, f)
    rows = handles(img, low)
    a, b = ({round(y, 2): (x, w) for y, x, w in rows[s]} for s in SIDES)
    both = np.array([(y, a[y][0] + a[y][1] / 2, b[y][0] - b[y][1] / 2) for y in sorted(a.keys() & b.keys()) if 8 <= y <= REACH]).reshape(-1, 3)
    near = np.abs(both[:, 0] - ENTER) < 3
    if len(both) < 30 / PX or not near.any():
        raise CannotGrasp("두 손잡이 사이를 재지 못했습니다")
    slope, start = np.polyfit(both[:, 0], both[:, 1:].mean(1), 1)
    way = -R @ np.array([slope, 1.0]) / np.hypot(slope, 1)
    return Seat(tuple(map(float, f.crotch + R @ [start, 0.0])), tuple(map(float, way)), float(np.median(np.diff(both[near][:, 1:], axis=1))))


def free(img, low, at, along, across, inner, outer):
    """잡을 점의 한쪽에서 손가락이 내려가고 오므릴 자리(손잡이 옆면에서 inner부터 outer까지)에 공구가 없는지"""
    s, t = np.meshgrid(np.arange(-FACE / 2 - MISS, FACE / 2 + MISS + 0.1, 1.0), np.arange(inner, outer + 0.1, 1.0))
    P = np.round((at + s[..., None] * along + t[..., None] * across - low) / PX).astype(int)
    ok = (P >= 0).all(-1) & (P[..., 0] < img.shape[1]) & (P[..., 1] < img.shape[0])
    return not img[P[ok][:, 1], P[ok][:, 0]].any()


def off_hook(at, across, width, mid, down):
    """걸 때 안쪽 손가락이 후크에서 떨어져 있는지. mid는 후크가 받칠 점, down은 손잡이 쪽 방향.
    들어갈 때는 막대가 받칠 점보다 3~30mm 아래를 지나고, 놓고 빠질 때는 꺾인 끝까지 -10~6mm에 있다."""
    for wide, a, b in ((0.0, 3.0, 30.0), (LOOSE, -10.0, 6.0)):
        rod = mid + np.arange(a, b + 0.1, 1.0)[:, None] * down
        for s in (1, -1):
            if np.linalg.norm(rod - at - s * across * (width / 2 + wide + INNER), axis=1).min() < AWAY:
                return False
    return True


def plan(outline, side):
    """윤곽과 손잡이 쪽 -> Grasp. 집은 그대로 후크에 걸 수 있게, 걸 때 손가락이 후크에 닿지 않는 자리를 고른다. handle_deg는 그 손잡이를 따라 날 쪽으로 가는 방향이다."""
    P = np.asarray(outline, float).reshape(-1, 2)
    f = fork(P)
    img, low, R, Q = raster(P, f)
    rows, rest = handles(img, low)[side], seat(P)
    mid, down = (np.array(rest.point) - f.crotch) @ R, -np.array(rest.way) @ R
    best = None
    for spare in SPARES:
        for y in np.arange(FACE / 2, min(REACH, rows[-1, 0] - FACE / 2 if len(rows) else 0) + 0.1, 1.0):
            near = rows[np.abs(rows[:, 0] - y) <= FACE / 2]
            if len(near) < 0.9 * FACE / PX:
                continue
            slope, start = np.polyfit(near[:, 0], near[:, 1], 1)
            lean = 1 / np.hypot(1, slope)
            if np.abs(near[:, 1] - np.polyval((slope, start), near[:, 0])).max() * lean > BENT:
                continue
            widths = near[:, 2] * lean                       # 기운 손잡이를 가로로 자른 폭을 직각 폭으로 바꾼다
            width = float(np.percentile(widths, 90))
            if not THICK[0] <= width <= THICK[1] or np.ptp(np.percentile(widths, (10, 90))) > 4:
                continue
            at, along = np.array([np.polyval((slope, start), y), y]), np.array([slope, 1.0]) * lean
            across = np.array([along[1], -along[0]])
            if off_hook(at, across, width, mid, down) and all(free(img, low, at, along, s * across, width / 2 + 2, width / 2 + spare + FINGER + ROOM) for s in (1, -1)):
                best = at, along, width, spare
                break
        if best:
            break
    if best is None:
        raise CannotGrasp(f"{'왼쪽' if side == 'left' else '오른쪽'} 손잡이에 손가락이 들어갈 자리가 없습니다")
    at, along, width, spare = best
    toward = -R @ along
    deg = float(np.degrees(np.arctan2(toward[1], toward[0])) % 360)
    length = float(np.ptp(Q[:, 1]))
    return Grasp(tuple(map(float, f.crotch + R @ at)), deg, (deg + 90) % 180, width, float((at[1] - Q[:, 1].min()) / length),
                 length, width + 2 * spare, max(width - SQUEEZE, 0.0), True)
