"""책상에 누운 공구를 위에서 어떻게 잡을지 계산한다. 로봇을 움직이지 않는다. 길이는 mm, 각도는 도.

공구 윤곽(로봇 좌표의 XY)에서 손잡이 방향과 머리 쪽을 찾고, 잡을 점과 폭을 정한다.
그리퍼 높이는 gt_control의 grasp.py가 계산한다.
잡을 점은 좌표가 아니라 "머리 끝에서 전체 길이의 몇 배"(ratio)로 다룬다. 공구가 어떻게 놓여도 다시 쓸 수 있다.
"""
from typing import NamedTuple

import cv2
import numpy as np

PX = 0.5                      # 윤곽을 살필 때 한 칸의 크기(mm)
HEAD = 1.3                    # 한쪽 끝이 반대쪽보다 이만큼 넓어야 머리로 본다
THIN = 1.4                    # 가운데 폭의 이 배수까지를 손잡이로 본다
NECK = 20.0                   # 비율을 모를 때 머리에서 이만큼 떨어진 손잡이를 잡는다. 손끝 폭의 절반과 여유
SPARE = 15.0                  # 내려갈 때 공구와 손가락 사이의 한쪽 여유
SQUEEZE = 10.0                # 공구 폭보다 이만큼 더 오므리라고 해야 힘이 걸린다
WIDEST = 100.0                # 고무를 붙인 RG2가 벌릴 수 있는 폭
FACE = 20.0                   # 손끝 면의 폭. 공구의 긴 방향으로 이만큼 닿는다
MIDDLE = 0.2                  # 넓게 닿는 자리는 가운데에서 전체 길이의 이 배수 안에서만 찾는다. 멀수록 많이 기운다
PLENTY = 60.0                 # 자리를 정해 줬을 때(at) 적어도 이만큼(mm2)은 닿아야 잡는다. 2026-12-28에 놓친 곳은 어림값이 33, 41이었다
ENOUGH = 0.85                 # 가장 넓게 닿는 곳의 이 배수면 충분하다고 보고, 그중 가운데에 가까운 곳을 잡는다
SOFT = 3.0                    # 옆면이 이만큼 들어가 있으면 닿지 않는다고 본다. 덜 들어간 곳은 그만큼 적게 친다
MISS = 5.0                    # 잡는 자리가 앞뒤로 이만큼 빗나가도 넓게 닿아야 한다
LOW = 4.0                     # 오므린 손끝의 바닥에서의 높이. 이보다 낮은 옆면에는 닿지 않는다


class CannotGrasp(Exception):
    """잡으면 안 되거나 어디를 잡을지 알 수 없음"""


class Grasp(NamedTuple):
    point: tuple              # 잡을 점 (x, y)
    handle_deg: float         # 손잡이에서 머리로 가는 방향. 머리를 못 가리면 0~180
    close_deg: float          # 손가락이 오므라드는 방향. 손잡이와 직각
    width: float              # 잡을 곳의 폭
    ratio: float              # 머리 끝에서의 거리 / 전체 길이. 성공하면 DB에 남길 값
    length: float
    open_to: float            # 내려가기 전에 벌릴 폭
    close_to: float           # 오므리라고 명령할 폭
    head: bool                # 어느 쪽이 머리인지 알아냈는지
    area: float = 0.0         # 손끝 면이 닿는 넓이의 어림값(mm2). tops를 줬을 때만


def to_plane(pixels, K, T, z):
    """픽셀을 높이 z인 수평면 위의 로봇 좌표 XY로 바꾼다. K는 카메라 행렬, T는 로봇에서 본 카메라(4x4)."""
    uv = np.asarray(pixels, float).reshape(-1, 2)
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ T[:3, :3].T
    return T[:2, 3] + rays[:, :2] * ((z - T[2, 3]) / rays[:, 2])[:, None]


def _profile(P, mid, deg):
    """손잡이 방향을 가로축으로 돌려 칸마다 (가로 위치, 폭, 가운데의 세로 위치)를 구한다."""
    a = np.radians(deg)
    Q = (P - mid) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    low = Q.min(0) - 2 * PX
    size = np.ceil((Q.max(0) - low) / PX).astype(int) + 3
    img = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(img, [np.round((Q - low) / PX).astype(np.int32)], 1)
    n = img.sum(0).astype(float)
    x = np.nonzero(n)[0]
    y = (img * np.arange(size[1])[:, None]).sum(0)[x] / n[x]
    return x * PX + low[0], n[x] * PX, y * PX + low[1]


def contact(x, wide, y, s, h):
    """자리마다 손끝 면이 공구 옆면에 닿는 넓이(mm2, 한쪽 손가락)를 어림한다. (가로 위치들, 넓이들)
    손끝은 평평해서 튀어나온 곳에 먼저 닿는다. 거기서 많이 들어간 옆면일수록 적게 닿고, SOFT부터는 닿지 않는다고 본다.
    자리가 MISS만큼 빗나갔을 때의 가장 작은 넓이를 돌려준다. 폭이 갑자기 바뀌는 곳을 피하기 위해서다.
    s, h: 공구 윗면을 잰 점들의 가로 위치와 바닥에서의 높이."""
    tops = np.array([np.percentile(h[np.abs(s - v) < 4], 90) if (np.abs(s - v) < 4).sum() > 5 else 0.0 for v in x])
    deep = np.clip(tops - LOW, 0, None)
    spots = np.arange(x[0] + FACE / 2, x[-1] - FACE / 2 + 1e-6, 1.0)
    areas = []
    for at in spots:
        on = np.abs(x - at) <= FACE / 2
        up, down = (y + wide / 2)[on], (y - wide / 2)[on]
        fits = up.max() - down.min() + 2 * SPARE <= WIDEST
        sides = [(deep[on] * np.clip(1 - gap / SOFT, 0, 1)).sum() * PX for gap in (up.max() - up, down - down.min())]
        areas.append(min(sides) if fits else 0.0)      # 적게 닿는 쪽이 먼저 미끄러진다
    areas = np.array(areas)
    return spots, np.array([areas[np.abs(spots - at) <= MISS].min() for at in spots])


def widest_contact(x, wide, y, s, h, away=None, exact=False, within=None):
    """가운데 근처에서 넓게 닿는 (가로 위치, 넓이). 가장 넓은 곳의 ENOUGH배만 되면 가운데에 가까운 쪽을 고른다.
    away를 주면 가운데에서 그 거리 안에서, PLENTY만큼 닿으면서 그 자리에 가장 가까운 곳을 고른다. exact면 넓이와 상관없이 바로 그 자리다.
    within=(처음, 끝)을 주면 가운데에서 그 사이에서만 찾는다. PLENTY만큼 닿는 곳이 없으면 그 안에서 가장 넓은 편인 곳을 고른다."""
    mid = (x[0] + x[-1]) / 2
    spots, areas = contact(x, wide, y, s, h)
    if within is not None:
        inside = (spots - mid >= within[0]) & (spots - mid <= within[1])
        spots, areas = spots[inside], areas[inside]
        if not len(spots):
            raise CannotGrasp(f"공구 끝에서 {FACE / 2:.0f}mm 안쪽이라 손끝이 걸치지 못합니다")
        good = areas >= min(PLENTY, ENOUGH * areas.max())
        k = np.argmin(np.abs(spots[good] - mid - away))
        return float(spots[good][k]), float(areas[good][k])
    if exact:
        if not x[0] + FACE / 2 <= mid + away <= x[-1] - FACE / 2:
            raise CannotGrasp(f"공구 끝에서 {FACE / 2:.0f}mm 안쪽이라 손끝이 걸치지 못합니다")
        return mid + away, float(np.interp(mid + away, spots, areas))
    if away is not None:
        good = spots[(areas >= PLENTY) & (np.abs(spots - mid) <= abs(away) + 0.5)]
        if not len(good):
            raise CannotGrasp(f"가운데에서 {abs(away):.0f}mm 안에 손끝 면이 넓게 닿을 자리가 없습니다")
        k = np.argmin(np.abs(good - mid - away))
        return float(good[k]), float(areas[spots == good[k]][0])
    near = np.abs(spots - mid) <= MIDDLE * (x[-1] - x[0])
    spots, areas = spots[near], areas[near]
    if not len(areas) or areas.max() <= 0:
        raise CannotGrasp("가운데 근처에 손끝 면이 닿을 자리가 없습니다")
    good = spots[areas >= ENOUGH * areas.max()]
    k = np.argmin(np.abs(good - mid))
    return float(good[k]), float(areas[spots == good[k]][0])


def plan(outline, ratio=None, tops=None, hole=None, grip=None, at=None, exact=False, within=None):
    """윤곽 -> Grasp. ratio를 모르면(None) 머리 바로 옆 손잡이를, 머리가 없는 공구는 가운데를 잡는다.
    tops(공구 윗면의 점들: x, y, 바닥에서의 높이)를 주면 ratio 대신, 가운데 근처에서 손끝 면이 넓게 닿는 곳을 잡는다.
    hole(구멍 가운데 x, y)과 grip(mm)을 주면 구멍 쪽을 머리로 보고, 구멍 가운데에서 grip만큼 떨어진 손잡이를 잡는다(렌치).
    tops와 함께 at=(거리, 방향)을 주면 가운데에서 그 방향(도)으로 그 거리까지 가되 넓게 닿는 곳을 잡는다. 결과의 긴 방향도 그쪽에 맞춘다.
    찍을 때마다 머리 쪽을 다르게 보아도 같은 쪽을 +로 세기 위해서다. 방향이 None이면 찾은 긴 방향을 쓴다.
    exact면 닿는 넓이를 따지지 않고 바로 그 거리를 잡는다. 사람이 고른 자리에 쓴다.
    within=(처음, 끝)이면 가운데에서 그 사이의 넓게 닿는 곳 가운데 at에 가장 가까운 곳을 잡는다."""
    P = np.asarray(outline, float).reshape(-1, 2)
    if len(P) < 3 or ratio is not None and not 0 < ratio < 1:
        raise CannotGrasp("윤곽이나 비율이 잘못되었습니다")
    mid, (w, h), deg = cv2.minAreaRect(P.astype(np.float32))
    mid = np.array(mid)
    deg += 90 if h > w else 0
    if max(w, h) < 30 or max(w, h) < 1.5 * min(w, h):
        raise CannotGrasp("길쭉하지 않아 손잡이 방향을 알 수 없습니다")
    for _ in range(4):                                 # 머리를 빼고 손잡이의 가운뎃줄에 방향을 맞춘다
        x, wide, y = _profile(P, mid, deg)
        thin = wide <= THIN * np.median(wide)
        deg += np.degrees(np.arctan(np.polyfit(x[thin], y[thin], 1)[0]))

    x, wide, y = _profile(P, mid, deg)
    n = max(len(x) // 4, 1)
    left, right = wide[:n].mean(), wide[-n:].mean()
    known = max(left, right) >= HEAD * min(left, right)
    if hole is not None:                               # 구멍이 있는 쪽을 머리로 본다. 렌치는 양 끝 폭이 비슷하다
        a = np.radians(deg)
        known, flip = True, (np.asarray(hole, float) - mid) @ [np.cos(a), np.sin(a)] < 0
        if flip:
            deg += 180
            x, wide, y = _profile(P, mid, deg)
    elif known and left > right:                       # 머리가 늘 +x 쪽에 오게 뒤집는다
        deg += 180
        x, wide, y = _profile(P, mid, deg)
    away, toward = at or (None, None)
    turned = toward is not None and np.cos(np.radians(deg - toward)) < 0
    if turned:
        deg += 180
        x, wide, y = _profile(P, mid, deg)
    length = float(x[-1] - x[0] + PX)
    area = 0.0
    if hole is not None:
        a = np.radians(deg)
        ratio = (x[-1] - ((np.asarray(hole, float) - mid) @ [np.cos(a), np.sin(a)] - grip)) / length
    elif tops is not None:
        a = np.radians(deg)
        spot, area = widest_contact(x, wide, y, (tops[:, :2] - mid) @ [np.cos(a), np.sin(a)], tops[:, 2], away, exact, within)
        ratio = (x[-1] - spot) / length
    elif not known and ratio is not None and abs(ratio - 0.5) > 0.05:
        raise CannotGrasp("어느 쪽이 머리인지 알 수 없습니다")

    if ratio is None:
        ratio = 0.5
        if known:
            head = np.nonzero(wide[len(x) // 2:] > THIN * np.median(wide))[0]
            if len(head):
                ratio = (x[-1] - x[len(x) // 2 + head[0]] + NECK) / length
    near = np.abs(x - (x[-1] - ratio * length)) <= 8   # 손끝이 닿는 앞뒤 8mm
    if not near.any():
        raise CannotGrasp("잡을 점이 공구 밖입니다")
    width = float(wide[near].max())
    if width + 2 * SPARE > WIDEST:
        raise CannotGrasp(f"잡을 곳의 폭이 {width:.0f}mm라 손가락이 들어갈 자리가 모자랍니다")
    a = np.radians(deg)
    at = np.array([x[-1] - ratio * length, y[near].mean()])
    point = mid + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ at
    deg = float(deg % (360 if known or toward is not None else 180))
    return Grasp(tuple(map(float, point)), deg, (deg + 90) % 180, width, float(ratio), length,
                 width + 2 * SPARE, max(width - SQUEEZE, 0.0), bool(known and not turned), area)


def holding(measured, grasp):
    """오므린 뒤 그리퍼가 알려 준 폭으로 공구를 잡았는지 판단한다."""
    return measured > grasp.close_to + 2 and abs(measured - grasp.width) < 8
