"""새 공구를 잡을 곳. 위에서 본 윤곽의 중심 근처에서 두 옆면이 곧고 구멍이 아닌 곳을 고른다. 로봇을 움직이지 않는다. 길이는 mm.

무게중심을 옮겨 잡으며 찾던 tool_balance 대신 쓴다(2026-12-29 사용자 결정). 공구 두께가 고르면 면적 중심이 무게중심에 가깝다.
망치처럼 머리가 두꺼운 공구는 무거운 쪽을 덜 쳐서 손잡이 쪽으로 어긋난다. 그래서 깊이로 높이를 곱한 부피 중심(volume_center)도 구한다.
위치는 모두 윤곽의 가운데(mid)에서 긴 방향(deg)으로 잰 거리다. tool_balance의 '가운데에서 화살표 쪽 mm'와 같다.
"""
from typing import NamedTuple

import cv2
import numpy as np
from gt_vision.grasp import FACE, SPARE, WIDEST, _profile

SLACK = 60.0                  # 중심에서 이만큼 안에서 옆면이 곧은 곳을 먼저 찾는다. 2026-12-30 몽키의 볼록한 고무 손잡이(중심 근처)보다
                              # 곧은 쇠 목(중심에서 30~50mm)을 잡게 15에서 넓혔다(사용자 요청: 부피 중심에 가까우면서 파지면이 평평한 곳)
STEP = 1.0                    # 잡을 곳 후보의 간격
LEAN = 0.02                   # 중심에서 1mm 멀어질 때마다 옆면이 이만큼(mm) 더 굽은 것으로 친다. 임시값(실기 로그의 굽음을 보고 맞춘다)
SMOOTH = 5.0                  # 옆면 굽음을 잴 때 이 길이(mm)로 고른다. 곧은 막대의 윤곽에서도 픽셀 잡음으로 1~1.5mm가 나왔다(가상 시험)
AWAY = 0.1                    # 구멍에서 1mm 멀어질 때마다 옆면이 이만큼(mm) 덜 굽은 것으로 친다. LEAN보다 커서 구멍 반대쪽으로 간다.
                              # 2026-12-30 실기: 옆면 굽음으로는 고무 손잡이와 쇠 목이 같게(1.0mm) 나와 구멍 쪽 고무를 잡고 놓침.
                              # 사용자 요청: 구멍과 먼 쪽을 잡는다(몽키는 구멍이 손잡이 끝이라 쇠 목 쪽이 된다). 임시값
                              # 0.05에서는 고무가 쇠로 가늘어지는 곳(+16mm)을 잡고 놓쳐 0.1로 올렸다(2026-12-30 실기, 사용자: 더 평평한 목을 잡게)
EDGE = 3.0                    # 옆면 굽음을 손끝 면보다 양쪽으로 이만큼(mm) 더 넓게 잰다. 화면 윤곽(YOLO)은 가늘어지는 곳을 완만하게 그려
                              # 손끝 면 안에서는 굽음이 작게(1.5mm) 나왔다. 임시값
FLAT = 1.0                    # 옆면 굽음이 이보다 작으면(mm) 곧은 것으로 본다. 윤곽의 잡음 정도. 임시값
SEAM, PLAIN = 0.12, 8.0       # 손끝 면 안에서 색이 PLAIN보다 더 바뀌면, 1만큼 바뀔 때마다 옆면이 SEAM(mm) 더 굽은 것으로 친다. 고무가 쇠로 바뀌는 곳에는
                              # 턱이 있는데 화면 윤곽은 이를 뭉갠다. 2026-12-28, 12-30 실기에서 그 경계에 걸친 자리는 모두 놓치고 쇠 목 안은 4번 모두 버텼다.
                              # 12-28 몽키 사진 27장에 맞춘 임시값(test/data/monkey_1228.json)
SIDES = np.array([-0.4, -0.35, -0.3, 0.3, 0.35, 0.4])   # 색을 볼 곳. 폭의 가운데가 0, 옆면이 ±0.5
LIGHT = 0.3                   # 밝기의 변화는 이만큼만 친다. 검은 고무와 쇠는 밝기로만 갈리지만, 쇠의 빛 반사도 밝기를 바꾼다


class Spot(NamedTuple):
    center: float             # 면적 중심. 가운데에서 긴 방향으로 mm
    across: float             # 면적 중심이 가운데에서 옆으로 떨어진 거리(mm). 긴 방향에서 왼쪽이 +
    on_tool: bool             # 면적 중심이 공구 위에 있는지. ㄱ자 공구는 공구 밖에 떨어진다
    at: float                 # 잡을 곳. 가운데에서 긴 방향으로 mm. 잡을 곳이 없으면 None
    width: float              # 잡을 곳에서 손끝 면(FACE)에 닿는 가장 넓은 폭. 잡을 곳이 없으면 0
    why: str                  # 사람에게 보여 줄 설명
    bend: float = 0.0         # 잡을 곳에서 손끝 면에 닿는 두 옆면 가운데 더 굽은 쪽의 굽음(mm)
    seam: float = 0.0         # 잡을 곳의 손끝 면 안에서 색이 바뀌는 정도. PLAIN보다 크면 재질의 경계에 걸쳤을 수 있다
    bends: str = ""           # 중심 둘레 5mm마다의 옆면 굽음(로그용)


def area_center(flat, mid, deg):
    """flat(바닥 평면의 윤곽, 로봇 좌표 mm)의 면적 중심 -> (긴 방향 거리, 옆 거리, 공구 위인지)"""
    P = np.asarray(flat, np.float32).reshape(-1, 2)
    m = cv2.moments(P)
    if m["m00"] <= 0:
        raise ValueError("윤곽의 넓이가 0입니다")
    c = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    a = np.radians(deg)
    d = c - np.asarray(mid, float)
    along, across = float(d @ [np.cos(a), np.sin(a)]), float(d @ [-np.sin(a), np.cos(a)])
    return along, across, cv2.pointPolygonTest(P.reshape(-1, 1, 2), tuple(map(float, c)), False) >= 0


def volume_center(xy, heights, flat, mid, deg):
    """윤곽 안의 점들(xy, 로봇 좌표 mm)에 heights(그 점이 맡은 부피나 높이)로 무게를 주어 구한 부피 중심 -> (긴 방향 거리, 옆 거리, 공구 위인지).
    재질의 무게 차이(쇠와 고무)는 모른다."""
    xy, w = np.asarray(xy, float).reshape(-1, 2), np.clip(np.asarray(heights, float), 0.0, None)
    if len(xy) != len(w) or w.sum() <= 0:
        raise ValueError("높이가 있는 점이 없습니다")
    c = (xy * w[:, None]).sum(0) / w.sum()
    a = np.radians(deg)
    d = c - np.asarray(mid, float)
    P = np.asarray(flat, np.float32).reshape(-1, 1, 2)
    return float(d @ [np.cos(a), np.sin(a)]), float(d @ [-np.sin(a), np.cos(a)]), cv2.pointPolygonTest(P, tuple(map(float, c)), False) >= 0


def blocked(v, holes):
    """v에서 손끝 면이 구멍에 걸리는지. holes: [(구멍 가운데의 긴 방향 거리, 지름)]"""
    return any(abs(v - at) < size / 2 + FACE / 2 for at, size in holes)


def bend(x, wide, y, v):
    """v에서 손끝 면(FACE)에 닿는 두 옆면 가운데 더 굽은(또는 비스듬한) 쪽이 긴 방향과 나란한 선에서 벗어난 폭(mm). 닿을 곳이 없으면 None.
    평평한 손끝은 곧은 옆면에는 면 전체로 닿지만, 볼록한 옆면(몽키의 고무 손잡이)에는 한 점으로 닿아 들 때 미끄러졌다(2026-12-30 실기)."""
    x, reach = np.asarray(x, float), FACE / 2 + EDGE
    on = np.abs(x - v) <= reach + SMOOTH                     # 다듬을 때 양 끝이 덜 다듬어지지 않게 조금 넓게 자른다
    if not (np.abs(x - v) <= FACE / 2).any():
        return None
    xs, w, c = x[on], np.asarray(wide, float)[on], np.asarray(y, float)[on]
    k = max(1, int(round(SMOOTH / max(float(np.median(np.diff(xs))) if len(xs) > 1 else 1.0, 1e-6))))
    inside = np.abs(xs - v) <= reach
    sides = []
    for edge in (c + w / 2, c - w / 2):
        if len(edge) >= k > 1:                               # 윤곽의 픽셀 잡음(곧은 막대에서도 1~1.5mm)을 SMOOTH 폭으로 고른다
            edge = np.convolve(np.pad(edge, k // 2, mode="edge"), np.ones(k) / k, mode="same")[k // 2:k // 2 + len(xs)]
        sides.append(np.ptp(edge[inside]))
    return float(max(sides))


def tint(bgr, K, T, z, mid, deg, x, wide, y):
    """_profile의 자리(x)마다 두 옆면 안쪽의 공구 색 [자리, 옆면, (L, a, b)]. 화면 밖은 nan.
    폭의 가운데는 보지 않는다. 손끝이 닿는 곳이 아니고, 손잡이에 붙은 상표 때문에 경계로 잘못 보았다(12-24 플라스틱 몽키 사진).
    K: 카메라 행렬, T: 로봇에서 본 카메라(4x4), z: 공구 윗면의 높이"""
    a = np.radians(deg)
    u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    side = np.asarray(y, float)[:, None] + np.asarray(wide, float)[:, None] * SIDES
    P = np.asarray(mid, float) + np.asarray(x, float)[:, None, None] * u + side[..., None] * n
    C = (np.concatenate([P, np.full(side.shape + (1,), float(z))], -1) - T[:3, 3]) @ T[:3, :3]
    px, py = (np.float32(C[..., i] / C[..., 2] * K[i, i] + K[i, 2]) for i in (0, 1))
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2LAB)
    got = cv2.remap(lab, px, py, cv2.INTER_LINEAR).astype(float)
    got[(px < 0) | (py < 0) | (px > bgr.shape[1] - 1) | (py > bgr.shape[0] - 1)] = np.nan
    got = got.reshape(len(got), 2, -1, 3)
    out = np.full((len(got), 2, 3), np.nan)
    seen = ~np.isnan(got[..., 0]).all(2)
    out[seen] = np.nanmedian(got[seen], 1)
    return out


def seam(x, color, v):
    """v에서 손끝 면(양쪽 EDGE 더)에 닿는 두 옆면의 색이 바뀌는 정도. 재질의 경계는 양쪽에서 함께 바뀌므로 덜 바뀐 쪽을 쓴다. 색을 모르면 0"""
    if color is None:
        return 0.0
    sides = []
    for q in np.moveaxis(np.asarray(color, float)[np.abs(np.asarray(x, float) - v) <= FACE / 2 + EDGE], 1, 0):
        q = q[~np.isnan(q).any(1)]
        if len(q) < 5:
            return 0.0
        low, high = np.percentile(q, [5, 95], axis=0)
        sides.append(np.linalg.norm((high - low) * [LIGHT, 1.0, 1.0]))
    return float(min(sides))


def pick(x, wide, goal, holes=(), slack=SLACK, y=None, color=None):
    """x, wide, y(_profile의 긴 방향 위치, 폭, 가운데의 옆 위치)에서 goal 가까이 두 옆면이 곧고 구멍과 먼 곳 -> (잡을 곳, 그곳의 폭, 굽음).
    없으면 (None, 0, 0). goal에서 slack 안을 먼저 보고, 없으면 공구 전체에서 goal에 가장 가까운 곳을 고른다.
    손끝 면 안에서 폭이 바뀌면(턱) 들 때 가는 쪽으로 밀려나고(2026-12-28 실기), 옆면이 볼록하면 한 점으로만 닿아 미끄러진다(2026-12-30 실기).
    손가락이 못 벌어질 만큼 넓은 곳과 구멍 위는 뺀다. y를 주지 않으면 공구가 곧다고 보고 폭만 본다.
    color(tint의 결과)를 주면 색이 바뀌는 곳, 곧 재질의 경계에 걸치는 자리를 피한다."""
    x, wide = np.asarray(x, float), np.asarray(wide, float)
    y = np.zeros_like(x) if y is None else np.asarray(y, float)
    spots = np.arange(x[0] + FACE / 2, x[-1] - FACE / 2 + 1e-6, STEP)
    best = (np.inf, None, 0.0, 0.0)
    for v in spots:
        w = wide[np.abs(x - v) <= FACE / 2]
        if not len(w) or w.max() + 2 * SPARE > WIDEST or blocked(v, holes):
            continue
        far, b = abs(v - goal), bend(x, wide, y, v)
        gap = min((abs(v - at) for at, _ in holes), default=0.0)               # 가장 가까운 구멍까지
        edge = SEAM * max(0.0, seam(x, color, v) - PLAIN)
        cost = max(b, FLAT) + edge + LEAN * far - AWAY * gap + (0.0 if far <= slack else 1000.0 + far)   # slack 밖은 안에 없을 때만
        if cost < best[0]:
            best = (cost, float(v), float(w.max()), b)
    return best[1:]


def bends(x, wide, y, goal, step=5.0, slack=SLACK):
    """goal에서 slack 안의 step마다 옆면 굽음 -> '+0:2.1 +5:1.4 ...'. 실기 로그로 FLAT, LEAN, AWAY를 맞출 때 본다."""
    out = []
    for v in np.arange(np.ceil((goal - slack) / step) * step, goal + slack + 1e-6, step):
        b = bend(x, wide, y, v) if x[0] + FACE / 2 <= v <= x[-1] - FACE / 2 else None
        if b is not None:
            out.append(f"{v:+.0f}:{b:.1f}")
    return " ".join(out)


def choose(flat, mid, deg, holes=(), center=None, name="면적 중심", color=None):
    """중심을 구하고 그 근처의 잡을 곳을 고른다 -> Spot. holes: [(긴 방향 거리, 지름)]
    center: 미리 구한 (긴 방향 거리, 옆 거리, 공구 위인지). 없으면 면적 중심을 쓴다. name: 설명에 쓸 중심의 이름.
    color: _profile의 (x, 폭, 가운데) -> tint의 결과. 없으면 색을 보지 않는다"""
    center, across, on = center or area_center(flat, mid, deg)
    x, wide, y = _profile(np.asarray(flat, float).reshape(-1, 2), np.asarray(mid, float), deg)
    color = color(x, wide, y) if color else None
    at, width, b = pick(x, wide, center, holes, y=y, color=color)
    where = f"{name}: 가운데에서 {center:+.0f}mm" + ("" if on else f" (공구 밖, 옆으로 {across:+.0f}mm)")
    if at is None:
        return Spot(center, across, on, None, 0.0, f"{where}. 손가락이 들어가면서 구멍이 아닌 곳이 없습니다")
    there = bend(x, wide, y, center)
    said = f"{name} 바로 그곳" if abs(at - center) < 0.5 else f"{name}에서 {at - center:+.0f}mm 옮긴 곳(가운데에서 {at:+.0f}mm)"
    near = f", 중심에서는 {there:.1f}mm" if there is not None and abs(at - center) >= 0.5 else ""
    s = seam(x, color, at)
    crossing = f", 색이 바뀌는 경계에 걸침({s:.0f})" if s > PLAIN else ""
    return Spot(center, across, on, at, width, f"{where}. 잡을 곳: {said}, 폭 {width:.0f}mm, 옆면 굽음 {b:.1f}mm{near}{crossing}", b, s,
                bends(x, wide, y, center))
