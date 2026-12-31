"""걸린 공구를 색이나 등록한 모양 없이 찾는다. 길이는 mm.

  python3 -m gt_control.rack.hung_find 스캔폴더 후크번호... --scene docs/scene

깊이로 판에서 튀어나온 것을 찾아 대략의 자리를 잡고, 그 둘레에서만 컬러의 경계를 찾아 자루 양쪽 선을 맞춘다.
깊이의 가장자리는 몇 mm씩 번지고, 컬러만 보면 판의 구멍과 그림자, 밝은 공구를 헷갈리기 때문이다.
구멍은 모양을 정해 두지 않고 여러 방향에서 뚫려 보인 곳을 합쳐서 잰다. 후크가 가리는 자리가 방향마다 다르다.
등록하지 않은 공구도 자리, 기울기, 폭, 잡을 만한 곳까지는 잰다. 후크에 어떻게 걸렸는지(구멍, 머리)는 알아내지 못한다."""
import argparse
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from gt_control.rack.hang import ROD, rod

S = 4                         # 판을 정면으로 편 사진의 1mm당 화소 수
WIDE, TOP = 60, 30            # 후크 왼쪽과 오른쪽, 위쪽으로 보는 거리
BELOW = 15                    # 후크 아래 이만큼은 고리나 머리라서 자루로 보지 않는다
RISE = 3.0                    # 둘레의 판보다 이만큼은 튀어나와야 공구로 본다
AWAY = 7.0                    # 깊이로 찾은 가장자리에서 컬러의 경계를 찾는 거리
CONTRAST = 25               # 공구와 판의 밝기가 이만큼은 달라야 구멍을 잰다(0~255)
SEEN = 0.6                    # 자루 줄의 이만큼에서 양쪽 경계가 보여야 한다


class Found(NamedTuple):
    """좌표는 후크(둘이면 가운데)가 판에 꽂힌 곳에서 오른쪽, 아래쪽으로 잰 거리"""
    down: np.ndarray          # 잰 줄들
    left: np.ndarray          # 줄마다 왼쪽 경계. 안 보인 줄은 nan
    right: np.ndarray
    slope: float              # 자루 가운데 선이 1mm 내려갈 때 오른쪽으로 가는 거리
    offset: float             # 가운데 선을 후크 높이까지 늘였을 때의 오른쪽 거리
    front: float              # 판(지도)에서 자루 앞면까지. 깊이 카메라 값 그대로
    board: float              # 둘레의 판이 읽힌 높이. 0이어야 맞다
    seen: float               # 양쪽 경계가 다 보인 줄의 비율


def flatten(shot, rack, spot, down):
    """spot을 지나는 판과 평행한 면으로 편 (회색 사진, 판에서의 높이). 화면 밖은 nan"""
    image, depth, K, T = shot
    if T[:3, 2] @ rack.n > -0.6:
        raise ValueError("판을 너무 비스듬히 본 사진")
    H = K @ T[:3, :3].T @ np.stack([rack.r / S, -rack.u / S, spot - T[:3, 3] - WIDE * rack.r + TOP * rack.u], 1)
    x, y = np.meshgrid(np.arange(2 * WIDE * S), np.arange(round((TOP + down) * S)))
    p = np.stack([x, y, np.ones_like(x)], -1) @ H.T
    if (p[..., 2] <= 0).any():
        raise ValueError("화면 밖")
    u, v = (p[..., k] / p[..., 2] for k in (0, 1))
    inside = (u >= 0) & (v >= 0) & (u < image.shape[1] - 1) & (v < image.shape[0] - 1)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.remap(gray, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR).astype(np.float32)
    ui, vi = (np.rint(np.clip(a, 0, n - 1)).astype(int) for a, n in ((u, image.shape[1]), (v, image.shape[0])))
    z = depth[vi, ui].astype(float)
    away = (T[:3, 3] - rack.hooks[0][1]) @ rack.n
    # 같은 광선 위에서는 판 법선 쪽 거리도 깊이에 비례한다
    height = away - (away - (spot - rack.hooks[0][1]) @ rack.n) * z / p[..., 2]
    gray[~inside] = np.nan
    height[~inside | (z <= 0)] = np.nan
    return gray, height


def rough(height):
    """깊이만으로 찾은 자루의 (줄, 왼쪽, 오른쪽, 앞면, 둘레 판의 높이)"""
    board = float(np.nanmedian(height))
    y0 = (TOP + BELOW) * S
    # 카메라 깊이는 옆 점과 몇 mm씩 다르다. 자루를 따라 5mm, 가로로 2mm를 묶어 흔들림을 줄인다
    h = cv2.blur(np.nan_to_num(height, nan=board).astype(np.float32), (2 * S + 1, 5 * S + 1))[y0:]
    tall = h - board
    near = tall[:, (WIDE - 30) * S:(WIDE + 30) * S]
    top = float(np.median(np.percentile(near, 95, axis=1)))
    if top < RISE:
        raise ValueError(f"판에서 튀어나온 공구가 없음({top:.1f}mm)")
    n, labels, stats, _ = cv2.connectedComponentsWithStats((tall > top / 2).astype(np.uint8))
    best = [i for i in range(1, n) if stats[i, cv2.CC_STAT_HEIGHT] > 40 * S]
    if not best:
        raise ValueError("자루처럼 길게 이어진 것이 없음")
    across = {i: abs(np.median(np.nonzero(labels == i)[1]) / S - WIDE) for i in best}
    pick = min(best, key=across.get)
    if across[pick] > 30:
        raise ValueError("후크 아래에 공구가 없음")
    mask = labels == pick
    rows = np.flatnonzero(mask.sum(1) > 4 * S)
    rows = rows[::S // 2]
    left, right = mask[rows].argmax(1) / S - WIDE, WIDE - mask[rows][:, ::-1].argmax(1) / S
    middle = np.rint(((left + right) / 2 + WIDE) * S).astype(int)
    strip = height[y0:][rows[:, None], np.clip(middle[:, None] + np.arange(-2 * S, 2 * S + 1), 0, height.shape[1] - 1)]
    return rows / S + BELOW, left, right, float(np.nanmedian(strip)), board


def straight(y, x):
    """튀는 줄을 버리며 맞춘 직선 (기울기, 절편)"""
    good = np.isfinite(x)
    for limit in (6, 3, 1.5):
        a, b = np.polyfit(y[good], x[good], 1)
        off = np.abs(x - a * y - b)
        good = off < max(limit, np.nanmedian(off))
    return float(a), float(b)


def edge(change, y, guess, side):
    """깊이로 찾은 선 guess(기울기, 절편) 둘레에서 컬러가 가장 뚜렷하게 바뀌는 직선. side: 왼쪽 경계면 -1, 오른쪽이면 1"""
    rows = ((TOP + y) * S).astype(int)
    slopes = guess[0] + np.tan(np.radians(np.arange(-4, 4.1, 0.5)))
    shifts = np.arange(-AWAY, AWAY + 0.1, 0.25)
    mid = y.mean()
    at = guess[0] * mid + guess[1]
    x = at + shifts[None, :, None] + slopes[:, None, None] * (y - mid)
    col = np.clip(np.rint((x + WIDE) * S).astype(int), 0, change.shape[1] - 1)
    v = change[rows, col]
    # 판 구멍처럼 몇 줄만 센 곳이 이기지 않게 자른다. 밝은 공구와 어두운 공구를 모두 보되 한 선에서는 한쪽만 센다
    cap = max(4.0, float(np.nanpercentile(np.abs(change[rows]), 97)))
    score = np.abs(np.nanmean(np.clip(v, -cap, cap), 2))
    if not np.isfinite(score).any() or np.nanmax(score) < 2:
        raise ValueError("컬러에서 자루의 경계가 보이지 않음")
    ok = score >= 0.6 * np.nanmax(score)                       # 자루 안의 홈보다 바깥 경계를 고른다
    outer = np.nanmax(np.where(ok, side * shifts[None], -np.inf))
    score = np.where(np.abs(side * shifts[None] - outer) <= 1, score, -1)
    i, j = np.unravel_index(np.nanargmax(score), score.shape)
    sign = np.sign(np.nanmean(v[i, j]))
    # 줄마다 그 선에서 2mm 안의 경계를 다시 찾아 자루의 굴곡을 남긴다
    fine = np.arange(-2, 2.01, 1 / S)
    near = np.clip(np.rint((x[i, j][:, None] + fine + WIDE) * S).astype(int), 0, change.shape[1] - 1)
    w = sign * change[rows[:, None], near]
    k = np.nan_to_num(w, nan=-1).argmax(1)
    return np.where(w[np.arange(len(k)), k] > 0.3 * np.nanmax(score), x[i, j] + fine[k], np.nan)


def find(shot, rack, hooks, down=160.0):
    """한 장에서 자루를 찾는다. 못 찾으면 ValueError"""
    foot = np.mean([h[1] for h in hooks], 0)
    front = 15.0
    for _ in range(3):                                         # 앞면 높이를 알아야 비스듬한 사진에서 옆 자리가 맞는다
        gray, height = flatten(shot, rack, foot + rack.n * front, down)
        y, left, right, new, board = rough(height)
        done, front = abs(new - front) < 0.5, new
        if done:
            break
    change = cv2.Sobel(cv2.blur(np.nan_to_num(gray, nan=0), (3, 2 * S + 1)), cv2.CV_32F, 1, 0, ksize=3) / 4
    change[cv2.dilate(np.isnan(gray).astype(np.uint8), np.ones((9, 9))) > 0] = np.nan
    a = edge(change, y, straight(y, left), -1)
    b = edge(change, y, straight(y, right), 1)
    both = np.isfinite(a) & np.isfinite(b)
    if both.mean() < SEEN:
        raise ValueError(f"자루 양쪽 경계가 {both.mean():.0%}만 보임")
    slope, offset = straight(y, np.where(both, (a + b) / 2, np.nan))
    return Found(y, a, b, slope, offset, front, board, float(both.mean()))


def hidden(shape, shot, rack, hook, front):
    """앞면 높이로 편 사진에서 후크 막대가 비치는 곳. 공구와 색이 같아도 구멍을 막은 것으로 세지 않는다."""
    mask, eye = np.zeros(shape, np.uint8), shot[3][:3, 3]
    for out, high in rod(hook[2])[::4]:
        p = hook[1] + rack.n * out + rack.u * high
        t = ((eye - hook[1]) @ rack.n - front) / ((eye - p) @ rack.n)
        q = eye + (p - eye) * t - hook[1]
        cv2.circle(mask, (round((q @ rack.r + WIDE) * S), round((TOP - q @ rack.u) * S)), round((ROD / 2 * t + 1) * S), 1, -1)
    return mask > 0


def opening(shots, rack, hook, founds):
    """후크가 지나는 구멍 안에서 막대가 가장 여유 있게 지날 곳의 (오른쪽, 아래쪽, 그 둘레의 반지름). 좌표는 Found와 같다.
    걸린 공구는 구멍 안쪽 윗면이 막대에 닿아 있다. 막대에 가려 잘 안 보이는 위쪽은 재지 않고 막대 윗면에서 막혔다고 본다.
    한 방향에서라도 공구가 보인 곳은 막힌 곳이다. 막대가 앞을 가려도 다른 방향에서 고리가 보이면 막힌 곳으로 남는다."""
    front = float(np.median([f.front for f in founds]))
    blocked = seen = None
    for shot, f in zip(shots, founds):
        gray, _ = flatten(shot, rack, hook[1] + rack.n * front, 60)
        y = f.down[(f.down < 55) & np.isfinite(f.left + f.right)]
        x = f.slope * y + f.offset
        rows, cols = ((TOP + y) * S).astype(int), ((WIDE + x) * S).astype(int)
        tool, board = np.nanmedian([gray[rows, cols + d] for d in range(-2 * S, 2 * S + 1)]), np.nanmedian(gray)
        if not abs(tool - board) >= CONTRAST:
            raise ValueError("공구와 판의 밝기가 비슷해 구멍을 재지 못함")
        dark = (gray < (tool + board) / 2) if tool < board else (gray > (tool + board) / 2)
        dark &= ~hidden(gray.shape, shot, rack, hook, front)
        blocked = dark if blocked is None else blocked | dark
        seen = np.isfinite(gray) if seen is None else seen & np.isfinite(gray)
    if not seen[:(TOP + 35) * S, (WIDE - 25) * S:(WIDE + 25) * S].all():
        raise ValueError("구멍 둘레가 화면 밖")
    # 사진 사이의 어긋남으로 생긴 가는 틈은 막힌 것으로 본다
    blocked = cv2.morphologyEx(blocked.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((S, S), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blocked)
    for i in range(1, n):                                      # 고리 안으로 보이는 판 구멍 같은 작은 섬은 막힌 곳이 아니다
        if stats[i, cv2.CC_STAT_AREA] < 60 * S * S:
            blocked[labels == i] = 0
    blocked[:round((TOP - ROD / 2) * S)] = 1
    _, labels = cv2.connectedComponents(1 - blocked, connectivity=4)
    here = labels[(TOP - 2) * S:(TOP + 2) * S + 1, (WIDE - 2) * S:(WIDE + 2) * S + 1]
    ids = np.bincount(here[here > 0], minlength=2)
    if not ids.any():
        raise ValueError("후크 자리에 구멍이 보이지 않음")
    free = labels == ids.argmax()
    y, x = np.nonzero(free)
    if x.min() == 0 or x.max() == free.shape[1] - 1 or y.max() == free.shape[0] - 1:
        raise ValueError("구멍이 닫혀 보이지 않음")
    room = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) / S
    y, x = np.nonzero(room >= room.max() - 0.25)              # 긴 구멍은 넓은 곳이 여럿이다. 막대에 가까운 곳을 쓴다
    k = np.hypot(x / S - WIDE, y / S - TOP).argmin()
    return float(x[k] / S - WIDE), float(y[k] / S - TOP), float(room.max())


def main():
    from gt_control.rack.hang import load
    from gt_control.rack.hung_look import scan

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("hooks", nargs="+", type=int)
    parser.add_argument("--scene", default="docs/scene")
    parser.add_argument("--down", type=float, default=160)
    a = parser.parse_args()
    rack, _ = load(a.scene)
    for i, shot in enumerate(scan(a.folder), 1):
        try:
            f = find(shot, rack, [rack.hooks[n - 1] for n in a.hooks], a.down)
        except ValueError as e:
            print(f"{i}번 사진: {e}")
            continue
        w = f.right - f.left
        print(f"{i}번 사진: 기울기 {np.degrees(np.arctan(f.slope)):.2f}도, 후크 높이에서 옆 {f.offset:.1f}mm, 앞면 {f.front:.1f}mm(판 {f.board:.1f}), "
              f"폭 {np.nanmedian(w):.1f}mm({np.nanpercentile(w, 10):.1f}~{np.nanpercentile(w, 90):.1f}), 보인 줄 {f.seen:.0%}, 아래 {f.down[0]:.0f}~{f.down[-1]:.0f}mm")


if __name__ == "__main__":
    main()
