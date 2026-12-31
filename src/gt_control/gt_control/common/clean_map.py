"""스캔에서 책상 면, 걸이판, 그 사이 나무턱만 남긴 맵과, 정면으로 편 걸이판 사진, 구멍 좌표를 만든다. 원본은 고치지 않는다.

  python3 -m gt_control.common.clean_map 스캔폴더 새폴더

빈 작업장을 찍은 스캔에 쓴다. 면은 평평하게 만들므로 고리나 공구처럼 튀어나온 것은 이 맵에 없다.
부딪힘 검사에는 쓰지 않는다. 결과 설명은 docs/scene_scan.md."""
import json
import os
import sys

import cv2
import numpy as np

from gt_control.common import cloud_view

MM = 0.5                      # 편 사진의 한 픽셀(mm)
DOT = 3.0                     # 맵에 두는 점의 간격(mm)
AGREE = 20.0                  # 잰 깊이가 면과 이만큼 안에서 맞는 픽셀만 쓴다. 앞을 가린 그리퍼와 로봇이 빠진다
EDGE = 15.0                   # 판 가장자리에 더 두는 여유(mm)


def load(folder):
    with open(f"{folder}/views.json") as f:
        data = json.load(f)
    with open(f"{folder}/scene.json") as f:
        found = json.load(f)
    views = [(np.array(v["camera"]), cv2.imread(f"{folder}/{v['name']}.png"), cv2.imread(f"{folder}/{v['name']}_depth.png", -1))
             for v in data["views"]]
    return np.array(data["K"]), views, found


def flatten(P, K, views):
    """면 위의 점들(h x w x 3)이 사진들에서 보이는 색을 섞는다. (그림, 보인 곳)"""
    total, weight = np.zeros(P.shape), np.zeros(P.shape[:2])
    shots = []
    for T, bgr, depth in views:
        q = (P - T[:3, 3]) @ T[:3, :3]
        z = np.where(q[..., 2] > 100, q[..., 2], np.inf)
        u, v = ((q[..., k] / z * K[k, k] + K[k, 2]).astype(np.float32) for k in (0, 1))
        ok = np.isfinite(z) & (u > 5) & (u < 1274) & (v > 5) & (v < 700)
        ok &= np.abs(cv2.remap(depth.astype(np.float32), u, v, cv2.INTER_NEAREST) - np.where(np.isfinite(z), z, 0)) < AGREE
        if ok.mean() > 0.02:
            w = np.minimum(cv2.distanceTransform(cv2.erode(ok.astype(np.uint8), np.ones((9, 9))), cv2.DIST_L2, 5), 120)
            shots.append((cv2.remap(bgr, u, v, cv2.INTER_LINEAR).astype(float), w))
    level = np.median([np.median(im[w > 0]) for im, w in shots if (w > 0).any()])
    for im, w in shots:                                       # 사진마다 다른 밝기를 맞춘다
        if (w > 0).any():
            total += im * (level / np.median(im[w > 0])) * w[..., None]
            weight += w
    return np.clip(total / np.maximum(weight, 1e-6)[..., None], 0, 255).astype(np.uint8), weight > 0


def rack_frame(rack):
    """걸이판을 마주 본 좌표: (왼쪽 위 모서리, 오른쪽, 위, 가로, 세로)"""
    n = np.array(rack["normal"]) / np.linalg.norm(rack["normal"])
    right = np.cross([0, 0, 1.0], n)
    right /= np.linalg.norm(right)
    up, a = np.cross(n, right), np.array(rack["point"], float)
    low, high = np.array(rack["low"]), np.array(rack["high"])
    corner = a + right * ((high[0] + EDGE - a[0]) / right[0])
    corner = corner + up * ((high[2] + EDGE - corner[2]) / up[2])
    return corner, right, up, (high[0] - low[0]) / abs(right[0]) + 2 * EDGE, (high[2] - low[2]) / up[2] + 2 * EDGE


def find_holes(img, seen):
    """구멍 격자. (행, 열, 가로 mm, 세로 mm)의 목록과 간격. 왼쪽 위가 0행 0열이다."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    dark[~cv2.erode(seen.astype(np.uint8), np.ones((15, 15))).astype(bool)] = 0
    _, _, stat, mid = cv2.connectedComponentsWithStats((cv2.GaussianBlur(dark, (5, 5), 0) > 9).astype(np.uint8))
    good = [i for i in range(1, len(stat)) if 5 <= stat[i, 2] <= 18 and 5 <= stat[i, 3] <= 18 and stat[i, 4] > 0.55 * stat[i, 2] * stat[i, 3]]
    P = mid[good] * MM
    if len(P) < 30:
        return [], 0.0, 0.0, 0
    d = P[:, None] - P[None]
    near = d[(np.abs(d[..., 1]) < 3) & (d[..., 0] > 15) & (d[..., 0] < 40)]
    pitch = float(np.median(near[:, 0]))
    A = np.array([[pitch, 0], [0, pitch]])
    def fits(o):                                              # 가까운 구멍들이 이 점에서 시작한 격자와 맞는 수
        e = P[np.linalg.norm(P - o, axis=1) < 4.5 * pitch] - o
        return (np.linalg.norm(e - np.round(e / pitch) * pitch, axis=1) < 3).sum()
    o = P[np.argmax([fits(p) for p in P])]                    # 표시나 얼룩에서 시작하지 않게 한다
    for reach in (4, 8, 16, 40):                              # 가운데에서 넓혀 가며 격자를 맞춘다
        ij = np.round((P - o) @ np.linalg.inv(A))
        off = np.linalg.norm(P - o - ij @ A, axis=1)
        use = (np.abs(ij).max(1) <= reach) & (off < 4)
        M = np.linalg.lstsq(np.c_[ij[use], np.ones(use.sum())], P[use], rcond=None)[0]
        A, o = M[:2], M[2]
    ij = np.round((P - o) @ np.linalg.inv(A)).astype(int)
    use = np.linalg.norm(P - o - ij @ A, axis=1) < 3
    ij = ij[use]
    keep = [[v for v in range(ij[:, k].min(), ij[:, k].max() + 1) if (ij[:, k] == v).sum() >= 5] for k in (0, 1)]
    holes = [(r, c, *(o + np.array([i, j]) @ A)) for r, j in enumerate(keep[1]) for c, i in enumerate(keep[0])]
    error = np.linalg.norm(P[use] - o - ij @ A, axis=1)
    return holes, float(np.linalg.norm(A[0])), float(np.sqrt((error ** 2).mean())), int(use.sum())


def make(source, target):
    K, views, found = load(source)
    os.makedirs(target)
    rack, bench = found["rack"], found["bench"]["height"]

    corner, right, up, w, h = rack_frame(rack)
    v, u = np.mgrid[0:int(h / MM), 0:int(w / MM)] * MM
    P = corner + u[..., None] * right - v[..., None] * up
    front, seen = flatten(P, K, views)
    cv2.imwrite(f"{target}/rack.png", np.where(seen[..., None], front, 0))
    holes, pitch, error, count = find_holes(front, seen)
    where = [dict(row=r, col=c, xyz=np.round(corner + x * right - y * up, 1).tolist()) for r, c, x, y in holes]
    note = front.copy()
    for r, c, x, y in holes:
        at = (int(x / MM), int(y / MM))
        cv2.circle(note, at, 9, (0, 200, 0), 1, cv2.LINE_AA)
        for show, text, p in ((r == 0, c, (at[0] - 8, at[1] - 14)), (c == 0, r, (at[0] - 34, at[1] + 5))):
            if show:
                cv2.putText(note, str(text), p, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f"{target}/rack_holes.png", note)
    k = int(DOT / MM)
    points, colors = [P[::k, ::k][seen[::k, ::k]]], [front[::k, ::k][seen[::k, ::k]]]

    y, x = np.mgrid[330:-330:-DOT, -120:940:DOT]
    P = np.stack([x, y, np.full(x.shape, bench)], -1)
    top, seen = flatten(P, K, views)
    seen = cv2.morphologyEx(cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7))), cv2.MORPH_OPEN, np.ones((9, 9))) > 0
    points.append(P[seen])
    colors.append(top[seen])
    cv2.imwrite(f"{target}/bench.png", np.where(seen[..., None], top, 0))

    ledge = next((o for o in found["objects"] if o["low"][1] < -300 and o["high"][0] - o["low"][0] > 200), None)
    if ledge:                                                 # 책상과 걸이판 사이의 나무턱은 윗면만 둔다
        y, x = np.mgrid[ledge["high"][1]:rack["high"][1]:-DOT, ledge["low"][0]:ledge["high"][0]:DOT]
        P = np.stack([x, y, np.full(x.shape, ledge["high"][2])], -1)
        img, seen = flatten(P, K, views)
        points.append(P[seen])
        colors.append(img[seen])
    P, C = np.concatenate(points), np.concatenate(colors)
    cloud_view.save_ply(f"{target}/cloud.ply", P, C)
    out = dict(source=os.path.basename(os.path.abspath(source)), bench=found["bench"], rack=rack, objects=[ledge] if ledge else [],
               table_setting=found["table_setting"], holes=dict(pitch=round(pitch, 2), error=round(error, 2), seen=count, list=where))
    with open(f"{target}/scene.json", "w") as f:
        json.dump(out, f, indent=1)
    cloud_view.convert(target)
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    got = make(*map(os.path.expanduser, sys.argv[1:]))
    n = got["holes"]
    rows, cols = (max((t[k] + 1 for t in n["list"]), default=0) for k in ("row", "col"))
    sys.stdout.write(f"구멍 {rows}행 {cols}열, 간격 {n['pitch']}mm, 실제로 본 구멍 {n['seen']}개, 격자와의 차이 {n['error']}mm\n")
