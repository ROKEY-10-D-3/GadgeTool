"""작업장 스캔 폴더에서 걸이판에 걸린 공구를 찾아 후크에 맞춘다. 로봇도 카메라도 쓰지 않는다(docs/places.md).

  python3 -m gt_vision.rack_scan 스캔폴더 결과폴더    YOLO로 사진마다 공구를 찾아 tools.json에 남긴다. 모델이 있는 컨테이너에서 돌린다

후크에 맞추는 계산은 judge가 한다. 사진의 윤곽에 깊이와 카메라 위치를 곱해 걸이판 좌표(가로, 위, 튀어나온 거리)로 바꾼다."""
import json
import os
import re
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

SURE, WEAK = 0.5, 0.2         # rack.py와 같은 기준
NEAR, FAR = 280.0, 1300.0     # 믿을 수 있는 깊이(mm)
OUT = (-15.0, 110.0)          # 걸이판 면에서 이 사이에 있어야 걸린 것이다
REACH = 25.0                  # 막대에서 이 안에 공구가 있으면 그 후크에 걸린 것이다
VIEWS, SHARE = 2, 0.6         # 이만큼의 사진에서, 후크를 본 사진 가운데 이 비율에서 같은 답이 나와야 한다
BELOW, HALF = (-105.0, -20.0), 22.0      # 후크 아래에서 비었는지 볼 곳
STICKS, DIFF = 18.0, 22.0     # 이만큼 튀어나오거나, 판과 밝기가 이만큼 다르면 무언가 있다
DIRTY, SEEN = 0.06, 0.6       # 그런 칸이 이 비율보다 많으면 비지 않았다. 칸의 이만큼은 보여야 판단한다


NOT_TOOLS = ("nut_plate", "bolt")  # 최신 모델은 너트 플레이트와 볼트도 알아본다. 공구가 아니라서 뺀다


def find(folder, target, model="tools12_s17.pt"):
    from ultralytics import YOLO
    net, out = YOLO(model), {}
    with open(os.path.join(folder, "views.json")) as f:
        names = [v["name"] for v in json.load(f)["views"]]
    for name in names:
        r = net.predict(cv2.imread(os.path.join(folder, name + ".png")), conf=WEAK, classes=[i for i, n in net.names.items() if n not in NOT_TOOLS], imgsz=640, retina_masks=True, verbose=False)[0]
        rows = zip(r.boxes.cls, r.boxes.conf, r.masks.xy) if r.masks is not None else ()
        out[name] = [{"name": net.names[int(c)], "conf": round(float(s), 3), "outline": np.round(m).astype(int).tolist()} for c, s, m in rows if len(m) > 2]
    os.makedirs(target, exist_ok=True)
    with open(os.path.join(target, "tools.json"), "w") as f:
        json.dump(out, f)


def on_board(depth, mask, K, T, origin, axes):
    """윤곽 안의 점들을 걸이판 좌표(가로, 위, 튀어나온 거리)로"""
    v, u = np.nonzero(mask)
    z = depth[v, u].astype(float)
    ok = (z > NEAR) & (z < FAR)
    u, v, z = u[ok], v[ok], z[ok]
    P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ T[:3, :3].T + T[:3, 3]
    return (P - origin) @ axes.T


def holding(P, hooks):
    """공구의 점들이 걸린 후크들. hooks는 {이름: 걸이판 좌표}. 후크보다 아래로 늘어져 있어야 한다."""
    P = P[(P[:, 2] > OUT[0]) & (P[:, 2] < OUT[1])]
    if len(P) < 30:
        return None
    out = []
    for name, h in hooks.items():
        close = np.hypot(P[:, 0] - h[0], P[:, 1] - h[1]) < REACH
        if close.sum() >= 10 and np.median(P[:, 1]) < h[1] - 10:
            out.append(name)
    return out


def patch(image, depth, K, T, origin, axes, hook, holes):
    """후크 아래가 (비었는지, 보인 비율). 구멍 자리는 빼고, 깊이로 튀어나온 것과 밝기로 다른 것을 함께 본다."""
    x, y = np.meshgrid(np.arange(-HALF, HALF + 1, 4), np.arange(*BELOW, 4))
    G = np.stack([x.ravel() + hook[0], y.ravel() + hook[1], np.zeros(x.size)], 1)
    G = G[(np.linalg.norm(G[:, None, :2] - holes[None, :, :2], axis=2) > 9).all(1)]
    C = (G @ axes + origin - T[:3, 3]) @ T[:3, :3]
    uv = np.round(C[:, :2] / C[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).astype(int)
    h, w = depth.shape
    see = (C[:, 2] > NEAR) & (uv >= 0).all(1) & (uv[:, 0] < w) & (uv[:, 1] < h)
    if see.mean() < SEEN:
        return None, float(see.mean())
    u, v = uv[see].T
    z, want = depth[v, u].astype(float), C[see, 2]
    known = (z > NEAR) & (z < FAR)
    if known.mean() < SEEN:
        return None, float(known.mean())
    facing = max(abs((axes[2] @ T[:3, 2])), 0.2)
    sticks = known & ((want - z) * facing > STICKS)
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)[v, u].astype(float)
    paint = np.abs(gray - np.median(gray)) > DIFF
    dark = np.median(gray) < 90                              # 흰 판이 통째로 가려졌다
    return bool(not dark and (sticks | paint).mean() < DIRTY), float(known.mean())


def taken_at(folder, files):
    """찍은 시각. 복사하면 파일 시각이 바뀌므로 폴더 이름(scene_월일_시분초)을 먼저 믿는다."""
    last = max(os.path.getmtime(f) for f in files)
    name = re.fullmatch(r"scene_(\d{4})_(\d{6})", os.path.basename(os.path.normpath(folder)))
    if not name:
        return last
    year = time.localtime(last).tm_year
    at = time.mktime(time.strptime(f"{year}{name[1]}{name[2]}", "%Y%m%d%H%M%S"))
    return at if at <= last else last


def judge(folder, board, found=None):
    """{"at", "tools": {공구: [후크]}, "hooks": {후크: 상태}, "notes"}. board는 gt_task.places.Board"""
    with open(os.path.join(folder, "views.json")) as f:
        data = json.load(f)
    if found is None:
        path = os.path.join(folder, "tools.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path}이 없습니다. 먼저 bin/rack-scan으로 공구를 찾으세요.")
        with open(path) as f:
            found = json.load(f)
    K, rack = np.array(data["K"]), board.rack
    axes, origin = np.stack([rack.r, rack.u, rack.n]), rack.hooks[0][1]
    hooks = {i: axes @ (h["shape"][1] - origin) for i, h in board.hooks.items()}
    holes = (np.array([h for h in board.holes]) - origin) @ axes.T
    votes, totals = defaultdict(lambda: defaultdict(int)), defaultdict(int)
    empty, detected, notes = defaultdict(list), set(), []
    for view in data["views"]:
        file = os.path.join(folder, view["name"])
        image, depth, T = cv2.imread(file + ".png"), cv2.imread(file + "_depth.png", -1), np.array(view["camera"])
        candidates = defaultdict(set)
        for d in found.get(view["name"], []):
            mask = np.zeros(depth.shape, np.uint8)
            cv2.fillPoly(mask, [np.int32(d["outline"])], 1)
            held = holding(on_board(depth, mask, K, T, origin, axes), hooks)
            if held is None:
                continue
            detected.update(held)
            if d["conf"] >= SURE:
                candidates[d["name"]].add(tuple(sorted(held, key=board.order.index)))
        for tool, choices in candidates.items():
            totals[tool] += 1
            if len(choices) == 1:
                votes[tool][choices.pop()] += 1
            else:
                notes.append(f"{tool}: {view['name']}에서 자리가 갈려 표를 주지 않았습니다")
        for i, h in hooks.items():
            answer, _ = patch(image, depth, K, T, origin, axes, h, holes)
            if answer is not None:
                empty[i].append(answer)
    tools, used = {}, {}
    for tool, count in sorted(votes.items(), key=lambda v: -max(v[1].values())):
        held, n = max(count.items(), key=lambda c: c[1])
        if n < VIEWS or n < SHARE * totals[tool]:
            notes.append(f"{tool}: 같은 자리를 가리킨 사진이 부족합니다 {dict(count)}")
        elif not held:
            notes.append(f"{tool}: 걸이판에 보이지만 등록한 후크가 아닙니다")
        elif set(held) & set(used):
            notes.append(f"{tool}: {used[next(iter(set(held) & set(used)))]}과 같은 후크에 겹쳐 보여 정하지 않았습니다")
        else:
            tools[tool] = list(held)
            used.update({i: tool for i in held})
    states = {}
    for i in hooks:
        seen = empty[i]
        states[i] = "있음" if i in used else "확인 못 함"
        if i not in used and i not in detected and len(seen) >= VIEWS and np.mean(seen) >= SHARE:
            states[i] = "비어 있음"
        notes.append(f"{i}: 본 사진 {len(seen)}장, 비어 보인 사진 {sum(seen)}장")
    at = taken_at(folder, [os.path.join(folder, v["name"] + ".png") for v in data["views"]])
    return {"at": at, "tools": tools, "hooks": states, "notes": notes}


if __name__ == "__main__":
    find(*sys.argv[1:4])
