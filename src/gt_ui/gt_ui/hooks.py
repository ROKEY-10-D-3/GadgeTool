"""등록해 둔 후크(docs/scene/hooks.json)의 로봇 좌표와 모양. 길이는 mm.

  python3 -m gt_ui.hooks        후크마다 막대가 시작하는 곳, 꺾이는 곳, 끝의 좌표를 적는다

맵의 구멍 좌표로 계산한 값이다. 실제 후크에 손끝을 맞춰 보기 전에는 로봇을 움직이는 데 쓰지 않는다."""
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from gt_control.rack import hang
from gt_ui.voice import TOOLS

FOLDER = Path(__file__).resolve().parents[3] / "docs/scene"
NAMES = {"bent": "휜 후크", "straight": "곧은 후크"}
# 2026-12-28에 자를 대고 찍은 사진 6장에서 읽었다(오차 1mm쯤). 막대의 길이는 반달판 앞면에서 잰다
PLATE = 4.0                   # 반달판 두께. 막대는 걸이판에서 이만큼 떠서 시작한다
WIDE, ABOVE, BELOW = 31.0, 6.0, 15.5     # 반달판의 폭(어림값), 막대 가운데에서 위 끝과 아래 끝까지
RIB, RIB_DOWN = 2.0, 13.0     # 막대 밑 받침살이 튀어나온 높이, 막대 가운데에서 아래로 뻗은 길이
THICK, BEND, REACH, RISE = 5.5, 39.5, 49.1, 9.6    # 끝은 45도로 꺾인다(2026-12-28 옆 사진으로 재고 정함). 꺾인 부분 13.6mm
CUT = BEND                    # 곧은 후크는 휜 것을 꺾이기 전에서 자른 것이다. 자른 길이를 재면 고친다


class Hook(NamedTuple):
    kind: str                 # bent, straight
    row: int
    cols: tuple
    base: np.ndarray          # 걸이판 면에서 두 구멍의 가운데
    bend: np.ndarray
    tip: np.ndarray           # 막대 끝(둥근 끝의 바깥)
    out: np.ndarray           # 판에서 로봇 쪽으로
    up: np.ndarray            # 판을 따라 위로


def axes(rack):
    out = np.array(rack["normal"], float)
    out /= np.linalg.norm(out)
    up = np.array([0, 0, 1.0]) - out[2] * out
    return out, up / np.linalg.norm(up)


def read(folder=None):
    """([Hook], 공구 치수). 치수가 없으면 빈 dict. 잘못 적었으면 이유를 담은 ValueError"""
    folder = Path(folder or FOLDER)
    data = json.loads((folder / "hooks.json").read_text())
    scene = json.loads((folder / "scene.json").read_text())
    holes = {(h["row"], h["col"]): np.array(h["xyz"], float) for h in scene["holes"]["list"]}
    out, up = axes(scene["rack"])
    hooks, used = [], set()
    for item in data["hooks"]:
        kind, row, cols = item["type"], item["row"], tuple(item["cols"])
        where = f"{row}행 {'-'.join(map(str, cols))}열"
        if kind not in NAMES:
            raise ValueError(f"{where}: 모르는 종류 {kind}")
        if len(cols) != 2 or cols[1] - cols[0] != 1:
            raise ValueError(f"{where}: 다리는 옆으로 나란한 두 구멍에 꽂힙니다")
        if any((row, c) not in holes for c in cols):
            raise ValueError(f"{where}: 판에 없는 구멍입니다")
        if any((row, c) in used for c in cols):
            raise ValueError(f"{where}: 다른 후크와 구멍이 겹칩니다")
        used.update((row, c) for c in cols)
        base = (holes[row, cols[0]] + holes[row, cols[1]]) / 2
        bend = base + out * (PLATE + BEND)
        tip = base + out * (PLATE + REACH) + up * RISE if kind == "bent" else base + out * (PLATE + CUT)
        hooks.append(Hook(kind, row, cols, base, bend if kind == "bent" else tip, tip, out, up))
    return hooks, hang.sizes(folder)[0]


def balls(hooks):
    """3D 화면에 그릴 공들. 모양은 space3d.balls와 같고 종류는 2=휜 막대 3=곧은 막대 4=반달판과 받침살이다."""
    rows = []
    for h in hooks:
        side, r = np.cross(h.up, h.out), THICK / 2
        way = (h.tip - h.bend) / max(np.linalg.norm(h.tip - h.bend), 1e-9)
        end = h.tip - way * r if h.kind == "bent" else h.tip
        for a, b in ((h.base + h.out * PLATE, h.bend), (h.bend, end)):
            for t in np.linspace(0, 1, int(np.linalg.norm(b - a) / 1.5) + 1):
                rows.append((*(a + (b - a) * t), r, 2 if h.kind == "bent" else 3))
        half = PLATE / 2
        for v in np.arange(-BELOW + half, ABOVE - half + 0.1, 1.5):                     # 위는 곧고 아래는 둥글다
            wide = WIDE / 2 * np.sqrt(max(0.0, 1 - (min(v, 0) / BELOW) ** 2)) - half
            for u in np.arange(-wide, wide + 0.1, 1.5):
                rows.append((*(h.base + side * u + h.up * v + h.out * half), half, 4))
        for v in np.arange(r, RIB_DOWN, 1.0):
            rows.append((*(h.base + h.out * PLATE - h.up * v), RIB, 4))
    return (np.array(rows, float).reshape(-1, 5) * (0.001, 0.001, 0.001, 0.001, 1)).astype("<f4").tobytes()


def labels(hooks, tools):
    """이름표 [{text, at: m}]. 한 칸 건너 나란한 휜 후크 둘은 머리를 얹는 공구의 자리다."""
    head = next((TOOLS[t] for t, how in tools.items() if how.get("way") == "head" and t in TOOLS), "")
    left, out = sorted(hooks, key=lambda h: (h.row, h.cols)), []
    while left:
        group = [left.pop(0)]
        if head and left and left[0].kind == group[0].kind == "bent" and left[0].row == group[0].row and left[0].cols[0] - group[0].cols[0] == 2:
            group.append(left.pop(0))
        at = np.mean([h.tip for h in group], axis=0) / 1000
        out.append({"text": f"{head} 자리" if len(group) == 2 else NAMES[group[0].kind], "at": at.round(4).tolist()})
    return out


def numbered(hooks, shelf):
    """걸이판 DB의 번호와 자리를 쓴 이름표. shelf는 Shelf.now"""
    table, groups = {(h["row"], *h["cols"]): h for h in shelf["hooks"]}, {}
    for h in hooks:
        item = table.get((h.row, *h.cols))
        if item:                                             # 한 공구가 쓰는 후크 두 개는 이름표 하나로 묶는다
            home = next((t for t, ids in shelf["homes"].items() if item["id"] in ids), "")
            groups.setdefault(home or item["id"], []).append((item["no"], h.tip, TOOLS.get(home, "")))
    return [{"text": f"{', '.join(str(g[0]) for g in sorted(group, key=lambda g: g[0]))}번" + (f" {group[0][2]} 자리" if group[0][2] else ""),
             "at": (np.mean([g[1] for g in group], axis=0) / 1000).round(4).tolist()} for group in groups.values()]


def main():
    for h in read()[0]:
        sys.stdout.write(f"{NAMES[h.kind]} {h.row}행 {h.cols[0]}-{h.cols[1]}열\n")
        for name, p in (("시작", h.base), ("꺾임", h.bend), ("끝  ", h.tip)):
            sys.stdout.write(f"  {name} {np.round(p, 1).tolist()}\n")


if __name__ == "__main__":
    main()
