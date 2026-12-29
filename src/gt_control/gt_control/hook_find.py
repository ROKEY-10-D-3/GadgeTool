#!/usr/bin/env python3
"""걸이판 스캔에서 후크가 꽂힌 자리를 찾아 hooks.json의 후크 목록과 비교한다. 로봇을 움직이지 않는다. 길이는 mm.

  python3 -m gt_control.hook_find 스캔폴더                      찾은 후크와 hooks.json을 비교해 보여 준다
  python3 -m gt_control.hook_find 스캔폴더 --picture 그림.png   찾은 자리를 그린 정면 그림
  python3 -m gt_control.hook_find 스캔폴더 --save               찾은 후크로 docs/scene/hooks.json의 "hooks"를 바꾼다
  python3 -m gt_control.hook_find 스캔폴더 --kind bent --save   종류를 모르는 후크는 휜 것으로 보고 바꾼다

스캔폴더는 scene_scan run이 남긴 폴더다. 정면으로 편 사진이 없으면 clean_map으로 '스캔폴더_clean'에 먼저 만든다.

깊이로는 찾지 못한다(2026-12-28 실제 스캔). 판에서 65~86cm 떨어져 정면으로 보면 5.5mm 막대가 깊이 잡음(±5mm)에 묻혀,
54mm 나온 후크가 30mm 아래로 찍히거나 아예 판과 같게 찍혔다. 그래서 정면으로 편 사진(rack.png)에서 찾는다.

  1. 구멍과 검은 표시(X, 선)는 점수에서 뺀다. 판의 밝기는 넓게 흐린 것으로 본다(조명 기울기).
  2. 옆으로 나란한 두 구멍마다, 그 가운데 둘레(반달판 자리)가 판 밝기와 얼마나 다른지 잰다. 판의 보통 칸으로 나눈 배수다.
  3. MARK배 넘는 자리를 후크로 본다. 이웃한 두 자리가 구멍 하나를 같이 쓰면 높은 쪽만 남긴다.
행과 열은 팀 규칙대로 0부터 센다(걸이판을 마주 봤을 때 왼쪽 위 구멍이 0행 0열).
휜 것과 곧은 것은 정면 사진으로 가리지 못한다. hooks.json에 같은 자리가 있으면 그 종류를 쓰고, 없으면 "확인 필요"로 둔다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from gt_control.clean_map import MM, rack_frame

SCENE = Path(__file__).resolve().parents[3] / "docs/scene"
HOLE = 4.5                    # 구멍으로 보고 빼는 반지름(mm)
DARK = 30                     # 판보다 이만큼 어두우면 검은 표시로 보고 뺀다. 후크 그늘은 이보다 옅다
AROUND = 3.0                  # 구멍과 검은 표시 둘레에서 더 빼는 폭(mm). 가장자리의 번진 회색이 남지 않게
BOARD = 30.0                  # 판의 밝기를 볼 범위(mm). 후크 반달판(31mm)보다 넓게 흐린다
SPOT = (-14.0, 14.0, -6.0, 20.0)   # 두 구멍 가운데에서 본 반달판 자리: 왼쪽, 오른쪽, 위, 아래(mm)
MARK = 6.8                    # 보통 칸의 이 배수를 넘으면 후크. 2026-12-28 스캔: 후크 8.6~13, 아닌 곳 5.1 이하


def name(row, cols):
    """사람에게 보여 줄 자리 이름"""
    return f"{row}행 {cols[0]}-{cols[1]}열"


def board_pixels(scene):
    """구멍 (행, 열) -> rack.png의 (x, y) 픽셀"""
    corner, right, up, _, _ = rack_frame(scene["rack"])
    px = {}
    for h in scene["holes"]["list"]:
        d = np.array(h["xyz"], float) - corner
        px[h["row"], h["col"]] = np.array([d @ right, -(d @ up)]) / MM
    return px


def scores(img, scene):
    """옆으로 나란한 두 구멍마다 반달판 자리의 점수. {(행, 왼쪽 열): 배수}. 판 가장자리와 사진에 없는 자리는 뺀다"""
    px = board_pixels(scene)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    seen = g > 0
    holes = np.zeros(g.shape, np.uint8)
    for p in px.values():
        cv2.circle(holes, tuple(int(v) for v in p), int(HOLE / MM), 255, -1)
    k = int(BOARD / MM) | 1
    board = cv2.medianBlur(cv2.inpaint(g, holes, 5, cv2.INPAINT_TELEA), k).astype(np.float32)
    g = g.astype(np.float32)
    dark = ((board - g) > DARK) & (holes == 0)
    a = int(2 * AROUND / MM) | 1
    cut = cv2.dilate(((holes > 0) | dark).astype(np.uint8), np.ones((a, a), np.uint8)) > 0
    diff = np.abs(g - board)
    diff[cut | ~seen] = np.nan
    rows, cols = max(r for r, _ in px), max(c for _, c in px)        # 마지막 번호. 0부터 센다
    left, right, top, bottom = (v / MM for v in SPOT)
    raw = {}
    for r in range(1, rows):                                 # 맨 위, 맨 아래 행은 판 가장자리와 나무턱이 섞인다
        for c in range(1, cols - 1):
            if (r, c) not in px or (r, c + 1) not in px:
                continue
            m = (px[r, c] + px[r, c + 1]) / 2
            win = diff[max(int(m[1] + top), 0):int(m[1] + bottom), max(int(m[0] + left), 0):int(m[0] + right)]
            if win.size and np.isfinite(win).mean() > 0.5:
                raw[r, c] = float(np.nanmean(win))
    if not raw:
        return {}
    usual = float(np.median(list(raw.values())))
    return {k: v / usual for k, v in raw.items()}


def pick(score):
    """점수에서 후크 자리 [(행, 왼쪽 열, 점수)]. 이웃한 두 자리가 구멍을 같이 쓰면 높은 쪽만"""
    found = []
    for (r, c), v in sorted(score.items(), key=lambda kv: -kv[1]):
        if v < MARK:
            break
        if any(rr == r and abs(cc - c) <= 1 for rr, cc, _ in found):
            continue
        found.append((r, c, v))
    return sorted(found)


def find_hooks(img, scene, known=()):
    """rack.png와 scene.json -> [{row, cols, type, score}]. 종류는 known(hooks.json의 후크)에서 가져온다"""
    kinds = {(h["row"], tuple(h["cols"])): h["type"] for h in known}
    return [{"row": r, "cols": [c, c + 1], "type": kinds.get((r, (c, c + 1)), "unknown"), "score": round(v, 1)}
            for r, c, v in pick(scores(img, scene))]


def compare(found, known):
    """(같은 자리, 새로 찾음, 못 찾음)"""
    key = lambda h: (h["row"], tuple(h["cols"]))
    a, b = {key(h) for h in found}, {key(h) for h in known}
    return sorted(a & b), sorted(a - b), sorted(b - a)


def dumps(data):
    """hooks.json을 지금 모양대로(후크와 공구 하나에 한 줄) 쓴다. "tools"는 옛 파일에만 있다"""
    rows = lambda items: ",\n".join(items)
    hooks = rows(f"  {json.dumps(h, ensure_ascii=False)}" for h in data["hooks"])
    tools = rows(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in data.get("tools", {}).items())
    tools = f',\n "tools": {{\n{tools}\n }}' if "tools" in data else ""
    rest = {k: v for k, v in data.items() if k not in ("hooks", "tools")}
    more = "".join(f',\n "{k}": {json.dumps(v, ensure_ascii=False)}' for k, v in rest.items())
    return f'{{\n "hooks": [\n{hooks}\n ]{tools}{more}\n}}\n'


def front(scan):
    """정면으로 편 사진이 있는 폴더. 스캔폴더 자체에 없으면 clean_map으로 만든다"""
    if os.path.exists(os.path.join(scan, "rack.png")):
        return scan
    target = scan.rstrip("/") + "_clean"
    if not os.path.exists(os.path.join(target, "rack.png")):
        from gt_control import clean_map
        print(f"걸이판을 정면으로 펴는 중: {target}")
        clean_map.make(scan, target)
    return target


def picture(img, scene, hooks, file):
    px, note = board_pixels(scene), img.copy()
    rows, cols = max(r for r, _ in px), max(c for _, c in px)
    for h in hooks:
        m = (px[h["row"], h["cols"][0]] + px[h["row"], h["cols"][1]]) / 2
        color = {"bent": (0, 0, 220), "straight": (0, 160, 0)}.get(h["type"], (255, 0, 200))
        cv2.circle(note, tuple(int(v) for v in m + [0, 8 / MM]), int(18 / MM), color, 3)
        label = f"{h['row']}:{h['cols'][0]}-{h['cols'][1]}"
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
        x = m[0] + 20 / MM
        if x + width >= note.shape[1]:
            x = m[0] - 20 / MM - width
        cv2.putText(note, label, (int(x), max(18, int(m[1] - 8 / MM))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    pad = 40                                                 # 판 둘레 흰 여백에 구멍 번호를 적는다
    plain, note = (cv2.copyMakeBorder(i, pad, 0, pad, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in (img, note))
    for (r, c), p in px.items():
        if r == 0:
            cv2.putText(note, str(c), (int(p[0]) + pad - 8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        if c == 0:
            cv2.putText(note, str(r), (5, int(p[1]) + pad + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    gap = np.full((note.shape[0], 20, 3), 255, np.uint8)
    cv2.imwrite(file, np.hstack([plain, gap, note]))         # 왼쪽은 그리지 않은 원본, 오른쪽은 찾은 후크와 번호


def main(argv=None):
    p = argparse.ArgumentParser(prog="hook_find", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scan", type=os.path.expanduser)
    p.add_argument("--hooks", default=str(SCENE / "hooks.json"), help="비교하고 --save로 바꿀 hooks.json")
    p.add_argument("--save", action="store_true", help="찾은 후크로 hooks.json의 hooks를 바꾼다")
    p.add_argument("--kind", choices=("bent", "straight"), help="종류를 모르는 후크를 이 종류로 본다. 후크를 한 종류만 쓸 때")
    p.add_argument("--picture", default="", help="왼쪽에 원본 정면, 오른쪽에 찾은 자리와 번호를 그린 그림을 저장할 파일")
    a = p.parse_args(argv)
    folder = front(a.scan)
    with open(os.path.join(folder, "scene.json")) as f:
        scene = json.load(f)
    img = cv2.imread(os.path.join(folder, "rack.png"))
    with open(a.hooks) as f:
        data = json.load(f)
    hooks = find_hooks(img, scene, data["hooks"])
    if a.kind:
        hooks = [{**h, "type": a.kind} if h["type"] == "unknown" else h for h in hooks]
    print(f"후크 {len(hooks)}개를 찾았습니다. 행과 열은 0부터 셉니다 (점수는 판의 보통 칸의 몇 배인지, {MARK}배 넘으면 후크).")
    for h in hooks:
        kind = {"bent": "휜 것", "straight": "곧은 것"}.get(h["type"], "종류 확인 필요")
        print(f"  {name(h['row'], h['cols'])}  {kind}  (점수 {h['score']})")
    same, new, missing = compare(hooks, data["hooks"])
    print(f"hooks.json과 비교: 같은 자리 {len(same)}, 새로 찾음 {len(new)}, 못 찾음 {len(missing)}")
    for r, cols in missing:
        print(f"  못 찾음: {name(r, cols)} (빠졌거나 공구에 가려졌을 수 있습니다)")
    if a.picture:
        picture(img, scene, hooks, a.picture)
        print(f"그림: {a.picture}")
    if a.save:
        unknown = [h for h in hooks if h["type"] == "unknown"]
        if unknown:
            where = ", ".join(name(h["row"], h["cols"]) for h in unknown)
            print(f"저장하지 않았습니다. 종류를 모르는 후크가 있습니다: {where}. hooks.json에 직접 적거나 종류를 알려 주세요.")
            return 1
        data["hooks"] = [{"row": h["row"], "cols": h["cols"], "type": h["type"]} for h in hooks]
        with open(a.hooks, "w") as f:
            f.write(dumps(data))
        print(f"{a.hooks}의 후크를 바꿨습니다. DB에 맞추려면: python3 -m gt_task.places sync")
    return 0


if __name__ == "__main__":
    sys.exit(main())
