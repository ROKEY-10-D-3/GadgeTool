"""걸이판 옆의 꽂이를 스캔에서 찾아 칸마다 입구 자리를 어림한다. 로봇을 움직이지 않는다. 길이는 mm, 로봇 베이스 좌표.

  python3 -m gt_control.holder.holder_find 스캔폴더                              후보와 그림(holder.png)만 만든다
  python3 -m gt_control.holder.holder_find 스캔폴더 --pick 1 --inner 60 70 --depth 95 --save    holders.json에 적는다

--inner는 자로 잰 칸 하나의 안쪽 치수(칸이 늘어선 방향, 그 직각 방향), --depth는 입구에서 바닥까지다.
깊이로 잰 자리는 몇 mm씩 틀릴 수 있어 checked를 false로 적는다. 손끝이나 가까운 사진으로 맞추기 전에는 넣는 데 쓰지 않는다.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.spatial import cKDTree

from gt_control.common import clean_map, scene_scan
from gt_control.rack import hook_find
from gt_control.rack.scene_parts import groups

log = get_logger("holder_find")

BESIDE = 300.0                # 걸이판 끝에서 옆으로 이만큼까지 본다
OVERLAP = 60.0                # 걸이판 앞으로 이만큼 걸쳐 있어도 찾는다. 가장 바깥 후크는 이보다 안쪽이다
FRONT = (-120.0, 250.0)       # 걸이판 면에서 뒤, 앞으로 보는 범위
SKIN = 25.0                   # 걸이판 끝에서 이만큼 안이면서 판 두께 근처인 점은 걸이판 모서리로 보고 뺀다
ABOVE = 25.0                  # 책상에서 이보다 높은 점만 본다
RIM = 12.0                    # 맨 위에서 이만큼 안의 점을 입구 테두리로 본다
SIZE = (40.0, 260.0)          # 꽂이로 볼 가로, 세로, 높이의 범위
LEAN = 35.0                   # 이보다 기운 면은 꽂이의 옆면으로 보지 않는다(도)


def dense(folder, keep):
    """사진마다 촘촘히 읽어 keep(점들)이 참인 점만 모은다."""
    data = json.loads((Path(folder) / "views.json").read_text())
    K, out = np.array(data["K"]), []
    for v in data["views"]:
        depth = cv2.imread(f"{folder}/{v['name']}_depth.png", -1)
        if depth is None:
            raise OSError(f"깊이 사진을 읽지 못했습니다: {folder}/{v['name']}_depth.png")
        P, _ = scene_scan.cloud(depth, K, np.array(v["camera"]), v["joints"], step=2)
        out.append(P[keep(P)])
    P = np.concatenate(out)
    return scene_scan.thin(P, P, 3.0)[0] if len(P) else P


def beside(rack, height):
    """걸이판 바로 옆이면서 책상보다 높은 점을 고르는 함수"""
    corner, right, up, w, _ = clean_map.rack_frame(rack)
    n, edge = np.cross(right, up), clean_map.EDGE

    def keep(P):
        x, d = (P - corner) @ right - edge, (P - corner) @ n
        wide = w - 2 * edge
        side = ((x < 0) & (x > -BESIDE)) | ((x > wide) & (x < wide + BESIDE))
        lap = (d > 25) & (((x >= 0) & (x < OVERLAP)) | ((x <= wide) & (x > wide - OVERLAP)))
        skin = (np.abs(d) < SKIN) & (x > -SKIN) & (x < wide + SKIN)       # 꽂이가 판에 바짝 붙어 있으면 한 덩어리로 묶인다
        return (side | lap) & ~skin & (d > FRONT[0]) & (d < FRONT[1]) & (P[:, 2] > height + ABOVE)
    return keep


def measure(P, slots=2):
    """꽂이 하나의 점들 -> 입구 가운데, 축, 바깥 치수, 칸 자리. 꽂이로 볼 수 없으면 None."""
    side = scene_scan.plane(P, lambda n: abs(n[2]) < np.sin(np.radians(LEAN)), near=4)
    axis = np.array([0, 0, 1.0])
    if side is not None:                                      # 넓은 옆면을 따라 위로 가는 방향이 꽂이의 축이다
        axis = axis - side[0] * side[0][2]
        axis /= np.linalg.norm(axis)
    a = np.cross(axis, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    Q = P @ np.array([a, b, axis]).T
    count, edges = np.histogram(Q[:, 2], np.arange(Q[:, 2].min(), Q[:, 2].max() + 8, 4))
    upper = len(count) // 3
    top = edges[upper + np.flatnonzero(count[upper:] > .4 * count[upper:].max())[-1] + 1]      # 테두리 위로 몇 점 튄 것은 높이로 치지 않는다
    rim = Q[np.abs(Q[:, 2] - top + RIM / 2) < RIM / 2 + 2, :2]
    if len(rim):
        near = cKDTree(rim).query_ball_point(rim, 9, return_length=True)
        rim = rim[near > .35 * np.median(near)]
    if len(rim) < 20:
        return None
    mid, size, angle = cv2.minAreaRect(rim.astype(np.float32))
    if size[0] < size[1]:
        size, angle = size[::-1], angle + 90
    if not (SIZE[0] < size[1] and size[0] < SIZE[1]):
        return None
    t = np.radians(angle)
    along = a * np.cos(t) + b * np.sin(t)                     # 칸이 늘어선 방향. 긴 쪽으로 본다
    along = -along if along[0] > 0 else along                 # 걸이판을 마주 보면 왼쪽이 +x라, 왼쪽 칸부터 1번이 된다
    center = np.array([a, b, axis]).T @ [*mid, top]
    at = [(k + .5) / slots - .5 for k in range(slots)]
    return dict(rim=center, axis=axis, along=along, size=np.array(size), lean=float(np.degrees(np.arccos(axis[2]))),
                points=len(P), slots=[center + along * size[0] * f for f in at])


def find(folder, slots=2, scene=hook_find.SCENE):
    """[꽂이 후보]. 점이 많은 것부터."""
    scan = json.loads((Path(folder) / "scene.json").read_text())
    known = json.loads((Path(scene) / "scene.json").read_text())["rack"]
    rack = scan.get("rack")
    if rack is None:
        log.warning("이 스캔에서 걸이판을 찾지 못해 저장된 맵의 자리를 씁니다.")
        rack = known
    else:
        n = np.array(known["normal"]) / np.linalg.norm(known["normal"])
        off = float((np.array(rack["point"]) - known["point"]) @ n)
        turn = float(np.degrees(np.arccos(np.clip(np.dot(rack["normal"], n) / np.linalg.norm(rack["normal"]), -1, 1))))
        if abs(off) > 8 or turn > 1.5:
            log.warning(f"걸이판이 저장된 맵과 {off:.0f}mm, {turn:.1f}도 다릅니다. 걸이판을 옮겼으면 맵부터 다시 만드세요.")
    height = scan["bench"]["height"]
    P, out = dense(folder, beside(rack, height)), []
    for g in groups(P, 12):
        if len(g) < 200:
            break
        found = measure(P[g], slots)
        if found is not None and SIZE[0] < found["rim"][2] - height:
            found["height"] = float(found["rim"][2] - height)
            out.append(found)
    return out


def picture(folder, found, file):
    """후보마다 입구가 잘 보이는 사진 한 장에 테두리와 칸 가운데를 그린다."""
    data = json.loads((Path(folder) / "views.json").read_text())
    K, rows = np.array(data["K"]), []
    for k, h in enumerate(found, 1):
        best = None
        cross = np.cross(h["axis"], h["along"])
        l, s = h["size"] / 2
        box = [h["rim"] + h["along"] * l * i + cross * s * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for v in data["views"]:
            T = np.array(v["camera"])
            q = (np.array([*box, *h["slots"]]) - T[:3, 3]) @ T[:3, :3]
            if q[:, 2].min() < 100:
                continue
            px = q[:, :2] / q[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]
            if (px < 20).any() or (px > [1260, 700]).any():
                continue
            look = -float(T[:3, 2] @ h["axis"])               # 위에서 내려다볼수록 입구가 잘 보인다
            if best is None or look > best[0]:
                best = look, v["name"], T, px
        if best is None:
            log.warning(f"후보 {k}의 입구가 한 화면에 다 들어온 사진이 없습니다.")
            continue
        _, name, T, px = best
        img = cv2.imread(f"{folder}/{name}.png")
        cv2.polylines(img, [px[:4].astype(int)], True, (0, 220, 255), 2)
        x, y = np.clip(px.mean(0).astype(int), [240, 240], [1040, 480])
        img, at = img[y - 240:y + 240, x - 240:x + 240].copy(), px[4:] - [x - 240, y - 240]
        turns = scene_scan.upright(T)
        img = np.rot90(img, -turns).copy()
        for i, (u, v) in enumerate(at, 1):
            for _ in range(turns):
                u, v = 479 - v, u
            cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, str(i), (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
        cv2.putText(img, f"#{k}  photo {name}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
        rows.append(img)
    if rows and not cv2.imwrite(str(file), np.hstack(rows)):
        raise OSError(file)
    return bool(rows)


def record(h, source, inner=None, depth=None):
    """holders.json에 적을 꽂이 하나"""
    def r(v, n=1):
        return np.round(v, n).tolist()
    return dict(source=source, checked=False, rim=r(h["rim"]), axis=r(h["axis"], 4), along=r(h["along"], 4), outer=r(h["size"]),
                slots=[dict(id=i, center=r(c), inner=inner, depth=depth) for i, c in enumerate(h["slots"], 1)])


def save(file, entry):
    file = Path(file)
    if file.exists():
        shutil.copy2(file, f"{file}.{time.strftime('%Y%m%d_%H%M%S')}.bak")
    tmp = Path(f"{file}.tmp")
    tmp.write_text(json.dumps(dict(holders=[entry]), ensure_ascii=False, indent=1) + "\n")
    os.replace(tmp, file)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=lambda t: Path(t).expanduser())
    p.add_argument("--slots", type=int, default=2, help="칸 수")
    p.add_argument("--pick", type=int, help="후보 번호")
    p.add_argument("--inner", type=float, nargs=2)
    p.add_argument("--depth", type=float)
    p.add_argument("--scene", default=hook_find.SCENE)
    p.add_argument("--picture", help="그림 파일. 생략하면 스캔폴더/holder.png")
    p.add_argument("--save", action="store_true")
    a = p.parse_args(argv)
    if a.slots < 1:
        p.error("--slots는 1 이상이어야 합니다.")
    found = find(a.folder, a.slots, a.scene)
    if not found:
        raise SystemExit("걸이판 옆에서 꽂이로 볼 만한 것을 찾지 못했습니다. 스캔폴더의 scene.png에서 꽂이가 찍혔는지 보세요.")
    for k, h in enumerate(found, 1):
        x, y, z = h["rim"]
        log.info(f"후보 {k}: 입구 가운데 ({x:.0f}, {y:.0f}, {z:.0f}), 책상에서 {h['height']:.0f}, "
                 f"바깥 {h['size'][0]:.0f} x {h['size'][1]:.0f}, 기울기 {h['lean']:.1f}도, 점 {h['points']}개")
        for i, c in enumerate(h["slots"], 1):
            log.info(f"  {i}번 칸 ({c[0]:.0f}, {c[1]:.0f}, {c[2]:.0f})")
    file = a.picture or a.folder / "holder.png"
    if picture(a.folder, found, file):
        log.info(f"그림: {file}")
    if not a.save:
        return
    if a.pick is None or not 1 <= a.pick <= len(found):
        raise SystemExit("그림을 보고 --pick으로 후보 번호를 고르세요. 저장하지 않았습니다.")
    save(Path(a.scene) / "holders.json", record(found[a.pick - 1], a.folder.resolve().name, a.inner, a.depth))
    log.info(f"저장함: {Path(a.scene) / 'holders.json'} (checked: false, 입구 확인 전)")


if __name__ == "__main__":
    main()
