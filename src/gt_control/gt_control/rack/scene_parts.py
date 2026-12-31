"""저장한 스캔의 점을 나눠 본다. 부딪힘 검사에는 원래 스캔을 쓴다.

  python3 -m gt_control.rack.scene_parts 스캔폴더 [--scene docs/scene] [--out 새폴더]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from gt_control.common import clean_map, scene_scan
from gt_control.rack import hang, hook_find

COLORS = dict(table=(153, 142, 130), mat=(210, 195, 72), rack=(190, 115, 65),
              hook=(40, 220, 255), tool=(95, 225, 85), stand=(75, 150, 245), object=(145, 80, 235))


def groups(P, gap=16):
    """서로 gap mm 안에서 이어지는 점들의 번호. 혼자 떨어진 점도 남긴다."""
    if not len(P):
        return []
    pairs = cKDTree(P).query_pairs(gap, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(len(P), len(P)))
    _, at = connected_components(graph, directed=False)
    return sorted(np.split(at.argsort(), np.cumsum(np.bincount(at))[:-1]), key=len, reverse=True)


def layers(P, height):
    """가장 넓은 면이 흰 판일 수도 있어 위아래로 한 층 더 찾는다."""
    flat = scene_scan.plane(P[abs(P[:, 2] - height) < 35], lambda n: n[2] > .98, near=3)
    d = (P - flat[1]) @ flat[0] if flat else P[:, 2] - height
    for sign in (-1, 1):
        z = sign * d
        other = z[(z >= 6) & (z <= 25)]
        if len(other) < 100:
            continue
        thick = np.median(other)
        low, high = sorted([0, sign * thick])
        if len(np.unique(np.floor(P[abs(d - low) < 3, :2] / 20), axis=0)) < 100:
            continue
        # 2cm 칸의 높이로 판의 테두리를 찾는다. 듬성듬성 찍힌 잡음이 옆 칸을 잇지 않게 한다.
        cell = np.floor((P[:, :2] - P[:, :2].min(0)) / 20).astype(int).T
        top = abs(d - high) < min(5, thick / 2)
        count = np.zeros(cell.max(1) + 1, np.int32)
        np.add.at(count, tuple(cell[:, top]), 1)
        dense = cv2.morphologyEx((count >= 2).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dense)
        for k in np.argsort(-stats[:, 4]):
            if k and stats[k, 4] >= 100 and min(stats[k, 2:4]) >= 8:
                return d - low, top & (labels[tuple(cell)] == k), thick
    return d, np.zeros(len(P), bool), 0


def fringe(P, uv, d, core, free, gap=20):
    """면에 이웃한 점만 붙인다. 15mm를 넘는 돌출부의 밑동은 남긴다."""
    i = np.flatnonzero(free & (abs(d) <= 15))
    if not len(i) or not core.any():
        return i[:0]
    i = i[cKDTree(uv[core]).query(uv[i])[0] <= np.broadcast_to(gap, d.shape)[i]]
    # 같은 자리에 높이가 다른 점이 겹치면 두께가 있을 수 있다.
    a, b = cKDTree(uv[i]).query_pairs(4, output_type="ndarray").T
    thick = abs(d[i[a]] - d[i[b]]) >= 6
    raised = free & (d > 15) & (d <= 31)
    thin = cKDTree(P[raised]).query(P[i])[0] > 16
    thin[a[thick]] = thin[b[thick]] = False
    return i[thin]


def flat_objects(uv, d, core, area, near=None):
    """가까운 면의 휨을 빼고, 양옆보다 한 단 높고 폭이 있는 덩어리를 찾는다."""
    core = core & (abs(d) < 5)
    base = uv[core]
    i = np.flatnonzero(area & (d >= 3) & (d <= 18))
    if len(base) < 32 or not len(i):
        return
    dist, at = cKDTree(base).query(uv[i], k=32)
    rise = d[i] - np.median(d[core][at], axis=1)
    keep = (dist[:, 0] <= 35) & (rise >= 5) & (rise <= 15)
    i, rise = i[keep], rise[keep]
    high = cKDTree(uv[area & (d > 18) & (d <= 35)])
    for g in groups(uv[i], 12):
        if len(g) < 20:
            break
        j = i[g]
        # 두 스캔에서 24mm 칸 높이 중앙값의 편차는 99%가 6.3mm 이내였다.
        mm = np.median(rise[g])
        if mm < 6.5 or np.percentile(abs(rise[g] - mm), 80) > 2.5:
            continue
        if high.query(uv[j])[0].min() < 12:
            continue  # 높은 물건의 밑동
        center, size, angle = cv2.minAreaRect(uv[j].astype(np.float32))
        length, width = sorted(size, reverse=True)
        # 후크 둘레 22mm를 뺀 공구는 보이는 길이가 짧다.
        min_length = 50 if near is not None and near[j].min() < 32 else 60
        if length < min_length or width < 10 or width > 75:
            continue
        cells = np.unique(np.floor(uv[j] / 8), axis=0)
        if len(cells) < max(18, .35 * length * width / 64):
            continue
        # 여러 시점에서 겹친 점 중 일부만 튀는 곳은 빼되, 바닥과 반씩 찍혀도 남긴다.
        nearby = cKDTree(uv[j]).query(uv[(d >= -5) & (d <= 18)], distance_upper_bound=6)[0]
        if len(j) < .4 * np.isfinite(nearby).sum():
            continue
        # 긴 변 양쪽에 원래 면이 계속 보여야 한다. 들뜬 판 끝은 한쪽이 빈다.
        a = np.deg2rad(angle + (90 if size[0] < size[1] else 0))
        x, y = ((base - center) @ [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
        for sign in (-1, 1):
            side = (abs(x) <= length / 2) & (sign * y > width / 2) & (sign * y < width / 2 + 30)
            if len(np.unique(np.floor(x[side] / 16))) < .7 * length / 16:
                break
        else:
            yield j, mm


def hooks(folder, scene, known):
    """정면 사진에서 더 찾은 자리도 쓴다. 원본 폴더에는 사진을 만들지 않는다."""
    img, views = None, []
    if (folder / "rack.png").exists():
        img = cv2.imread(str(folder / "rack.png"))
    elif (folder / "views.json").exists():
        K, views, _ = clean_map.load(folder)
        views = [v for v in views if v[1] is not None and v[2] is not None]
    if views:
        corner, right, up, w, h = clean_map.rack_frame(scene["rack"])
        v, u = np.mgrid[:int(h / clean_map.MM), :int(w / clean_map.MM)] * clean_map.MM
        img, seen = clean_map.flatten(corner + u[..., None] * right - v[..., None] * up, K, views)
        img[~seen] = 0
    found = hook_find.find_hooks(img, scene, known) if img is not None else []
    same, new, missing = hook_find.compare(found, known)
    holes = {(h["row"], h["col"]): h["xyz"] for h in scene["holes"]["list"]}
    for row, cols in sorted(same + new + missing):
        key = row, cols
        why = "hook_find" if key in new else "hooks.json" if key in missing else "hooks.json과 hook_find"
        kind = next((h["type"] for h in known if (h["row"], tuple(h["cols"])) == key), "unknown")
        center = np.mean([holes[row, c] for c in cols], 0)
        yield hook_find.name(row, cols), center, kind, why


def tool_name(Q, tools):
    """정면 폭과 길이, 두께가 한 공구에만 맞을 때."""
    size = np.ptp(Q, axis=0)
    names = []
    for name, tool in tools.items():
        p, r = hang.solid(tool)
        expected = np.ptp(p, axis=0) + 2 * r
        if tool["way"] == "head":
            expected[0] = tool["left"] + tool["right"]
        if np.all(abs(size - expected) <= [9, 18, 6]):
            names.append(name)
    return names[0] if len(names) == 1 else ""


def classify(P, height, rack, sticks, tools):
    """베이스 좌표 점(mm), 책상 높이, 걸이판, 후크 목록, 공구 치수 -> 목록과 점마다 붙인 번호."""
    P = np.asarray(P, dtype=np.float32)
    parts, part = [], np.zeros(len(P), np.uint16)

    def add(kind, i, why, name="", sure=False, shape=None):
        Q = P[i]
        if shape is not None:
            Q = np.vstack([Q, shape])
        if not len(Q):
            return
        k = len(parts) + 1
        part[i] = k
        parts.append(dict(id=k, kind=kind, name=name, low=Q.min(0).tolist(), high=Q.max(0).tolist(),
                          points=len(P[i]), why=why, sure=sure))

    # clean_map에서 위에서 본 사진을 펴는 책상 범위
    X, Y, _ = P.T
    desk = (X >= -120) & (X <= 940) & (abs(Y) <= 330)
    z, mat, thick = layers(P, height)
    mat &= desk
    table = desk & (abs(z) <= 6) & ~mat
    if mat.any():
        for i, mm in flat_objects(P[:, :2], z - thick, mat, desk):
            add("object", i, f"깔판 면에서 약 {mm:.1f}mm 솟은 납작한 물건")
            mat[i] = False
    # 깔판 테두리 칸에 함께 들어간 낮은 공구도 책상에서 먼저 찾는다.
    area = desk & (part == 0) & (~mat | (z < thick - 2))
    for i, mm in flat_objects(P[:, :2], z, table, area):
        add("object", i, f"책상 면에서 약 {mm:.1f}mm 솟은 납작한 물건")
        table[i] = mat[i] = False
    if mat.any():
        free = desk & ~table & ~mat & (part == 0)
        # 들뜬 끝은 flat_objects에서 양옆을 살핀 거리까지 붙인다.
        gap = np.where(z - thick >= 5, 35, 25)
        mat[fringe(P, P[:, :2], z - thick, mat, free, gap)] = True
        add("mat", mat, f"책상과 나란한 넓은 판, 두께 약 {thick:.1f}mm")
    table[fringe(P, P[:, :2], z, table, desk & ~table & (part == 0))] = True
    add("table", table, "책상 높이 부근의 수평면", sure=True)
    corner, right, up, w, h = clean_map.rack_frame(rack)
    n = np.cross(right, up)
    Q = (P - corner) @ np.array([right, up, n]).T
    x, y, d = Q.T
    board = (x >= 0) & (x <= w) & (y <= 0) & (y >= -h)
    face = board & (abs(d) <= 8) & (part == 0)
    rods = []
    near = np.full(len(P), np.inf)
    for name, center, kind, why in sticks:
        a, b = hang.rod(kind).T
        rod = center + a[:, None] * n + b[:, None] * up
        dist = cKDTree(rod).query(P, distance_upper_bound=32)[0]
        near = np.minimum(near, dist)
        rods.append((name, kind, why, rod, dist <= hang.ROD / 2 + 4))
    for i, mm in flat_objects(Q[:, :2], d, face, board & (part == 0) & (near >= 22), near):
        add("object", i, f"걸이판 면에서 약 {mm:.1f}mm 솟은 납작한 물건")
        face[i] = False
    free = board & ~face & (part == 0) & (near > hang.ROD / 2 + 4)
    face[fringe(P, Q[:, :2], d, face, free)] = True
    add("rack", face, "걸이판 범위 안에서 면과 15mm 이내", sure=True)
    for name, kind, why, rod, close in rods:
        on = (part == 0) & close
        note = "막대 근처에 깊이 점 있음" if on.any() else "막대 깊이 점 없음, 자리와 모양으로 추정"
        if kind == "unknown":
            why += " (종류 미상, 곧은 막대로 가정)"
        add("hook", on, f"{why}, {note}", name, shape=[rod.min(0) - hang.ROD / 2, rod.max(0) + hang.ROD / 2])

    # 턱은 걸이판과 책상에 닿아 있어 다른 덩어리를 찾기 전에 떼어 낸다.
    base = np.flatnonzero((part == 0) & (x >= 0) & (x <= w) & (abs(y + h) < 35) & (d > 0) & (d < 60))
    for g in groups(P[base]):
        i = base[g]
        if np.ptp(x[i]) > 200 and np.median(P[i, 2]) > height + 12:
            add("stand", i, "걸이판 아래 앞쪽에 길게 이어진 낮은 턱")

    inside = (desk | (board & (d >= 0) & (d <= 150))) & (z >= 0)
    add("object", ~inside & (part == 0), "책상 범위 밖이나 책상보다 낮은 배경", "작업장 밖")
    small = []
    rest = np.flatnonzero(part == 0)
    for g in groups(P[rest]):
        i = rest[g]
        # 막대와 반달판 둘레에만 모인 점은 공구라고 하기 어렵다.
        if (near[i].min() < 25 and d[i].min() > 0 and d[i].max() < 150
                and np.ptp(Q[i, :2], axis=0).max() >= 45 and len(i) >= 8):
            name = tool_name(Q[i], tools)
            add("tool", i, "걸이판 앞에서 후크 막대까지 이어짐" + (", 치수가 한 공구와 맞음" if name else ""), name)
        elif len(i) < 20:
            small.extend(i)
        else:
            add("object", i, "면과 후크로 설명되지 않는 점")
    add("object", small, "점이 20개보다 적은 조각들", "작은 조각")
    return parts, part


def picture(P, part, parts, rack, file):
    corner, right, up, w, h = clean_map.rack_frame(rack)
    img = np.full((680, 1500, 3), (32, 28, 25), np.uint8)

    def text(s, x, y, color=(245, 245, 245)):
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .48, (15, 15, 15), 3, cv2.LINE_AA)
        cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)

    text("TOP   +x right / +y up", 24, 30)
    text("RACK   facing the board", 900, 30)
    outside = (80, 65, 93)
    for j, (kind, color) in enumerate(dict(COLORS, outside=outside).items()):
        cv2.rectangle(img, (30 + j * 185, 644), (52 + j * 185, 660), color, -1)
        text(kind, 62 + j * 185, 658)
    colors = np.array([(0, 0, 0)] + [outside if o["name"] == "작업장 밖" else COLORS[o["kind"]] for o in parts])
    centers = np.array([(np.array(o["low"]) + o["high"]) / 2 for o in parts])
    for o in parts:
        if o["kind"] in ("table", "mat", "stand", "object") and o["points"] >= 150:
            A = P[part == o["id"]]
            if o["kind"] == "table":
                _, cell, counts = np.unique(np.floor(A[:, :2] / 80), axis=0, return_inverse=True, return_counts=True)
                A = A[cell.ravel() == counts.argmax()]
            centers[o["id"] - 1] = A[np.linalg.norm(A - np.median(A, axis=0), axis=1).argmin()]
    for front in (False, True):
        def project(A, front=front):
            if front:
                return np.column_stack(((A - corner) @ right, (corner - A) @ up)) + [930, 65]
            return A[:, :2] * [.65, -.65] + [200, 297]

        x, y = project(P).astype(int).T
        d = (P - corner) @ np.cross(right, up)
        ok = (x >= 5) & (x < 875) & (y > 48) & (y < 620)
        if front:
            ok = (x > 895) & (x < 1490) & (y > 48) & (y < 620) & (d > -20) & (d < 150)
        i = np.flatnonzero(ok)
        i = i[np.argsort(d[i] if front else P[i, 2])]
        for dx in range(3):
            for dy in range(3):
                img[y[i] + dy, x[i] + dx] = colors[part[i]]
        for o, (a, b) in zip(parts, project(centers).astype(int)):
            kind = o["kind"]
            if o["name"] in ("작업장 밖", "작은 조각"):
                continue
            if front and kind == "hook":
                cv2.circle(img, (a, b), 8, COLORS[kind], 2)
                text(str(o["id"]), a - 6, b - 14)
            elif (front == (kind in ("rack", "tool")) and kind != "hook"
                  and (kind != "object" or o["points"] >= 150) and 55 < b < 620 and (front or 30 < a < 810)):
                text(f"{o['id']} {o['name'] or kind}", a - 24, b)
    if not cv2.imwrite(str(file), img):
        raise OSError(file)


def make(folder, scene=hook_find.SCENE, out=None):
    folder, scene = Path(folder).expanduser().resolve(), Path(scene).expanduser()
    out = Path(out).expanduser() if out else folder
    file = scene / "scene.json"
    board = json.loads(file.read_text())
    config = scene / "hooks.json"
    setup = json.loads(config.read_text()) if config.exists() else {}
    scan = json.loads((folder / "scene.json").read_text())
    # scene_scan.cloud가 거리와 로봇 몸을 거르고 thin으로 합친 점. cloud_view.save_ply는 m로 쓴다.
    _, data = (folder / "cloud.ply").read_bytes().split(b"end_header\n", 1)
    P = np.frombuffer(data, [("p", "<f4", 3), ("c", "u1", 3)])["p"] * 1000
    sticks = hooks(folder, board, setup.get("hooks", []))
    parts, part = classify(P, scan["bench"]["height"], board["rack"], sticks, hang.sizes(scene)[0])
    stamp = folder / "views.json"
    at = (stamp if stamp.exists() else folder / "cloud.ply").stat().st_mtime
    result = dict(source=folder.name, at=at, scene=file.name, parts=parts)
    out.mkdir(parents=True, exist_ok=True)
    picture(P, part, parts, board["rack"], out / "parts.png")
    np.savez_compressed(out / "parts.npz", points=P.astype(np.float32), part=part)
    (out / "parts.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder")
    p.add_argument("--scene", default=hook_find.SCENE)
    p.add_argument("--out")
    args = p.parse_args()
    result = make(args.folder, args.scene, args.out)
    counts = ", ".join(f"{k} {sum(o['kind'] == k for o in result['parts'])}" for k in COLORS)
    get_logger("scene_parts").info(f"{counts}. 보지 못한 곳은 빈 곳이 아닙니다. 부딪힘 검사에는 원래 스캔을 씁니다.")


if __name__ == "__main__":
    main()
