"""3D 화면에 보낼 점과 로봇 모양. 보기만 하는 것이고 움직임 판단에는 쓰지 않는다.

점은 cloud_share가 보내는 모양 그대로 하나에 16바이트다: x, y, z(m, float32)와 파랑, 초록, 빨강, 빈칸."""
import json
import zlib
from datetime import datetime
from functools import lru_cache
from math import ceil
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from gt_control.common import settings
from gt_control.holder import holder_plan
from gt_control.common.clean_map import DOT
from gt_control.rack.hook_find import HOLE
from gt_control.common.space import ARM_BALLS, TOOL_BALLS, body
from gt_task.places import NAMES, STAND
from gt_ui import hooks, seen, shell
from gt_ui.things import Things
from rclpy.logging import get_logger

ROW = np.dtype([("p", "<f4", 3), ("c", "u1", 4)])
MOST = 200_000                          # 맵이 이보다 크면 솎아 보낸다
# 사람이 없게 정리한 맵(docs/scene/README.md). 원본 스캔에는 사람이 찍혔을 수 있어 화면에 쓰지 않는다
MAP = Path(__file__).resolve().parents[3] / "docs/scene/cloud.ply"
KINDS = {"table": ("책상", "#9db6cc"), "mat": ("깔판", "#64deab"), "rack": ("걸이판", "#589aff"),
         "hook": ("후크", "#ffdf52"), "tool": ("공구", "#e498ff"), "stand": ("받침", "#ef9953"),
         "object": ("물건·장애물", "#ff586b")}


def stamp(file):
    return file.stat().st_ctime_ns, file.with_suffix(".json").stat().st_ctime_ns


def latest_parts():
    """두 파일 중 하나라도 바뀌면 스캔 시각 순으로 다시 살핀다."""
    files = []
    try:
        for file in Path(settings.DATA_DIR).glob("scene_*/parts.npz"):
            try:
                files.append((file, stamp(file)))
            except OSError:
                continue
    except OSError:
        return None
    return newest(tuple(sorted(files)))


@lru_cache(maxsize=1)
def newest(files):
    scans = []
    for file, when in files:
        try:
            at = json.loads(file.with_suffix(".json").read_text())["at"]
            if isinstance(at, str):
                at = datetime.fromisoformat(at).timestamp()
            if type(at) in (int, float):
                datetime.fromtimestamp(at)
                scans.append((at, file, when))
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
            continue
    for _, file, when in sorted(scans, reverse=True):
        if "error" not in load_parts(file, when, MOST)[0]:
            return file


def read_parts(file):
    try:
        return load_parts(file, stamp(file), MOST)
    except OSError:
        return {"error": "구분한 스캔을 읽지 못했습니다"}, b""


@lru_cache(maxsize=2)
def load_parts(file, when, limit):
    """덩어리마다 점을 모아 둔다. 화면에서 종류를 껐다 켜도 다시 보낼 필요가 없다."""
    try:
        info = json.loads(file.with_suffix(".json").read_text())
        with np.load(file, allow_pickle=False) as data:
            xyz, ids = data["points"], data["part"]
        items = info["parts"]
        at = info["at"]
        if isinstance(at, (float, int)):
            at = datetime.fromtimestamp(at).strftime("%Y-%m-%d %H:%M:%S")
        if (info["source"] != file.parent.name or not isinstance(at, str) or not at
                or ids.ndim != 1 or ids.dtype != np.uint16 or xyz.shape != (ids.size, 3)
                or xyz.dtype != np.float32 or not np.isfinite(xyz).all() or not items
                or ids.max() > len(items)):
            raise ValueError
        order = np.argsort(ids, kind="stable")
        ends = np.bincount(ids, minlength=len(items) + 1).cumsum()
        # 작은 후크도 한 점 이상 남긴다.
        count = len(ids) - ends[0]
        step = 1 if count <= limit else ceil(count / max(1, limit - len(items)))
        groups = {key: dict(title=name, color=color, parts=[]) for key, (name, color) in KINDS.items()}
        rows, start = [], 0
        for i, item in enumerate(items, 1):
            bounds = np.asarray([item["low"], item["high"]], np.float32).astype(float)
            take = order[ends[i - 1]:ends[i]:step]
            if (item["id"] != i or item["points"] != ends[i] - ends[i - 1]
                    or bounds.shape != (2, 3) or not np.isfinite(bounds).all()
                    or (bounds[1] < bounds[0]).any() or not isinstance(item["sure"], bool)
                    or not all(isinstance(item[k], str) for k in ("kind", "name", "why"))):
                raise ValueError
            if item["name"] == "작업장 밖":
                continue
            group = groups.get(item["kind"], groups["object"])
            row = np.zeros(len(take), ROW)
            row["p"] = xyz[take] / 1000
            row["c"][:, :3] = list(bytes.fromhex(group["color"][1:]))[::-1]
            rows.append(row.tobytes())
            group["parts"].append(dict(start=start, count=len(row), name=item["name"], why=item["why"],
                                       sure=item["sure"], size=(bounds[1] - bounds[0]).round(1).tolist()))
            start += len(row)
        if stamp(file) != when:       # 읽는 사이에 다시 구분한 파일은 다음에 읽는다
            raise ValueError
        return {"at": at, "groups": groups}, b"".join(rows)
    except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, EOFError,
            BadZipFile, zlib.error, OverflowError, RuntimeError):
        return {"error": "구분한 스캔을 읽지 못했습니다"}, b""


def read_ply(file):
    """gt_control.common.cloud_view.save_ply가 쓴 파일을 읽는다."""
    head, data = file.read_bytes().split(b"end_header\n", 1)
    count = int(head.split(b"element vertex ")[1].split()[0])
    points = np.frombuffer(data, [("p", "<f4", 3), ("c", "u1", 3)], count)
    points = points[::max(1, -(-count // MOST))]
    out = np.zeros(len(points), ROW)
    out["p"], out["c"][:, :3] = points["p"], points["c"][:, ::-1]
    return out.tobytes()


def face(shape, color, normal=None):
    """mm로 만든 삼각형을 로봇 겉모양과 같은 형식으로 보낸다."""
    shape = np.asarray(shape).reshape(-1, 3, 3)
    out = np.zeros(shape.shape[:2], shell.CORNER)
    out["p"], out["c"] = shape / 1000, color
    out["n"][..., :3] = np.rint(127 * (shell.normals(shape, shape) if normal is None else normal))
    return out.tobytes()


def fan(center, rim):
    return np.stack([np.broadcast_to(center, rim.shape), rim, np.roll(rim, -1, axis=-2)], axis=-2)


def band(a, b):
    c, d = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    return np.concatenate([np.stack([a, c, d], 1), np.stack([a, d, b], 1)])


def workshop(scene, saved):
    rack, z = scene["rack"], scene["table_setting"]
    out, up = hooks.axes(rack)
    right = np.cross(up, out)
    low, high = np.array(rack["low"]), np.array(rack["high"])
    holes = np.array([h["xyz"] for h in scene["holes"]["list"]])
    # 스캔 범위가 마지막 줄 구멍의 가장자리까지 닿지 않으면 거기까지 넓힌다.
    low = np.minimum(low, holes.min(0) - HOLE)
    high = np.maximum(high, holes.max(0) + HOLE)
    center = np.array(rack["point"], float)
    center += up * ((low[2] + high[2]) / 2 - center[2]) / up[2]
    center += right * ((low[0] + high[0]) / 2 - center[0]) / right[0]
    # 뒷면을 잰 자료가 없어 맵의 점 한 칸만큼 뒤로 두께를 준다.
    height = (high[2] - low[2]) / up[2]
    width = (high[0] - low[0] - height * abs(up[0])) / abs(right[0])
    size = [width, height, DOT]
    board = shell.box(size) @ [right, up, out] + center - out * DOT / 2
    parts = [face(board, (188, 203, 196))]
    angle = np.arange(16)[:, None] * np.pi / 8
    ring = HOLE * (np.cos(angle) * right + np.sin(angle) * up)
    # 좌표는 0.1mm로 반올림돼 있다. 판과 같은 깊이에서 깜빡이지 않게 한다.
    spots = holes[:, None, :] + out * 0.1
    parts.append(face(fan(spots, spots + ring), (49, 65, 62), out))
    points = np.frombuffer(saved, ROW)["p"] * 1000
    top = points[np.abs(points[:, 2] - scene["bench"]["height"]) <= DOT]
    if len(top):
        x, y = top.min(0)[:2]
        X, Y = top.max(0)[:2]
        corners = np.array([[x, y, z], [X, y, z], [X, Y, z], [x, Y, z]])
        parts.append(face(corners[[[0, 1, 2], [0, 2, 3]]], (178, 168, 146)))
    return b"".join(parts)


def hardware(found):
    parts = []
    angle = np.arange(20)[:, None] * np.pi / 10
    for h in found:
        side = np.cross(h.up, h.out)
        front = h.base + h.out * hooks.PLATE
        a = angle[:11]
        rim = h.base + side * (hooks.WIDE / 2) * np.cos(a) - h.up * hooks.BELOW * np.sin(a)
        rim = np.vstack([rim, rim[[-1, 0]] + h.up * hooks.ABOVE])
        back = fan(h.base, rim)
        parts.append(face(np.concatenate([back, back[:, ::-1] + front - h.base,
                                          band(rim, rim + h.out * hooks.PLATE)]), (209, 202, 178)))
        rib = hooks.RIB * (side * np.cos(angle) + h.out * np.sin(angle))
        foot = front - hooks.RIB_DOWN * h.up
        parts.append(face(band(front + rib, foot + rib), (209, 202, 178)))
        parts.append(face(fan(foot, foot + rib), (209, 202, 178)))
        # 꺾이는 곳은 두 막대의 각을 반씩 나눠 잘라 잇는다.
        r = hooks.THICK / 2
        x, y = r * np.cos(angle), r * np.sin(angle)
        ring = x * side + y * h.up
        rings = [front + ring]
        color = (112, 177, 133)
        if h.kind == "bent":
            color = (226, 145, 85)
            way = h.tip - h.bend
            way /= np.linalg.norm(way)
            joint = h.bend + ring - y * h.out * (way @ h.up) / (1 + way @ h.out)
            rings.append(joint)
            ring = x * side + y * np.cross(way, side)
            center = h.tip - r * way
            for t in np.linspace(0, np.pi / 2, 6)[:-1]:
                rings.append(center + ring * np.cos(t) + r * way * np.sin(t))
        else:
            rings.append(h.tip + ring)
        rod = [band(a, b) for a, b in zip(rings, rings[1:])]
        rod.append(fan(h.tip, rings[-1]))
        parts.append(face(np.concatenate(rod), color))
    return b"".join(parts)


def cup(slots, table):
    """꽂이의 벽과 바닥. 기운 것은 1도 안팎이라 똑바로 세워 그린다"""
    wall, cells = holder_plan.WALL, sorted(slots.values(), key=lambda s: s.center[0])
    sides = [(s.center[:2] - np.array(s.inner) / 2, s.center[:2] + np.array(s.inner) / 2) for s in cells]
    low, high = np.min([a for a, _ in sides], 0) - wall, np.max([b for _, b in sides], 0) + wall
    top = max(s.center[2] for s in cells)
    boxes = [((low[0], y, table), (high[0], y + wall, top)) for y in (low[1], high[1] - wall)]
    edges = [low[0], *(v for a, b in sides for v in (a[0], b[0])), high[0]]
    boxes += [((x, low[1] + wall, table), (X, high[1] - wall, top)) for x, X in zip(edges[::2], edges[1::2]) if X > x]
    boxes += [((*a, table), (*b, max(table + 1, s.center[2] - s.depth))) for s, (a, b) in zip(cells, sides)]
    return b"".join(face(shell.box(np.subtract(b, a)) + np.add(a, b) / 2, (126, 146, 176)) for a, b in boxes)


def scanned(slots, table, saved):
    """저장해 둔 맵에 꽂이가 찍혀 있는지. 꽂이를 달기 전에 찍은 맵일 수 있다"""
    points = np.frombuffer(saved, ROW)["p"] * 1000
    return all(np.sum((np.abs(points[:, :2] - s.center[:2]) < np.array(s.inner) / 2 + holder_plan.WALL).all(1)
                      & (points[:, 2] > table + 20) & (points[:, 2] < s.center[2] + 15)) > 200 for s in slots.values())


def sources(mode, clean, saved, camera, growing, left=0):
    if camera is not None or growing is not None:
        age = camera if camera is not None else growing
        live = f"실시간 · {age:.1f}초 전"
        if camera is None:
            live += " (지도만)"
        elif growing is None:
            live += " (카메라만)"
    elif mode in ("fake", "virtual"):
        live = "연습용이라 받지 않음"
    elif mode == "remote":
        live = "수신 없음 · 로봇 노트북에서 ros2 run gt_bringup cloud_share를 켜세요"
    else:
        live = "수신 없음 · 다른 터미널에서 GT_CLOUD_LOCAL=1 ros2 run gt_bringup cloud_share를 켜세요"
    things = live
    if camera is not None or growing is not None:
        things += " · 책상, 걸이대, 꽂이, 후크는 뺐습니다" + ("" if left else " · 남은 물건 점이 없음")
        if left is None:
            things = "작업장 좌표를 읽지 못해 물건만 가려내지 못합니다"
    return {"clean": "깔끔하게 · 등록한 작업장" if clean else "작업장 면이 없음", "things": things,
            "scan": "실제 스캔 · 저장해 둔 작업장 맵" if saved else "저장한 맵이 없음", "live": live}


def balls(q):
    """관절각에서 로봇을 감싸는 공들 [x, y, z, 반지름, 0=팔 1=그리퍼], m"""
    out = []
    for kind, which in enumerate((ARM_BALLS, TOOL_BALLS)):
        centers, radius = body(q, which)
        out.append(np.column_stack([centers / 1000, np.asarray(radius) / 1000, np.full(len(centers), kind)]))
    return np.concatenate(out).astype("<f4").tobytes()


class Space3D:
    def __init__(self, desk):
        self.desk, self.when, self.saved = desk, None, b""
        self.clean = b""
        self.pose, self.shape = None, b""
        self.bent, self.skin = None, b""
        self.hooks, self.labels, self.note, self.found = b"", [], "", []
        self.cup, self.cup_at, self.cup_seen = b"", None, False
        self.things, self.marked = None, {}

    def load(self):
        """화면을 열 때마다 부른다. 맵을 바꿨으면 다시 읽는다."""
        when = MAP.stat().st_mtime if MAP.is_file() else None
        if when != self.when:
            self.saved, self.when = read_ply(MAP) if when else b"", when
        try:
            self.clean = workshop(json.loads((hooks.FOLDER / "scene.json").read_text()), self.saved)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as why:
            self.clean = b""
            get_logger("ui_space").error(f"작업장 면을 만들지 못했습니다: {why!r}")
        self.load_cup()
        self.load_hooks()
        self.load_things()

    def load_cup(self):
        self.cup, self.cup_at, self.cup_seen = b"", None, False
        if not (hooks.FOLDER / "holders.json").is_file():
            return
        try:
            slots = holder_plan.load(hooks.FOLDER)[0]
            table = json.loads((hooks.FOLDER / "scene.json").read_text())["table_setting"]
            self.cup, self.cup_seen = cup(slots, table), scanned(slots, table, self.saved)
            self.cup_at = (np.mean([s.center for s in slots.values()], axis=0) / 1000).round(4).tolist()
        except (OSError, ValueError, KeyError, TypeError, IndexError) as why:
            get_logger("ui_space").error(f"꽂이를 그리지 못했습니다: {why!r}")

    def load_things(self):
        self.things, self.marked = None, {}
        try:
            height = json.loads((hooks.FOLDER / "scene.json").read_text())["bench"]["height"]
            points = np.frombuffer(self.saved, ROW)["p"] * 1000
            top = points[np.abs(points[:, 2] - height) <= DOT, :2]
            self.things = Things(hooks.FOLDER, [top.min(0), top.max(0)])
        except (OSError, ValueError, KeyError, TypeError, IndexError) as why:
            get_logger("ui_space").error(f"물건만 가려낼 준비를 하지 못했습니다: {why!r}")

    def mark(self, name, data, spots):
        """물건이 아닌 점에 표시한다. 같은 점이면 다시 셈하지 않는다."""
        if not data or self.things is None:
            return data, 0
        old = self.marked.get(name)
        if old is None or old[0] is not data or old[1] != spots:
            old = self.marked[name] = data, spots, self.things.mark(data, ROW, spots)
        return old[2]

    def load_hooks(self):
        try:
            found, tools = hooks.read()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as why:       # 잘못 적어도 맵과 로봇은 보여야 한다
            get_logger("ui_space").error(f"hooks.json을 읽지 못했습니다: {why!r}")
            self.found, self.hooks, self.labels = [], b"", []
            self.note = "후크 등록 파일에 잘못된 곳이 있음"
            return
        self.found, self.hooks, self.labels = found, hardware(found), hooks.labels(found, tools)
        self.note = ""
        if any(h.kind == "straight" for h in found):
            self.note = "곧은 후크 길이는 어림값"

    def robot(self):
        now = self.desk.now
        if self.desk.robot is None:
            return self.desk.link.scan("robot")
        if now is None:
            return b""
        if now["posj"] != self.pose:
            self.shape, self.pose = balls(now["posj"]), now["posj"]
        return self.shape

    def shell(self):
        """겉모양의 부분마다의 자리. 원격이면 cloud_share가 관절각을 함께 보낸다."""
        if self.desk.robot is None:
            q = self.desk.link.scan("joints") or None
        else:
            q = self.desk.now and self.desk.now["posj"]
        if not q:
            return b""
        bent = (tuple(q), self.desk.width)
        if bent != self.bent:
            self.skin, self.bent = shell.pose(*bent), bent
        return self.skin

    def parts(self):
        """서버의 /ws/space 번호 순서대로 보낼 자료와 보기별 설명."""
        fresh, growing = self.desk.link.received("map")
        live, camera = self.desk.link.received("live")
        robot = self.robot()
        tools = seen.labels(self.desk.link.seen_tools())
        shelf = self.desk.shelf.now
        spots = {(h.row, *h.cols) for h in self.found} | {(h["row"], *h["cols"]) for h in (shelf["hooks"] if shelf["ok"] else [])}
        (live, near), (fresh, far) = self.mark("live", live, spots), self.mark("map", fresh, spots)
        text = sources(self.desk.mode, self.clean, self.saved, camera, growing, None if self.things is None else near + far)
        named = hooks.numbered(self.found, shelf) if shelf["ok"] else self.labels
        if self.cup_at:
            inside = [NAMES[r["tool"]] for r in shelf.get("lying", []) if r["place"] == STAND] if shelf["ok"] else []
            named = named + [{"text": "꽂이" + (f" · {', '.join(inside)}" if inside else ""), "at": self.cup_at}]
        practice = "공구는 연습용" if tools and self.desk.mode == "fake" else ""
        parts = self.saved, live, robot, self.hooks + self.cup, self.shell(), self.clean, fresh
        return parts, {"map": text, "live": bool(live or fresh), "robot": bool(robot),
                       "cup": {"at": self.cup_at, "corners": len(self.cup) // shell.CORNER.itemsize, "seen": self.cup_seen}, "hooks": self.note, "practice": practice, "labels": named + tools}
