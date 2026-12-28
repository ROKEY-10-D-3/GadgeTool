"""3D 화면에 보낼 점과 로봇 모양. 보기만 하는 것이고 움직임 판단에는 쓰지 않는다.

점은 cloud_share가 보내는 모양 그대로 하나에 16바이트다: x, y, z(m, float32)와 파랑, 초록, 빨강, 빈칸."""
import json
from pathlib import Path

import numpy as np

from gt_control.clean_map import DOT
from gt_control.hook_find import HOLE
from gt_control.space import ARM_BALLS, TOOL_BALLS, body
from gt_ui import hooks, seen, shell
from rclpy.logging import get_logger

ROW = np.dtype([("p", "<f4", 3), ("c", "u1", 4)])
MOST = 200_000                          # 맵이 이보다 크면 솎아 보낸다
# 사람이 없게 정리한 맵(docs/scene/README.md). 원본 스캔에는 사람이 찍혔을 수 있어 화면에 쓰지 않는다
MAP = Path(__file__).resolve().parents[3] / "docs/scene/cloud.ply"


def read_ply(file):
    """gt_control.cloud_view.save_ply가 쓴 파일을 읽는다."""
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


def sources(mode, clean, saved, camera, growing):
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
    return {"clean": "깔끔하게 · 등록한 작업장" if clean else "작업장 면이 없음",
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
        self.load_hooks()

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
        text = sources(self.desk.mode, self.clean, self.saved, camera, growing)
        tools = seen.labels(self.desk.link.seen_tools())
        shelf = self.desk.shelf.now
        named = hooks.numbered(self.found, shelf) if shelf["ok"] else self.labels
        practice = "공구는 연습용" if tools and self.desk.mode == "fake" else ""
        parts = self.saved, live, robot, self.hooks, self.shell(), self.clean, fresh
        return parts, {"map": text, "live": bool(live or fresh), "robot": bool(robot),
                       "hooks": self.note, "practice": practice, "labels": named + tools}
