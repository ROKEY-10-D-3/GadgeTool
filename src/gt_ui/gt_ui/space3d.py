"""3D 화면에 보낼 점과 로봇 모양. 보기만 하는 것이고 움직임 판단에는 쓰지 않는다.

점은 cloud_share가 보내는 모양 그대로 하나에 16바이트다: x, y, z(m, float32)와 파랑, 초록, 빨강, 빈칸."""
from pathlib import Path

import numpy as np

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
        self.pose, self.shape = None, b""
        self.bent, self.skin = None, b""
        self.hooks, self.labels, self.note, self.found = b"", [], "", []

    def load(self):
        """화면을 열 때마다 부른다. 맵을 바꿨으면 다시 읽는다."""
        when = MAP.stat().st_mtime if MAP.is_file() else None
        if when != self.when:
            self.saved, self.when = read_ply(MAP) if when else b"", when
        self.load_hooks()

    def load_hooks(self):
        self.hooks, self.labels, self.note, self.found = b"", [], "", []
        try:
            found, tools = hooks.read()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as why:       # 잘못 적어도 맵과 로봇은 보여야 한다
            get_logger("ui_space").error(f"hooks.json을 읽지 못했습니다: {why!r}")
            self.note = "후크 등록 파일에 잘못된 곳이 있음"
            return
        self.found = found
        self.hooks, self.labels = hooks.balls(found), hooks.labels(found, tools)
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
        """((지도, 지금 보이는 점, 로봇 공, 후크, 로봇 겉모양의 자리), 화면에 적을 설명)"""
        fresh = self.desk.link.scan("map")
        live, robot = self.desk.link.scan("live"), self.robot()
        if fresh:
            text = "지금 스캔하는 지도"
        elif self.saved:
            text = "저장해 둔 작업장 맵"
        else:
            text = "작업장 맵이 없음"
        tools = seen.labels(self.desk.link.seen_tools())
        shelf = self.desk.shelf.now
        named = hooks.numbered(self.found, shelf) if shelf["ok"] else self.labels
        practice = "공구는 연습용" if tools and self.desk.mode == "fake" else ""
        return (fresh or self.saved, live, robot, self.hooks, self.shell()), {"map": text, "live": bool(live), "robot": bool(robot),
                                                                "hooks": self.note, "practice": practice,
                                                                "labels": named + tools}
