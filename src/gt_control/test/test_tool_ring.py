"""파란 손잡이 쇠 몽키를 검은 몽키와 가리고, 고리 구멍을 찾아 쇠 목을 잡고 거는 것까지 가상 작업장에서 본다."""
import json
import shutil

import cv2
import numpy as np
import pytest
from test_board_return import FakeEyes, SimReturn
from test_scene_scan import BENCH, TABLE, K
from test_tool_drop import turned
from test_tool_pick import Sim

from gt_control.pick import tool_pick
from gt_control.rack import board_return as br
from gt_control.rack import hang
from gt_control.rack.hang_run import scene_dir
from gt_control.common.photo_eyes import BLACK, BLUE, tell_apart
from gt_control.common.robot import Stop
from gt_control.pick.tool_ring import RISE
from gt_control.common.tool_shoot import HOME

METAL, RUBBER, WALL, DESK = (140, 145, 145), (140, 90, 10), (70, 70, 70), (200, 200, 200)
PARTS = (-11, 14, 24, 3.5, RISE), (12, 101, 29, 0, 16), (101, 130, 19, 2, 11), (130, 195, 51, 0, 14)      # 구멍에서 (처음, 끝, 폭, 바닥, 윗면)


def blue(hole=(400.0, 120.0), deg=90.0):
    """hole은 구멍 가운데, deg는 구멍 쪽 방향"""
    R = turned(deg)
    return [(np.array([*(np.array(hole) - R[:2, 0] * (a + b) / 2), TABLE + (low + top) / 2]), R, np.array([b - a, wide, top - low]) / 2)
            for a, b, wide, low, top in PARTS]


class SimRing(SimReturn):
    def __init__(self, hole=(400.0, 120.0), deg=90.0, hook=6, hung=(("hammer", [3, 4]),), scene=None, ring=True, **kw):
        self.parts, self.hole_at, self.ring, self.close_look = blue(hole, deg), hole, ring, True
        Sim.__init__(self, [BENCH, *self.parts], thing=17.4, **kw)
        self.track, self.opened = [], None
        self.setup(BLUE, [hook], scene or scene_dir(), hung)
        self.eyes = FakeEyes(self, (BLUE, self.parts[1:]))        # 진짜 YOLO처럼 고리를 잘라 낸다

    def look(self, note):
        bgr, dep, q = super().look(note)
        T, bgr = self.camera(self.q), np.full_like(bgr, DESK)

        def fill(P, color):
            c = (P - T[:3, 3]) @ T[:3, :3]
            cv2.fillPoly(bgr, [np.int32(np.rint(c[:, :2] / c[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]))], color)
        for (c, R, half), color in zip(self.parts, (METAL, RUBBER, METAL, METAL)):
            fill(c + (np.array([[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]) * half) @ R.T, color)
        a = np.linspace(0, 2 * np.pi, 60)
        for r, color in ((8.2, WALL), (6.5, DESK)) if self.ring else ():
            fill(np.c_[self.hole_at + r * np.c_[np.cos(a), np.sin(a)], np.full(60, TABLE + RISE)], color)
        self.bgr = bgr
        return bgr, dep, q


@pytest.mark.parametrize("deg", [90.0, -90.0, 0.0])
def test_고리를_찾아_쇠_목을_끝까지_오므려_잡고_건다(deg):
    hole = np.array([400.0, 45.0]) + 90 * turned(deg)[:2, 0]
    f = SimRing(hole, deg, answers=["", "", ""])
    if deg:
        assert f.run() is True and np.abs(f.q - HOME).max() < 0.1 and f.closer
    else:
        f.run()
    assert np.linalg.norm(np.array(f.found.hole[:2]) - hole) < 0.7
    assert abs(np.linalg.norm(hole - f.found.grasp.point) - 115) < 1.5 and f.found.grasp.close_to == 0 and f.force == 40
    tool = {**f.tool, "grip": float(np.linalg.norm(hole - f.found.grasp.point))}
    off = hang.held(f.opened, tool, f.camera_up)[:3, 3] - f.hooks[0][1]
    assert abs(off @ f.rack.r - f.tool["nudge"][0]) < 0.5                    # 미리 넣어 둔 만큼 옮겨 끼운다


def test_구멍이_안_보이면_집지_않음():
    f = SimRing(ring=False, answers=[""])
    with pytest.raises(Stop, match="구멍"):
        f.run()
    assert f.held is None and f.opened is None


def test_진한_파랑이면_파란_몽키():
    bgr, line = np.full((720, 1280, 3), 200, np.uint8), np.array([[300, 300], [500, 300], [500, 340], [300, 340]], float)
    cv2.fillPoly(bgr, [np.int32(line)], (56, 45, 30))                       # 검은 몽키의 어두운 청록
    assert [n for n, *_ in tell_apart(bgr, [(BLACK, 0.9, line), ("hammer", 0.9, line)])] == [BLACK, "hammer"]
    cv2.rectangle(bgr, (300, 300), (400, 340), (44, 40, 19), -1)             # 어두운 걸이판 사진의 같은 손잡이(12-31, 파란 몽키로 잘못 봄)
    assert [n for n, *_ in tell_apart(bgr, [(BLACK, 0.9, line)])] == [BLACK]
    cv2.rectangle(bgr, (300, 300), (400, 340), (83, 60, 16), -1)
    assert [n for n, *_ in tell_apart(bgr, [(BLACK, 0.9, line), ("hammer", 0.9, line)])] == [BLUE, "hammer"]


def test_맞춘_자리를_저장하면_다음부터_묻지_않음(tmp_path):
    for name in ("hooks.json", "scene.json", "tools.json"):
        src = scene_dir() if name != "tools.json" else hang.sizes(scene_dir())[1].rsplit("/", 1)[0]
        shutil.copy(f"{src}/{name}", tmp_path)
    data = json.loads((tmp_path / "tools.json").read_text())
    data[BLUE].pop("nudge", None)
    (tmp_path / "tools.json").write_text(json.dumps(data))
    f = SimRing(scene=str(tmp_path))
    assert not f.nonstop
    br.remember(str(tmp_path), BLUE, f.hooks[0][0], [3, -2])
    f.setup(BLUE, [6], str(tmp_path))
    assert f.nonstop and f.tool["nudge"] == [3, -2] and f.tool["nudge_close"]
    f.setup(BLUE, [5], str(tmp_path))
    assert not f.nonstop                                                   # 다른 후크에는 쓰지 않는다
    assert hang.load(str(tmp_path))[1]["hammer"] == data["hammer"]


def test_찾는_상자_밖에_있어도_화면에_다_보이면_찾는다():
    """12-30 16:39 실기: YOLO가 0.93으로 찾았는데 가운데 상자 밖으로 조금 나갔다고 멈췄다."""
    from gt_control.pick.tool_pick import ROI, look_pose
    hole = (170.0, 70.0)
    f = SimRing(hole, -90.0, answers=[""])
    f.q = look_pose()
    f.widen = True
    _, dep, q = f.look("")
    f.regions = f.yolo()
    low = min(p.min(0)[0] for p in f.regions), min(p.min(0)[1] for p in f.regions)
    high = max(p.max(0)[1] for p in f.regions)
    assert low[0] < ROI[0] + 3 or low[1] < ROI[1] + 3 or high > ROI[1] + ROI[3] - 4      # 상자 밖
    f.table_ok = None
    assert np.linalg.norm(np.array(f.find(dep, q).hole[:2]) - hole) < 1


def test_팔을_뒤로_넘기지_않고_카메라를_위로_해서_집는다(monkeypatch):
    """12-30 16:47 실기: 이 자리에서 30도 기울기를 먼저 고집하다 팔을 뒤로 넘겨 202도 도는 자세를 골랐다."""
    said = []
    monkeypatch.setattr(tool_pick.log, "info", lambda text, *a: said.append(text))
    f = SimRing((181.4, 87.8), -95.8, answers=[""])
    f.widen = f.home_first = True
    assert f.run()
    poses = [t for t in said if t.startswith("팔 자세")]
    assert poses and all("어깨 앞" in t for t in poses) and f.camera_up


def test_파란색이_일부만_보여_자리가_어긋나도_구멍을_찾는다():
    """12-30 18:12 실기: 어두워 파란 고무가 일부만 보이자 구멍 자리를 8~10mm 어긋나게 짚어 놓쳤다."""
    from gt_control.pick.tool_ring import find_ring
    f = SimRing()
    bgr, _, q = f.look("")
    for off in ((0, 0), (6, -7), (-7, 6)):
        x, y, *_ = find_ring(np.array(f.hole_at) + off, np.array([0.0, 1.0]), bgr, K, f.camera(q), TABLE + RISE)
        assert np.hypot(x - f.hole_at[0], y - f.hole_at[1]) < 0.7
