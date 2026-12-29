"""현재 걸이판 지도와 가짜 팔, 카메라로 확인한다."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from gt_control import board_look as bl
from gt_control import hang, scene_scan
from gt_control.robot import Stop
from test_board_take import Fake

ROOT = Path(__file__).resolve().parents[3]
SCENE = ROOT / "docs/scene"
CFG = dict(table_z=42.639, calibration=str(ROOT / "src/gt_bringup/config/T_gripper2camera.npy"))


def test_빼기_옵션은_줄여_쓸_수_없음(monkeypatch):
    look = Mock()
    monkeypatch.setattr(bl, "Look", look)
    monkeypatch.setattr(bl.settings, "load", dict)
    monkeypatch.setattr(bl.signal, "signal", Mock())
    args = ["board_look", "run", "hammer", "5", "6"]
    monkeypatch.setattr(sys, "argv", args + ["--p"])
    with pytest.raises(SystemExit) as error:
        bl.main()
    assert error.value.code == 2
    look.assert_not_called()
    monkeypatch.setattr(sys, "argv", args + ["--pull"])
    bl.main()
    assert look.return_value.pull is True
    look.return_value.run.assert_called_once()


@pytest.mark.parametrize("name, hooks", [("hammer", [5, 6]), ("wrench", [8]), ("wrench", [3]), ("wrench", [7])])
def test_두_자리와_빼는_길(name, hooks):
    p = bl.Look(CFG)
    p.setup(name, hooks, SCENE, [("wrench", [8])] if name == "hammer" else [("hammer", [5, 6])])
    p.preview()
    assert np.allclose(p.moves[-1].path[-1], bl.HOME)


def result(**changes):
    return SimpleNamespace(**(dict(ok=True, why="", side=1., up=-1., roll=2., width=17., front=-3., seen=dict(measured=2)) | changes))


def test_보정_한계():
    assert bl.correction(result(side=-8, up=8, roll=-2, width=19), 16) == (-8, 8)
    for k, v in dict(side=8.01, up=-8.01, roll=2.01, width=12.99).items():
        with pytest.raises(Stop, match="허용"):
            bl.correction(result(**{k: v}), 16)


class Camera(Fake, bl.Look):
    def look(self, note):
        return np.zeros((720, 1280, 3), np.uint8), np.full((720, 1280), 340, np.uint16), self.posj()

    def measure(self, shots, rack, hooks, tool):
        assert np.allclose(self.q, bl.HOME) and not self.widths
        assert len(shots) == 2 and not np.allclose(shots[0][3], shots[1][3])
        for bgr, depth, K, T in shots:
            assert bgr.shape[:2] == depth.shape and K.shape == (3, 3) and T.shape == (4, 4)
            P = (self.ends - T[:3, 3]) @ T[:3, :3]
            assert P[:, 2].min() >= 280 and self.inside(self.project(T, self.ends)).all()
        return self.result


@pytest.fixture
def camera(monkeypatch, tmp_path):
    p = Camera()
    p.cfg, p.K, p.result = CFG, bl.K, result()
    p.setup("hammer", [5, 6], SCENE, [("wrench", [8])])
    monkeypatch.setattr(bl.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(scene_scan, "wait_depth", lambda rig, clock: clock())
    monkeypatch.setitem(sys.modules, "gt_control.hung_look", SimpleNamespace(measure=p.measure))
    return p


def test_기본은_두_장_찍고_홈에서_재기만(camera):
    assert camera.pull is False and camera.run()
    assert len(camera.shots) == 2 and camera.shift == (1, -1)
    assert camera.asked == ["둘레를 비우고 홈포즈로"] and np.allclose(camera.q, bl.HOME)
    assert not camera.widths and not camera.events


def test_찍고_홈에서_재고_보정한_자리로_빼기(camera, tmp_path):
    p = camera
    p.pull = True
    p.go = False
    assert p.run()
    assert p.asked[:7] == ["둘레를 비우고 홈포즈로", "볼 자리 1로", "1번 찍기", "볼 자리 2로", "2번 찍기",
                           "홈포즈로 복귀", "걸린 공구 재기"]
    assert p.expected == 16 and np.allclose(p.q, bl.HOME)
    top = hang.points(p.tool, p.hooks, p.rack)[-1][1]
    at = hang.held(p.moves[1].path[-1], p.tool, p.camera_up)[:3, 3]
    assert np.allclose(at, top + p.rack.r - p.rack.u)
    folder, = tmp_path.glob("look_*")
    assert len(json.loads((folder / "views.json").read_text())["views"]) == 2
    values = json.loads((folder / "hung.json").read_text())
    assert values["width"] == 17 and values["front"] == -3
    assert cv2.imread(str(folder / "01.png")).shape == (720, 1280, 3)
    assert (cv2.imread(str(folder / "02_depth.png"), -1) == 340).all()


@pytest.mark.parametrize("m, why", [(result(ok=False, why="가림", side=np.nan), "가림"), (result(up=9), "허용")])
def test_재기_실패나_초과면_빼지_않음(camera, tmp_path, m, why):
    camera.result = m
    with pytest.raises(Stop, match=why):
        camera.run()
    assert not camera.widths and np.allclose(camera.q, bl.HOME)
    assert next(tmp_path.glob("look_*/hung.json")).is_file()


def test_찍으러_가는_도중_멈춤(camera):
    camera.cancel = "이동: 볼 자리 2로"
    with pytest.raises(Stop, match="정지 요청"):
        camera.run()
    assert camera.stopped and not camera.widths and len(camera.shots) == 1


def test_깊이가_비면_재기_전에_멈춤(camera, monkeypatch):
    camera.go = False
    bgr, depth, _ = camera.look("")
    monkeypatch.setattr(camera, "look", lambda note: (bgr, np.zeros_like(depth), camera.posj()))
    with pytest.raises(Stop, match="깊이가 없습니다"):
        camera.run()
    assert not camera.widths and camera.asked[-1] == "1번 찍기"


def test_두번째_촬영_취소(camera):
    camera.go = False
    camera.refuse = "2번 찍기"
    assert camera.run() is False
    assert len(camera.shots) == 1 and not camera.widths


def test_한_장만_재면_빼지_않음(camera):
    camera.result = result(seen=dict(measured=1))
    with pytest.raises(Stop, match="두 장이 모두"):
        camera.inspect(camera.measure)
    assert not camera.widths


@pytest.mark.parametrize("name, hooks, others", [("hammer", [5, 6], ("wrench", [8])), ("wrench", [8], ("hammer", [5, 6]))])
def test_재는_자세는_덜_도는_쪽(name, hooks, others):
    p = bl.Look(CFG)
    p.setup(name, hooks, SCENE, [others, ("monkey_wrench", [4])])
    paths = p.views(p.wide)
    assert sum(np.abs(a[-1] - a[0]).max() for a in paths) < 190          # 사진을 바로 세우던 때는 342도, 370도
    q = np.concatenate(paths)
    assert np.abs(q[:, 4]).min() > 80                                    # 손목 특이점을 지나지 않는다
    assert scene_scan.upright(p.camera(paths[0][-1])) == 2


def test_화면은_위쪽이_위로_오게_돌림():
    up = np.array([0, 0, 1.])
    for turns in range(4):
        image = np.zeros((90, 160), np.uint8)
        a = np.radians(90 * turns)
        y = np.array([np.sin(a), 0, -np.cos(a)])                          # 화면 아래쪽(y)이 로봇에서 가리키는 곳
        z = np.array([0, 1., 0])
        T = np.eye(4)
        T[:3, :3] = np.stack([np.cross(y, z), y, z], 1)
        u, v = up @ T[:3, 0], up @ T[:3, 1]
        image[int(45 + 40 * v), int(80 + 40 * u)] = 255                   # 위쪽을 나타내는 점
        shown = np.rot90(image, -scene_scan.upright(T))
        assert np.argwhere(shown)[0][0] < shown.shape[0] / 3
    down = np.eye(4)
    down[:3, :3] = np.diag([1, -1, -1])
    assert scene_scan.upright(down) == 0
