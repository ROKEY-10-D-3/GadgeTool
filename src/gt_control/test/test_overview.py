"""가짜 로봇으로 한 장씩 찍을 자리와 길을 확인한다."""
import json
import os
import runpy
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from gt_control.rack import overview as ov
from gt_control.common import scene_scan
from gt_control.common.posture import LIMIT
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import HOME, TCP_LENGTH


@pytest.fixture(autouse=True)
def gripper(monkeypatch):
    monkeypatch.setattr(scene_scan.grip, "connect", lambda: Fake.last.client)


class Fake(ov.Overview):
    status = 0                          # 그리퍼 상태 레지스터

    def __init__(self):
        self.X = np.load(Path(__file__).resolve().parents[2] / "gt_bringup/config/T_gripper2camera.npy")
        self.K = np.array([[909.4, 0, 651.6], [0, 908.7, 369.3], [0, 0, 1.]])
        self.length, self.table = TCP_LENGTH, 11.6
        Fake.last = self
        self.q_now = self.q = np.array(HOME, float)
        self.robot = Mock(posj=lambda: self.q)
        self.load, self.ask = Mock(), Mock(return_value="")
        self.moves = []
        self.client = Mock()
        self.client.read_holding_registers.side_effect = lambda address, **_: Mock(
            isError=lambda: False, registers=[self.status if address == scene_scan.grip.STATUS else 200])

    def look(self, note):
        return np.zeros((720, 1280, 3), np.uint8), np.full((720, 1280), 750, np.uint16), self.q

    def reach(self, goal, note):
        self.moves.append(note)
        self.q = goal


def test_후크와_아래까지_보여야_출발():
    s = Fake()
    steps = s.check("rack")
    C = s.camera(steps[0][1][-1])
    assert np.allclose(steps[0][1][-1], ov.RACK)
    s.K[1, 2] -= 350                    # 화면을 크게 밀어 후크가 잘리게 한다. 여유가 넉넉한 자세라 조금으로는 안 잘린다
    with pytest.raises(Stop, match="후크"):
        s.run("rack")
    s.robot.set_mode.assert_not_called()
    assert not s.moves


def test_설치한_맵으로_후크를_확인(tmp_path, monkeypatch):
    package = Path(__file__).resolve().parents[1]
    setup = Mock()
    monkeypatch.setattr("setuptools.setup", setup)
    runpy.run_path(str(package / "setup.py"))
    share = tmp_path / "share/gt_control"
    (share / "scene").mkdir(parents=True)
    for file in dict(setup.call_args.kwargs["data_files"])["share/gt_control/scene"]:
        (share / "scene" / Path(file).name).write_bytes((package / file).read_bytes())
    monkeypatch.setattr(ov, "SCENE", tmp_path / "docs/scene")
    monkeypatch.setattr(ov, "get_package_share_path", lambda name: tmp_path / "share" / name)
    Fake().check("rack")


def test_시작할_때_한_번만_묻고_입력이_끊기면_움직이지_않음(tmp_path, monkeypatch):
    monkeypatch.setattr(ov.settings, "DATA_DIR", str(tmp_path))
    s = Fake()
    del s.ask
    r, w = os.pipe()
    os.write(w, b"\n")                    # 묻기 전에 미리 누른 Enter는 버린다
    s.show = lambda note: os.close(w)
    with os.fdopen(r) as stdin:
        monkeypatch.setattr(ov.sys, "stdin", stdin)
        with pytest.raises(Stop, match="입력"):
            s.run()
    assert not s.moves


def test_관절_한계를_넘는_자세는_고르지_않음():
    assert (np.abs(ov.RACK) <= LIMIT - 30).all()
    old = ("rack", (0, 160, 40), (80, -8))     # 5번 관절이 135.18도라 로봇이 거절했다
    assert not scene_scan.Planner(Fake().X, [old]).todo


@pytest.mark.parametrize("area, names", [("desk", ["책상"]), ("rack", ["걸이판"]), ("all", ["책상", "걸이판"])])
def test_고른_자리만_찍고_홈으로(area, names, tmp_path, monkeypatch):
    monkeypatch.setattr(ov.settings, "DATA_DIR", str(tmp_path))
    s = Fake()
    folder = Path(s.run(area))
    assert s.moves == ["이동: " + name for name in [*names, "홈포즈"]]
    assert s.ask.call_count == 1 and np.allclose(s.q, HOME)
    views = json.loads((folder / "views.json").read_text())["views"]
    assert len(views) == len(names)
    if "책상" in names:
        assert np.allclose(views[0]["joints"], ov.look_pose())
    for v in views:
        assert np.allclose(v["camera"], s.camera(v["joints"]))
        assert all((folder / (v["name"] + suffix)).is_file() for suffix in (".png", "_depth.png"))


def test_책상을_찍고_길이_막히면_멈춤(tmp_path, monkeypatch):
    monkeypatch.setattr(ov.settings, "DATA_DIR", str(tmp_path))
    s = Fake()
    look = s.look

    def shot(note):
        if s.moves:
            s.space.clear = Mock(return_value=False)
        return look(note)
    s.look = shot
    with pytest.raises(Stop, match="걸이판"):
        s.run()
    assert s.moves == ["이동: 책상"]


def test_걸이판_사진을_바로_세우고_원본_픽셀을_찾음():
    image = np.arange(30, dtype=np.uint8).reshape(2, 5, 3)
    up = ov.upright(image)
    assert np.array_equal(up, image[::-1, ::-1])
    for y, x in np.ndindex(up.shape[:2]):
        u, v = ov.original_pixel(x, y, up.shape)
        assert np.array_equal(up[y, x], image[v, u])


@pytest.mark.parametrize("area", ov.AREAS)
def test_공구를_쥐었으면_홈으로도_가지_않음(area):
    """렌치를 걸다 멈춘 채 홈으로 가면 고리가 후크에 걸린 채 끌려간다(12-29 길 계산)."""
    s = Fake()
    s.status = scene_scan.grip.GRIPPED
    with pytest.raises(Stop, match="쥐고"):
        s.run(area)
    s.robot.set_mode.assert_not_called()
    s.client.close.assert_called_once()
    assert not s.moves


@pytest.mark.parametrize("status", [scene_scan.grip.BUSY, 0b100])
def test_그리퍼_상태를_모르면_움직이지_않음(status):
    s = Fake()
    s.status = status
    with pytest.raises(scene_scan.grip.GripError):
        s.run("home")
    assert not s.moves
