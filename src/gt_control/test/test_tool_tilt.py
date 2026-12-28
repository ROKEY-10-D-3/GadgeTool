"""가상 작업장에서 조금 들어 무거운 쪽을 찾는다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import argparse
import json

import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE
from test_tool_pick import SPOT, Sim, hammer

from gt_control import tool_pick as tp
from gt_control import tool_tilt as tt
from gt_control.auto_calib import forward
from gt_control.center_of_mass import gravity_torque, joint_lines
from gt_control.grasp import CLEAR

G = 9.80665


def felt(q, weight, center, sign=-1.0):
    """center(m)에 걸린 무게를 관절 센서가 느끼는 값. 실제 로봇은 무게를 들면 값이 작아졌다."""
    axes, points = joint_lines(forward(q))
    return sign * gravity_torque(axes, points, weight, center)


class TiltSim(tt.Tilt, Sim):
    """무게중심이 잡은 곳에서 화살표(머리) 쪽으로 off(m)만큼 떨어진 290g 공구"""

    def __init__(self, deg, off, friction=np.inf, drift=0.0, drop=False, answers=("", "", "")):
        Sim.__init__(self, [BENCH, *hammer(deg=deg)], list(answers))
        self.deg, self.off, self.friction, self.drift, self.drop = deg, off, friction, drift, drop
        self.options = argparse.Namespace(tool="hammer", weight_g=290.0, heavy="head", note="", force=20)
        self.rng, self.measured, self.reads, self.came = np.random.default_rng(1), [], 0, []

    def connect_torque(self):
        pass

    def torque(self):
        self.reads += 1
        bias = np.array([0.25, -27.4, -27.6, 4.75, 0.22, 0.05]) + self.drift * (len(self.measured) - 1)
        out = bias + self.rng.normal(0, [0.02, 0.02, 0.07, 0.002, 0.02, 0.002])
        if self.status():
            weight, moment = 0.29 * G, 0.29 * G * self.off
            if abs(moment) > self.friction:                  # 손끝에서 돌아 무거운 쪽 끝이 10cm 앞 바닥에 닿음
                weight -= (abs(moment) - self.friction) / 0.1
                moment = np.sign(moment) * self.friction
            a = np.radians(self.deg)
            at = np.append(np.array(self.posx()[:2]) / 1000, 0.1)
            out += felt(self.q, weight, at + moment / weight * np.array([np.cos(a), np.sin(a), 0]))
        return out

    def measure(self, text, holding=False):
        self.measured.append((text, self.log[-1], self.q.copy()))
        if holding and self.drop:
            self.got = False
        return super().measure(text, holding)


@pytest.fixture(autouse=True)
def quick(tmp_path, monkeypatch):
    monkeypatch.setattr(tp.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(tt.torque_log, "OUT", tmp_path)
    monkeypatch.setattr(tp, "note", lambda _: None)
    for k, v in dict(SETTLE=0.0, SECONDS=0.15, RATE=200.0).items():
        monkeypatch.setattr(tt, k, v)


def result(tmp_path):
    folder, = tmp_path.glob("*-tilt-hammer")
    return json.loads((folder / "meta.json").read_text(encoding="utf-8")), (folder / "result.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("deg", [0, 45, 90, 180, 270])
@pytest.mark.parametrize("off, side", [(0.04, "head"), (-0.04, "handle")])
@pytest.mark.parametrize("friction", [np.inf, 0.05])
def test_공구가_어느_방향이든_무거운_쪽을_찾음(tmp_path, deg, off, side, friction):
    f = TiltSim(deg, off, friction)
    f.run(1)
    meta, text = result(tmp_path)
    assert meta["head"] and meta["side"] == side
    assert ("맞음" if side == "head" else "틀림") in text
    if friction == np.inf:
        assert abs(meta["verdict"]["weight"] / G - 0.29) < 0.05
        assert abs(meta["verdict"]["moment"] / G / 0.29 - off) < 0.01
    else:
        assert meta["verdict"]["weight"] / G < 0.29


@pytest.mark.parametrize("off, drift", [(0.0, 0.0), (0.03, 0.12)])
def test_치우침이_작거나_빈손_값이_많이_바뀌면_모른다고_함(tmp_path, off, drift):
    TiltSim(90, off, drift=drift).run(1)
    meta, _ = result(tmp_path)
    assert meta["side"] is None and meta["verdict"]["why"]


def test_세_번_모두_같은_자리에_아래에서_올라와_잼(tmp_path):
    f = TiltSim(30, 0.04)
    f.run(1)
    assert [round(m[1]) for m in f.measured] == [15, 15, 15]
    assert max(np.abs(m[2] - f.measured[0][2]).max() for m in f.measured) < 0.01
    assert f.log == [-150, 15, -15, 15, -15, 15, 135]
    assert CLEAR - 0.5 < f.lowest < 24
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_놓치면_벌린_뒤_올라가고_기록하지_않음(tmp_path):
    f = TiltSim(30, 0.04, drop=True)
    f.run(1)
    assert f.log == [-150, 15, -15, 15, 135] and f.opening > 40
    assert not list(tmp_path.glob("*-tilt-*"))


def test_못_잡으면_들지_않음(tmp_path):
    f = TiltSim(30, 0.04)
    f.thing = 0.0
    f.run(1)
    assert f.log == [-150, 15, -15, 150]


def test_팔_자세가_다르면_판단하지_않음(tmp_path):
    f = TiltSim(30, 0.04)
    f.path = None
    f.found = argparse.Namespace(grasp=argparse.Namespace(handle_deg=30.0, head=True))
    rows = {k: np.tile([0.0, *(np.array(tp.HOME) + d), *felt(np.array(tp.HOME, float), w, np.append(SPOT / 1000 + 0.03, 0.1))], (6, 1))
            for k, d, w in (("before", 0, 1e-3), ("held", 0.1, 3.0), ("after", 0, 1e-3))}
    ok, _ = f.conclude("2026-12-28 12:00:00", rows, (24.0, 24.0))
    assert not ok and "자세" in result(tmp_path)[0]["verdict"]["why"]


@pytest.mark.parametrize("argv", [["run", "0"], ["run", "--tool", "a b"], ["run", "--force", "50"], ["go"]])
def test_잘못된_입력은_거절(argv):
    with pytest.raises(SystemExit):
        tt.parse(argv)
