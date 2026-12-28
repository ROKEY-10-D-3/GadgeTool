"""가상 작업장에서 조금 들어 무거운 쪽을 찾는다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import argparse
import json

import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE, box
from test_tool_pick import SPOT, Sim, Slips, hammer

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

    def __init__(self, deg, off, friction=np.inf, drift=0.0, drop=False, stick=0.0, answers=("", "", "")):
        Sim.__init__(self, [BENCH, *hammer(deg=deg)], list(answers))
        self.deg, self.off, self.friction, self.drift, self.drop, self.stick = deg, off, friction, drift, drop, stick
        self.options = argparse.Namespace(tool="hammer", weight_g=290.0, heavy="head", note="", force=20)
        self.rng, self.measured, self.reads, self.came = np.random.default_rng(1), [], 0, []

    def connect_torque(self):
        pass

    def move(self, width, force):
        super().move(width, force)
        self.taken = self.q[5]

    def torque(self):
        self.reads += 1
        bias = np.array([0.25, -27.4, -27.6, 4.75, 0.22, 0.05]) + self.drift * (len(self.measured) - 1)
        out = bias + self.rng.normal(0, [0.02, 0.02, 0.07, 0.002, 0.02, 0.002])
        if self.status():
            weight, moment = 0.29 * G, 0.29 * G * self.off
            if abs(moment) > self.friction:                  # 손끝에서 돌아 무거운 쪽 끝이 10cm 앞 바닥에 닿음
                weight -= (abs(moment) - self.friction) / 0.1
                moment = np.sign(moment) * self.friction
            out[4] += self.stick                             # 공구를 든 동안 J5에만 생기는 마찰 오차
            a = np.radians(self.deg + self.q[5] - self.taken)
            at = np.append(np.array(self.posx()[:2]) / 1000, 0.1)
            out += felt(self.q, weight, at + moment / weight * np.array([np.cos(a), np.sin(a), 0]))
        return out

    def measure(self, text):
        self.measured.append((text, self.log[-1], self.q.copy()))
        if self.held is not None and self.drop:
            self.got = False
        return super().measure(text)


class TiltSlips(Slips, TiltSim):
    def measure(self, text):
        if self.held is not None and self.when == "재기":
            self.lose()
        return super().measure(text)

    def start_joint(self, goal, vel):
        super().start_joint(goal, vel)
        if self.held is not None and self.when == "돌리기":
            self.lose()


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
@pytest.mark.parametrize("friction", [np.inf, 0.08])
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


@pytest.mark.parametrize("stick", [0.1, -0.1])
@pytest.mark.parametrize("off, side", [(0.03, "head"), (-0.03, "handle")])
def test_든_동안_생긴_오차는_돌려_재면_빠짐(tmp_path, off, side, stick):
    """2026-12-28 14:54 실기: 머리 쪽으로 기울었는데 J5의 오차 때문에 손잡이 쪽이라고 했다."""
    TiltSim(30, off, stick=stick).run(1)
    v = result(tmp_path)[0]
    assert v["side"] == side and abs(v["verdict"]["pair"][0] - v["verdict"]["pair"][1]) > 0.15


@pytest.mark.parametrize("at, word", [((370, 190), "다른 물건"), ((700, 60), "")])
def test_도는_자리에_물건이_있으면_집지_않음(tmp_path, at, word):
    f = TiltSim(0, 0.04, answers=("", "", "q"))
    f.world.append(box((*at, TABLE + 25), (30, 30, 50)))
    f.run(1)
    assert (f.log == []) == bool(word)


def test_도는_자리가_화면_밖이면_집지_않음():
    f = TiltSim(0, 0.04)
    _, dep, q = f.look("")
    f.found = argparse.Namespace(outline=np.array([[600, 5], [700, 5], [700, 40], [600, 40]]), floor=TABLE, top=20.0,
                                 grasp=argparse.Namespace(point=(370.0, 200.0)))
    with pytest.raises(tp.Stop, match="화면"):
        f.clear_around(dep, q)


@pytest.mark.parametrize("j6", [-82.8, 97.0, 179.0, 0.0])
def test_손목은_관절_범위_안에서_돎(j6):
    q = tt.half_turn([0, 0, 90, 0, 90, j6])
    assert abs(q[5]) <= 180 and abs(q[5] - j6) == 180


def test_여러_번_모두_같은_자리에_아래에서_올라와_잼(tmp_path):
    f = TiltSim(30, 0.04)
    f.run(1)
    assert [round(m[1]) for m in f.measured] == [60] * 6
    for k in (0, 1):                                         # 돌리기 전끼리, 돌린 뒤끼리 같은 자세
        assert max(np.abs(m[2] - f.measured[k][2]).max() for m in f.measured[k::2]) < 0.01
    assert abs(abs(f.measured[0][2][5] - f.measured[1][2][5]) - 180) < 0.01
    assert f.log == [-150, 60, -60, 60, -60, 60, 90]
    assert CLEAR - 0.5 < f.lowest < 24
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_신호가_꺼지면_올라가고_기록하지_않음(tmp_path):
    f = TiltSim(30, 0.04, drop=True)
    f.run(1)
    assert f.log == [-150, 60, -60, 60, 90]
    assert not list(tmp_path.glob("*-tilt-*"))


@pytest.mark.parametrize("stuck", [True, False])
@pytest.mark.parametrize("when, log", [("들기", [30, 120]), ("재기", [60, 90]), ("돌리기", [60, 90]), ("내려놓기", [60, -30, 120])])
def test_놓치면_내려가지_않고_올라가고_기록하지_않음(tmp_path, when, log, stuck):
    """2026-12-28 실기: 폭 0.7mm로 닫힌 채 내려놓으러 가다 떨어진 몽키스패너를 눌렀다."""
    f = TiltSlips(30, 0.04)
    f.when, f.stuck = when, stuck
    f.run(1)
    assert np.abs(np.subtract(f.log, [-150, 60, -60, *log])).max() <= 1 and f.opening < 1
    assert f.stops == (when != "재기")
    assert not list(tmp_path.glob("*-tilt-*"))


def test_못_잡으면_들지_않음(tmp_path):
    f = TiltSim(30, 0.04)
    f.thing = 0.0
    f.run(1)
    assert f.log == [-150, 60, -60, 150]


def test_팔_자세가_다르면_판단하지_않음(tmp_path):
    f = TiltSim(30, 0.04)
    f.path = None
    f.found = argparse.Namespace(grasp=argparse.Namespace(point=(400.0, 50.0), handle_deg=30.0, head=True), middle=(400.0, 50.0))
    rows = {k + t: np.tile([0.0, *((np.array(tp.HOME) if not t else tt.half_turn(tp.HOME)) + d),
                            *felt(np.array(tp.HOME, float), w, np.append(SPOT / 1000 + 0.03, 0.1))], (6, 1))
            for t in ("", tt.TURNED) for k, d, w in (("before", 0, 1e-3), ("held", 0.1, 3.0), ("after", 0, 1e-3))}
    ok, _ = f.conclude("2026-12-28 12:00:00", rows, (24.0, 24.0))
    assert not ok and "자세" in result(tmp_path)[0]["verdict"]["why"]


@pytest.mark.parametrize("argv", [["run", "0"], ["run", "--tool", "a b"], ["run", "--force", "50"], ["run", "--clear", "0"], ["run", "--clear", "nan"], ["go"]])
def test_잘못된_입력은_거절(argv):
    with pytest.raises(SystemExit):
        tt.parse(argv)
