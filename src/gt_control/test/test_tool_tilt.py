"""가상 작업장에서 조금 들어 무거운 쪽을 찾는다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import argparse
import json
import time

import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE, box
from test_tool_pick import SPOT, Sim, Slips, hammer

from gt_control.pick import tool_pick as tp
from gt_control.common import tool_shoot
from gt_control.measure import tool_tilt as tt
from gt_control.common.auto_calib import forward
from gt_control.measure.center_of_mass import gravity_torque, joint_lines
from gt_control.common.grasp import CLEAR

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
        self.options = argparse.Namespace(tool="hammer", weight_g=290.0, heavy="head", note="")
        self.rng, self.measured, self.reads, self.came = np.random.default_rng(1), [], 0, []

    def connect_torque(self):
        pass

    def move(self, width, force):
        super().move(width, force)
        self.taken, self.taken_q = self.q[5], self.q.copy()

    def heading(self):
        """들고 있는 공구가 지금 위에서 보아 향한 각(도). 잡은 뒤 손이 돈 만큼 공구도 돈다. J1이 돌아도 돈다(웹캠 앞으로 옮길 때)."""
        a, b = (tt.forward(q)[-1][:2, 0] for q in (self.taken_q, self.q))
        return self.deg + np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))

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
            a = np.radians(self.heading())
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
    monkeypatch.setattr(tt, "LIFT", 60.0)                    # 드는 높이 설정을 바꿔도 시험은 같은 높이로 한다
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


def test_치우침이_작으면_모른다고_함(tmp_path):
    TiltSim(90, 0.0).run(1)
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


@pytest.mark.parametrize("side", [1, -1])
def test_끝을_잡으면_긴_쪽이_지나가는_절반만_비면_됨(side):
    f = TiltSim(0, 0.04)
    f.q = tp.look_pose()
    f.world = [BENCH, box((375, 60, TABLE + 12), (190, 24, 24)), box((330, 60 + side * 160, TABLE + 25), (30, 30, 50))]
    _, dep, _ = f.look("")
    grip, z = np.array([330.0, 60.0]), TABLE + 24            # 긴 쪽은 x가 커지는 쪽으로 140mm
    line = f.project(f.camera(f.q), [[*(grip + d), z] for d in ((-50, -12), (140, -12), (140, 12), (-50, 12))])
    f.found = argparse.Namespace(outline=np.array(line), floor=TABLE, top=24.0, grasp=argparse.Namespace(point=tuple(grip)))
    f.scene = f.heights(dep, f.q), dep.shape, f.q
    assert "다른 물건" in f.sweep_blocked(side) and f.sweep_blocked(-side) == ""


def test_도는_방향을_관절로_계산함():
    for j6 in (30.0, -30.0):
        q = np.array([0, 0, 90, 0, 90, j6], float)
        before, after = (forward(v)[-1][:2, 0] for v in (q, q + (tt.half_turn(q) - q) / 4))
        assert np.sign(before[0] * after[1] - before[1] * after[0]) == tt.turn_way(q)
    assert tt.turn_way(np.array([0, 0, 90, 0, 90, 30.0])) == -tt.turn_way(np.array([0, 0, 90, 0, 90, -30.0]))


def test_도는_자리가_화면_밖이면_집지_않음():
    f = TiltSim(0, 0.04)
    _, dep, q = f.look("")
    f.scene = f.heights(dep, q), dep.shape, q
    f.found = argparse.Namespace(outline=np.array([[600, 5], [700, 5], [700, 40], [600, 40]]), floor=TABLE, top=20.0,
                                 grasp=argparse.Namespace(point=(370.0, 200.0)))
    assert "화면" in f.sweep_blocked(1)


def test_윤곽은_팔이_멈춘_뒤에_찍은_화면의_것만_씀(tmp_path):
    from gt_control.measure.tool_eyes import ToolEyes
    eyes = ToolEyes.__new__(ToolEyes)
    eyes.ready, eyes.proc = True, argparse.Namespace(poll=lambda: None)
    eyes.last = dict(shot=9.0, tools=[dict(outline=[[1, 1]])])
    waited = []

    def show(text):
        waited.append(text)
        if len(waited) == 3:
            eyes.last = dict(shot=11.0, tools=[dict(outline=[[5, 6], [7, 8]])])
    assert eyes.outlines(10.0, show)[0].tolist() == [[5, 6], [7, 8]] and len(waited) == 3
    eyes.proc = argparse.Namespace(poll=lambda: 1)
    with pytest.raises(tp.Stop, match="docker start"):
        eyes.outlines(12.0, show)


@pytest.mark.parametrize("j6", [-82.8, 97.0, 179.0, 0.0])
def test_손목은_관절_범위_안에서_돎(j6):
    q = tt.half_turn([0, 0, 90, 0, 90, j6])
    assert abs(q[5]) <= 180 and abs(q[5] - j6) == 180


def test_여러_번_모두_같은_자리에_아래에서_올라와_잼(tmp_path):
    f = TiltSim(30, 0.04)
    f.run(1)
    assert [round(m[1]) for m in f.measured] == [60, 60, 55, 55]    # 5mm 위에서 놓고 같은 높이로 올라간다
    for k in (0, 1):                                         # 돌리기 전끼리, 돌린 뒤끼리 같은 자세
        assert max(np.abs(m[2] - f.measured[k][2]).max() for m in f.measured[k::2]) < 0.01
    assert abs(abs(f.measured[0][2][5] - f.measured[1][2][5]) - 180) < 0.01
    assert f.log == [-150, 60, -55, 55, 90]
    assert CLEAR - 0.5 < f.lowest < 24
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_신호가_꺼지면_올라가고_기록하지_않음(tmp_path):
    f = TiltSim(30, 0.04, drop=True)
    f.run(1)
    assert f.log == [-150, 60, 90]
    assert not list(tmp_path.glob("*-tilt-*"))


@pytest.mark.parametrize("stuck", [True, False])
@pytest.mark.parametrize("when, log", [("들기", [30, 120]), ("재기", [60, 90]), ("돌리기", [60, 90]), ("내려놓기", [60, -28, 118])])
def test_놓치면_내려가지_않고_올라가고_기록하지_않음(tmp_path, when, log, stuck):
    """2026-12-28 실기: 폭 0.7mm로 닫힌 채 내려놓으러 가다 떨어진 몽키스패너를 눌렀다."""
    f = TiltSlips(30, 0.04)
    f.when, f.stuck = when, stuck
    f.run(1)
    assert np.abs(np.subtract(f.log, [-150, *log])).max() <= 1 and f.opening < 1
    assert f.stops == (when != "재기")
    assert not list(tmp_path.glob("*-tilt-*"))


def test_못_잡으면_들지_않음(tmp_path):
    f = TiltSim(30, 0.04)
    f.thing = 0.0
    f.run(1)
    assert f.log == [-150, 150]


def test_공구_위로_가면_기다리거나_돌지_않고_바로_잡음(tmp_path):
    f = TiltSim(30, 0.04)
    did, move, joint = [], f.move, f.start_joint
    f.move = lambda width, force: (did.append("오므리기" if width < f.opening else "벌리기"), move(width, force))
    f.start_joint = lambda goal, vel: (did.append("회전" if vel == tt.SPIN else "이동"), joint(goal, vel))
    measure = f.measure
    f.measure = lambda text: (did.append("재기"), measure(text))[1]
    f.run(1)
    first = did[:did.index("오므리기")]
    assert "재기" not in first and "회전" not in first and did.count("재기") == 4


def test_팔_자세가_다르면_판단하지_않음(tmp_path):
    f = TiltSim(30, 0.04)
    f.path = None
    f.found = argparse.Namespace(grasp=argparse.Namespace(point=(400.0, 50.0), handle_deg=30.0, head=True), middle=(400.0, 50.0), by_eye=False)
    rows = {k + t: np.tile([0.0, *((np.array(tp.HOME) if not t else tt.half_turn(tp.HOME)) + d),
                            *felt(np.array(tp.HOME, float), w, np.append(SPOT / 1000 + 0.03, 0.1))], (6, 1))
            for t in ("", tt.TURNED) for k, d, w in (("held", 0.1, 3.0), ("after", 0, 1e-3))}
    ok, _ = f.conclude("2026-12-28 12:00:00", rows, (24.0, 24.0))
    assert not ok and "자세" in result(tmp_path)[0]["verdict"]["why"]


class PointsSim(tt.Points, TiltSim):
    """무게중심이 공구 원점(SPOT)에서 머리 쪽으로 com(m)만큼 떨어진 290g 공구. 어디를 잡았는지에 따라 모멘트가 달라진다."""

    def __init__(self, deg, com, count=2, weight_g=290.0, **k):
        TiltSim.__init__(self, deg, 0.0, answers=("",) * (count + 1), **k)
        self.com, self.fail, self.grips, self.flips = com, (), 0, False
        self.options = argparse.Namespace(tool="hammer", weight_g=weight_g, heavy=None, note="", points=count, reach=40.0, at=None)

    def move(self, width, force):
        super().move(width, force)
        if self.got:
            a = np.radians(self.deg)
            self.off = self.com - float((np.array(self.posx()[:2]) - SPOT) @ [np.cos(a), np.sin(a)]) / 1000
            self.grips += 1
            self.got = self.grips not in self.fail


def summary(tmp_path):
    folder, = tmp_path.glob("*-points-hammer")
    return json.loads((folder / "meta.json").read_text(encoding="utf-8")), (folder / "result.md").read_text(encoding="utf-8")


def middle(f):
    """공구 원점에서 길이의 가운데까지, 머리 쪽으로(mm)"""
    a = np.radians(f.deg)
    return float((np.array(f.middle) - SPOT) @ [np.cos(a), np.sin(a)])


@pytest.mark.parametrize("deg", [0, 30, 200])
@pytest.mark.parametrize("com", [0.02, -0.02])
@pytest.mark.parametrize("weight_g", [290.0, None])
def test_두_곳을_잡아_무게중심을_찾음(tmp_path, deg, com, weight_g):
    f = PointsSim(deg, com, weight_g=weight_g)
    f.run()
    meta, text = summary(tmp_path)
    assert len(meta["points"]) == 2 and meta["head"] and "머리" in text
    assert np.ptp([p["offset"] for p in meta["points"]]) > 40
    assert abs(meta["center_mm"] - (com * 1000 - middle(f))) < 8
    assert len(list(tmp_path.glob("*-tilt-hammer"))) == 2 and np.abs(f.q - tp.HOME).max() < 0.1


def test_한_곳에서_잡지_못하면_무게중심을_말하지_않음(tmp_path):
    f = PointsSim(30, 0.02)
    f.fail = (1,)
    f.run()
    meta, text = summary(tmp_path)
    assert meta["center_mm"] is None and len(meta["points"]) == 1 and len(meta["lost"]) == 1 and "재지 못한 곳" in text


def test_다섯_곳(tmp_path):
    f = PointsSim(30, 0.02, count=5)
    f.run()
    meta, _ = summary(tmp_path)
    assert len(meta["points"]) == 5 and abs(meta["center_mm"] - (20 - middle(f))) < 8


def test_다음_점_전에_공구를_크게_옮기면_잡지_않음():
    f = PointsSim(30, 0.02)
    f.q = tp.look_pose()
    _, dep, q = f.look("")
    f.shots, f.goals, f.count = [f.look("")], [-40.0, 40.0], 2
    f.aim(dep, q)
    f.axis, f.middle = f.found.grasp.handle_deg, tuple(np.add(f.found.middle, [0, 60]))
    with pytest.raises(tp.Stop, match="옮겨졌"):
        f.aim(dep, q)
    assert f.path is None


class RealScreen(PointsSim):
    """화면 그리기와 손 감지는 진짜를 쓴다. 영상만 가상 작업장의 것이다."""
    show = tp.Pick.show

    def __init__(self, *a):
        super().__init__(*a)
        self.ros, self.pen, self.what, self.drawn, self.checked, self.seen = self, tool_shoot.Pen(), "", [], 0, None
        self.web = argparse.Namespace(lost=lambda: False, show=lambda img: self.drawn.append(img.shape))

    def frame(self):
        if self.seen is None or np.abs(self.seen[0] - self.q).max() > 0.01:    # 팔이 멈춰 있으면 다시 그리지 않는다
            self.seen = self.q.copy(), self.look("")[:2]
        return (time.monotonic(), *self.seen[1])            # 진짜 카메라처럼 늘 새 영상이다

    def blocked(self, dep):
        self.checked += 1
        return super().blocked(dep)

    def watch(self, go, left, limit, note):
        self.show(note)
        go()
        self.show(note)
        assert left()[0] < 0.5


def test_진짜_화면과_손_감지를_거쳐_두_곳을_잼(tmp_path):
    """2026-12-28 17:17 실기: blocked라는 이름이 겹쳐, 공구 위로 가기 시작하자마자 오류로 멈췄다."""
    f = RealScreen(0, 0.02)
    f.run()
    assert len(summary(tmp_path)[0]["points"]) == 2 and f.checked > 5 and f.drawn


@pytest.mark.parametrize("sim", [TiltSim, PointsSim])
def test_물려받은_함수를_값으로_덮어쓰지_않음(tmp_path, sim):
    f = sim(0, 0.02)
    f.run(1)
    real = tt.Points if sim is PointsSim else tt.Tilt
    assert [n for n in vars(f) if callable(getattr(real, n, None)) and not callable(vars(f)[n])] == []


P = tt.Point


@pytest.mark.parametrize("points, weight_g, center, word", [
    ([P(-40, 0.171, 0.05, 2.8), P(20, 0.0, 0.05, 2.8)], 290, 20, "구분하지 못"),
    ([P(20, 0.0, 0.05, 2.8), P(-40, 0.171, 0.05, 2.8)], None, 20, "구분하지 못"),
    ([P(-40, 0.03, 0.05, 2.8), P(20, 0.01, 0.05, 2.8)], 290, None, "구분하지 못"),
    ([P(-40, -0.1, 0.05, 2.8), P(20, 0.1, 0.05, 2.8)], 290, None, "반대"),
    ([P(-40, 0.3, 0.05, 2.8), P(20, 0.13, 0.05, 2.8)], 290, 66, "바깥"),
    ([P(-40, 0.171, 0.05, 1.0), P(20, 0.0, 0.05, 2.8)], 290, 20, "바닥에 닿"),
    ([P(-40, 0.171, 0.05, 2.8)], 290, None, "1곳")])
def test_잰_값들을_견줌(points, weight_g, center, word):
    got, said = tt.compare(points, weight_g)
    if center is None:
        assert got is None and word in " ".join(said)
    else:
        assert abs(got - center) < 1 and (word in " ".join(said)) == (word != "구분하지 못")


@pytest.mark.parametrize("sim", [TiltSim, PointsSim])
def test_check는_움직이지_않고_돌_자리가_안_보여도_잡을_곳을_보여_줌(sim, monkeypatch):
    f = sim(0, 0.02)
    f.answers, before, seen = ["", ""], f.q.copy(), []
    monkeypatch.setattr(f, "ask", lambda text, _: seen.append((f.path is not None, f.offset())) or "")
    f.sweep_blocked = lambda way: tt.UNSEEN
    f.check()
    assert np.array_equal(f.q, before) and f.log == [] and all(ok for ok, _ in seen)
    assert len(seen) == (2 if sim is PointsSim else 1)
    if sim is PointsSim:
        assert seen[0][1] < -30 and seen[1][1] > 10


@pytest.mark.parametrize("deg", [0, 200])
def test_정한_자리를_적은_차례대로_그대로_잡음(tmp_path, deg):
    f = PointsSim(deg, 0.02, count=3)
    f.options.at = [15.0, -10.0, -45.0]
    f.run()
    meta, _ = summary(tmp_path)
    assert np.allclose([p["offset"] for p in meta["points"]], [15, -10, -45], atol=2) and meta["at"] == [15, -10, -45]
    assert abs(meta["center_mm"] - (20 - middle(f))) < 8


def test_머리를_모르면_정한_자리로_가지_않음(monkeypatch):
    f = PointsSim(0, 0.02, count=1)
    f.options.at, f.answers = [15.0], ["", "q"]
    real = tt.find
    monkeypatch.setattr(tt, "find", lambda *a, **k: (lambda r: r._replace(grasp=r.grasp._replace(head=False)))(real(*a, **k)))
    f.run()
    assert f.log == [] and f.path is None


def test_자리를_정하는_명령():
    a = tt.parse(["run", "--at", "15", "30", "-20", "--tool", "steel-wrench", "--force", "40"])
    assert a.at == [15, 30, -20] and a.points == 3 and a.force == 40


def test_옮겨_가며_잴_곳():
    assert tt.goals(2, 40.0) == [-40, 40] and tt.goals(5, 40.0) == [-40, -20, 0, 20, 40]


@pytest.mark.parametrize("argv", [["run", "0"], ["run", "--tool", "a b"], ["run", "--force", "50"], ["run", "--clear", "0"], ["run", "--clear", "nan"], ["go"], ["run", "--points", "1"], ["run", "3", "--points", "2"],
                                  ["run", "--points", "2", "--heavy", "head"], ["run", "--reach", "90"], ["run", "--at", "15", "--points", "2"], ["run", "2", "--at", "15"], ["run", "--at", "95"], ["run", "--at", "nan"], ["run", "--at", *"123456"], ["run", "--weight-g", "0"]])
def test_잘못된_입력은_거절(argv):
    with pytest.raises(SystemExit):
        tt.parse(argv)
