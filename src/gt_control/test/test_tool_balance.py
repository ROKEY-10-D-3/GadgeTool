"""무게와 모양이 다른 가상 공구를 옮겨 잡아 무게중심을 찾는다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import argparse
import json

import cv2
import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE
from test_tool_pick import SPOT, hammer
from test_tool_tilt import G, TiltSim, felt, quick  # noqa: F401

from gt_control.measure import tool_balance as tb
from gt_control.measure import tool_known
from gt_control.pick import tool_pick as tp
from gt_control.measure.tool_tilt import Point

LONG = (-95.0, 95.0)          # 가상 공구의 양 끝(mm). SPOT이 가운데다


class BalanceSim(tb.Balance, TiltSim):
    """com: 무게중심(가운데에서 머리 쪽으로 mm). friction(Nm)보다 크게 기울면 손끝에서 돌아 무거운 쪽 끝이 바닥에 닿는다."""

    def __init__(self, com, grams=290.0, friction=0.05, deg=30.0, answers=None, fail=(), shape=None):
        TiltSim.__init__(self, deg, 0.0, answers=answers or ("",) * 9)
        self.world = [BENCH, *hammer(deg=deg, **shape or {})]
        self.thing = (shape or {}).get("width", 24.0)
        self.com, self.grams, self.friction, self.fail, self.spots = com, grams, friction, fail, []
        self.options = argparse.Namespace(tool="new", weight_g=None, heavy=None, note="", center=None)

    def move(self, width, force):
        super().move(width, force)
        if self.got:
            a = np.radians(self.deg)
            self.spots.append(float((np.array(self.posx()[:2]) - SPOT) @ [np.cos(a), np.sin(a)]))
            self.got = len(self.spots) not in self.fail

    def torque(self):
        out = np.array([0.25, -27.4, -27.6, 4.75, 0.22, 0.05]) + self.rng.normal(0, [0.02, 0.02, 0.07, 0.002, 0.02, 0.002])
        if self.status():
            weight, x = self.grams / 1000 * G, self.spots[-1]
            moment = weight * (self.com - x) / 1000
            if abs(moment) > self.friction:
                arm = (LONG[1] - x if moment > 0 else x - LONG[0]) / 1000
                weight -= (abs(moment) - self.friction) / arm
                moment = np.sign(moment) * self.friction
            a = np.radians(self.heading())
            at = np.append(np.array(self.posx()[:2]) / 1000, 0.1)
            out += felt(self.q, weight, at + moment / weight * np.array([np.cos(a), np.sin(a), 0]))
        return out


def summary(tmp_path):
    folder, = tmp_path.glob("*-balance-new")
    return json.loads((folder / "meta.json").read_text(encoding="utf-8")), (folder / "result.md").read_text(encoding="utf-8")


THIN = dict(width=16.0, thick=14.0, head=44.0)
FAT = dict(width=34.0, thick=30.0, head=80.0)


@pytest.mark.parametrize("com, grams, friction, deg, shape", [
    (30, 290, 0.05, 30, {}), (-25, 290, 0.05, 30, {}), (0, 290, 0.05, 200, {}), (25, 600, 0.08, 0, FAT),
    (-40, 600, 0.05, 30, FAT), (20, 180, 0.03, 30, THIN), (35, 900, 0.1, 120, FAT), (15, 290, np.inf, 90, THIN)])
def test_무게와_모양을_몰라도_무게중심을_찾음(tmp_path, com, grams, friction, deg, shape):
    f = BalanceSim(com, grams, friction, deg, shape=shape)
    f.run()
    meta, text = summary(tmp_path)
    assert abs(meta["center_mm"] - com) < 12 and abs(meta["felt_g"] - grams) < 0.15 * grams + 15
    assert meta["sure"] and 2 <= len(f.spots) <= tb.TRIES and "머리" in text
    assert min(abs(s - meta["center_mm"]) for s in f.spots) < 12      # 찾은 무게중심 근처를 실제로 잡아 보았다
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_끝내기를_누르면_잰_것까지_어림값으로_남김(tmp_path):
    f = BalanceSim(40, answers=["", "", "q"])
    f.run()
    meta, text = summary(tmp_path)
    assert len(f.spots) == 1 and not meta["sure"] and "어림값" in text


@pytest.mark.parametrize("fail", [(2,), (2, 3)])
def test_옮긴_곳에서_놓치면_건너뛰어_너머를_잡음(tmp_path, fail):
    f = BalanceSim(40, fail=fail)
    f.run()
    meta, _ = summary(tmp_path)
    assert len(meta["lost"]) == len(fail) and f.spots[2] > f.spots[1] + 5
    assert abs(meta["center_mm"] - 40) < 12 and len(f.spots) <= tb.TRIES


@pytest.mark.parametrize("com", [45, 60])
def test_머리가_넓어_못_잡는_쪽은_덜_옮기고_끝냄(tmp_path, com):
    """망치처럼 무게중심이 머리 가까이에 있으면, 그 너머는 그리퍼보다 넓어 잡을 수 없다."""
    f = BalanceSim(com, 600, 0.08, 0, shape=FAT)
    f.run()
    meta, text = summary(tmp_path)
    assert len(f.spots) <= tb.TRIES and max(f.spots) < 75
    assert abs(meta["center_mm"] - com) < 15 and np.abs(f.q - tp.HOME).max() < 0.1
    assert meta["sure"] or "어림값" in text


def test_공구가_안_보이면_그_자리를_포기하지_않음():
    f = BalanceSim(40)
    f.q = tp.look_pose()
    f.shots = [f.look("")]
    f.begin()
    f.goal, f.axis, f.moments = 20.0, 30.0, [point(0, 0.1, 290)]
    f.world = [BENCH]
    _, dep, q = f.look("")
    with pytest.raises(tp.Stop, match="솟은 물건"):
        f.aim(dep, q)
    assert f.goal == 20.0 and not f.barred and not f.done


def test_계속_놓치면_넓은_쪽을_다_잡아_본_뒤_반대쪽을_잡음(tmp_path):
    f = BalanceSim(40, fail=range(1, 9))
    f.run()
    turn = next(k for k in range(1, len(f.spots)) if f.spots[k] < f.spots[k - 1])
    assert 0 <= f.spots[0] <= tb.HOP + 3 and turn >= 3        # 가운데에서 시작해 머리(넓은 쪽)로 옮긴다
    assert all(a + 5 < b for a, b in zip(f.spots[:turn], f.spots[1:turn])) and f.spots[turn] < f.spots[0] - 5
    assert len(f.spots) <= tb.TRIES and not list(tmp_path.glob("*-balance-*"))


@pytest.mark.parametrize("way", [1, -1])
def test_못_재는_동안의_순서(way):
    f = BalanceSim(40)
    f.begin()
    x = np.arange(-100, 100.5, 0.5)
    f.first, f.wide_side = (x, np.full(len(x), 20.0)), way
    f.lost = [(0.0, "놓침")]
    seen = []
    for _ in range(9):
        f.lost.append((f.next_blind(), "놓침"))
        seen.append(f.lost[-1][0] * way)
        if f.next_blind() is None:
            break
    assert seen == [15, 30, 45, 60, -15, -30, -45, -60]
    f.lost, f.barred = [(0.0, "놓침"), (15.0 * way, "놓침")], [30.0 * way]
    assert f.next_blind() == -15.0 * way                          # 넓은 쪽이 막히면 반대쪽


@pytest.mark.parametrize("way", [1, -1])
def test_폭이_바뀌는_턱을_피함(way):
    """2026-12-28 실기: +9mm에서 들다가 폭이 20.9에서 17.2mm로 줄며 놓쳤다. 수평으로 들린 곳은 가는 목이었다."""
    f = BalanceSim(40)
    x = np.arange(-100, 100.5, 0.5)
    wide = np.where(x * way < 3, 25.0, 17.0) + np.where(x * way > 55, 70.0, 0.0)
    assert 13 <= way * f.even_spot((x, wide), 0.0, *sorted((0.0, 15.0 * way))) <= 15
    assert abs(f.even_spot((x, wide), 30.0 * way, *sorted((15.0 * way, 45.0 * way))) - 30 * way) < 1
    assert f.even_spot((x, wide), 80.0 * way, *sorted((75.0 * way, 85.0 * way))) == 80.0 * way     # 다 너무 넓으면 그대로 둔다


def test_처음에_한_번_놓쳐도_옮겨_잡아_찾음(tmp_path):
    f = BalanceSim(20, fail=(1,), shape=THIN)
    f.run()
    meta, _ = summary(tmp_path)
    assert abs(f.spots[1] - f.spots[0]) > 5 and abs(meta["center_mm"] - 20) < 12


def test_옮길_때마다_물어보고_공구가_옮겨졌으면_멈춤():
    f = BalanceSim(40)
    f.q = tp.look_pose()
    _, dep, q = f.look("")
    f.shots, f.moments, f.lost, f.fell, f.barred = [f.look("")], [], [], [], []
    f.aim(dep, q)
    f.first = f.widths(f.found, q)
    f.axis, f.middle, f.goal = f.found.grasp.handle_deg, tuple(np.add(f.found.middle, [0, 60])), 20.0
    with pytest.raises(tp.Stop, match="옮겨졌"):
        f.aim(dep, q)
    assert f.path is None


def point(offset, moment, grams):
    return Point(offset, moment, 0.05, grams / 1000 * G)


def test_오늘_실기의_값():
    """2026-12-28 스패너. +15는 머리 쪽, +30은 손잡이 쪽으로 기울었고 +22는 수평이었다."""
    a, b, c = point(-41, 0.106, 147), point(-20, 0.013, 174), point(22, -0.026, 285)
    assert tb.decide([b]).goal == 0                          # 기우는 힘이 작아도 한 곳만으로 끝내지 않는다
    assert tb.decide([a, b]).goal == 0 and not tb.decide([a, b]).checked[1]
    n = tb.decide([a, b, c])
    assert n.checked == (True, True) and abs(n.center - 22) < 18 and abs(n.weight / G * 1000 - 285) < 1


SPANNER = 206.0               # 2026-12-28 몽키 스패너 길이(mm)
FULL_G = 285.0                # 그 스패너가 온전히 들렸을 때 느껴진 무게(g)


def test_판단_웹캠으로_수평이면_확인된_균형():
    got = tb.call(point(22, -0.026, 285), FULL_G / 1000 * G, (1.0, -2.0), length=SPANNER)
    assert got.state == "balanced" and got.side == 0 and got.sure


def test_판단_웹캠도_저울도_없으면_확인되지_않은_균형():
    got = tb.call(point(22, -0.026, 285), FULL_G / 1000 * G)
    assert got.state == "balanced" and not got.sure and "확인하지 못함" in got.why
    assert tb.call(point(22, -0.026, 285), FULL_G / 1000 * G, weight_g=290).sure     # 저울 무게만큼 느껴지면 온전히 들린 것이다


def test_판단_2026_12_28_가짜_균형은_무게로_가림():
    """-20mm에서 기우는 힘이 0.013Nm로 작았지만 174g만 느껴졌다. 끝이 바닥에 닿은 것이다."""
    got = tb.call(point(-20, 0.013, 174), FULL_G / 1000 * G)
    assert got.state == "grounded" and got.side == 0 and not got.sure
    alone = tb.call(point(-20, 0.013, 174), 174 / 1000 * G, weight_g=290)  # 처음 잡은 곳이라 견줄 무게가 없어도 저울 무게로 가린다
    assert alone.state == "grounded" and alone.sure


def test_판단_2026_12_28_웹캠으로_끝이_바닥에_닿은_것을_가림():
    """20:01 webcam_tilt: 가운데에서 손잡이 쪽으로 19mm를 잡고 -20.1도. 화살표 쪽 끝까지 122mm라 19도면 바닥에 닿는다."""
    got = tb.call(point(-19, 0.01, 285), FULL_G / 1000 * G, (-20.1, -19.0), length=SPANNER)
    assert got.state == "grounded" and got.side == 1 and got.sure and "바닥에 닿았음" in got.why
    assert tb.call(point(-19, 0.01, 285), FULL_G / 1000 * G, (-20.1, -19.0)).state == "heavy"   # 길이를 모르면 닿았는지는 못 본다


def test_판단_토크로_무거운_쪽을_웹캠과_견줌():
    weight = FULL_G / 1000 * G
    same = tb.call(point(-41, 0.106, 285), weight, (-8.0, -6.0), length=SPANNER)
    assert same.state == "heavy" and same.side == 1 and same.sure
    other = tb.call(point(-41, 0.106, 285), weight, (8.0, 6.0), length=SPANNER)
    assert other.state == "heavy" and other.side == 1 and not other.sure and "다름" in other.why
    alone = tb.call(point(-41, 0.106, 285), weight)
    assert alone.state == "heavy" and alone.side == 1 and not alone.sure


def test_판단_토크가_작아도_웹캠으로_기울면_균형이_아님():
    got = tb.call(point(10, 0.02, 285), FULL_G / 1000 * G, (7.0, 9.0), length=SPANNER)
    assert got.state == "heavy" and got.side == -1 and not got.sure   # 화살표 쪽이 올라갔으니 반대쪽이 무겁다


@pytest.mark.parametrize("webcam, note", [((-5.0, 10.0), "서로 다름"), ((-1.0, None), "한 번만"), ((None, 2.0), "한 번만")])
def test_판단_웹캠을_믿을_수_없으면_토크만_씀(webcam, note):
    got = tb.call(point(22, -0.026, 285), FULL_G / 1000 * G, webcam, length=SPANNER)
    assert got.state == "balanced" and not got.sure and note in got.why


def test_판단_기준값이_webcam_tilt와_같음():
    from gt_control.measure import webcam_tilt
    assert (tb.LEVEL, tb.AGREE) == (webcam_tilt.TILTED, webcam_tilt.AGREE)


@pytest.mark.parametrize("lost, goal", [((), 40.0), ((40.0,), 55.0), ((14.0,), 40.0), ((40.0, 55.0), 70.0), ((40.0, 55.0, 70.0), 20.0), ((14.0, 40.0, 55.0, 70.0), None)])
def test_놓친_곳은_피함(lost, goal):
    got = tb.decide([point(-20, 0.05, 150), point(0, 0.12, 200)], lost).goal
    assert got == goal


def test_손가락이_못_들어가는_곳은_건너뛰지_않음():
    points = [point(-20, 0.05, 150), point(0, 0.12, 200)]
    assert tb.decide(points, (), (40.0,)).goal == 20.0 and tb.decide(points, (30.0,), (50.0,)).goal == 45.0
    assert tb.decide(points, (30.0,), (40.0,)).goal == 15.0


def test_2026_12_28_두_번_놓치고_일찍_끝난_실기():
    """-36mm에서 184g만 느끼고 -5mm에서 놓쳤다. 앞쪽(-20mm)만 다시 잡다가 끝났고, 무게중심이 있는 너머는 잡지 않았다."""
    a = point(-36, 0.056, 184)
    assert abs(tb.decide([a]).goal + 5) < 0.1
    assert abs(tb.decide([a], [-5]).goal - 10) < 0.1
    assert abs(tb.decide([a], [-5, 10]).goal - 25) < 0.1


@pytest.mark.parametrize("cut, moved", [((0, 0), 0), ((20, 0), 10), ((0, 14), -7), ((12, 4), 4)])
def test_윤곽_끝이_빠져도_같은_자리를_앎(cut, moved):
    """끝이 빠지면 윤곽의 가운데가 반대쪽으로 밀린다."""
    x = np.arange(-100, 100.5, 0.5)
    wide = np.where(x < 10, 26.0, 18.0) + np.where(x > 45, 30.0, 0.0)
    keep = (x >= -100 + cut[0]) & (x <= 100 - cut[1])
    assert abs(tb.slide((x[keep] - moved, wide[keep]), (x, wide)) - moved) <= 1
    assert abs(tb.slide((x + moved, wide), (x[keep], wide[keep])) + moved) <= 1


@pytest.mark.parametrize("grown", [False, True])
def test_도중에_윤곽이_짧아지거나_길어져도_가운데가_그대로(tmp_path, grown):
    """처음과 다른 길이로 보여도 잡은 자리를 같은 기준으로 센다. 결과는 가장 길게 본 윤곽이 기준이다."""
    class Cut(BalanceSim):
        looks = 0

        def look(self, note):
            shot = super().look(note)
            self.looks += 1
            whole = tp.find(shot[1], self.K, self.camera(shot[2]), self.table, shot[2], self.roi)
            flat = tp.to_plane(whole.outline, self.K, self.camera(shot[2]), whole.floor + whole.top)
            a = np.radians(self.deg)
            along = (flat - SPOT) @ [np.cos(a), np.sin(a)]
            self.outlines = [whole.outline[along > -75] if (len(self.moments) > 0) != grown else whole.outline]
            return shot
    f = Cut(20, shape=THIN)                                  # 빠진 끝이 낮아야 다른 물건으로 보지 않는다
    f.run()
    meta, _ = summary(tmp_path)
    assert abs(meta["center_mm"] - 20) < 12 and meta["sure"]
    assert max(v[0] for v in meta["lengths"]) - min(v[0] for v in meta["lengths"]) > 10


def test_처음에는_가운데에서_머리_쪽으로_조금_옮겨_잡음():
    f = BalanceSim(40)
    f.q = tp.look_pose()
    f.shots = [f.look("")]
    f.begin()
    _, dep, q = f.look("")
    f.aim(dep, q)
    assert f.wide_side == 1 and -3 <= f.offset() <= tb.HOP + 3


@pytest.mark.parametrize("toward, near", [("head", 30.0), ("arrow", None)])
def test_등록된_공구면_등록된_무게중심부터_잡음(monkeypatch, toward, near):
    """2026-12-29 14:21 실기: 등록된 몽키로 알아보고도 +14mm부터 잡다 놓쳤다. 등록된 무게중심이 있으면 거기부터 잡는다.
    머리 쪽 기준으로 등록되지 않았으면 방향을 믿을 수 없어 전처럼 가운데 근처부터 잡는다."""
    item = dict(id="hammer_01", kind="hammer", length_mm=190, width_mm=44, weight_g=290, center_mm=30.0, center_toward=toward)
    monkeypatch.setattr(tb, "load", lambda: ([item], []))
    monkeypatch.setattr(tb, "identify", lambda *a: tool_known.Match("known", "hammer", 0.9, item, ""))
    monkeypatch.setattr(tb, "kind_of", lambda *a: {"hammer": 0.9})
    f = BalanceSim(30)
    f.options.ask = True
    f.q = tp.look_pose()
    f.shots = [f.look("")]
    f.begin()
    f.named_seen = [(None, "hammer", {"hammer": 0.9})]
    _, dep, q = f.look("")
    f.aim(dep, q)
    if near is None:
        assert -3 <= f.offset() <= tb.HOP + 3
    else:
        assert abs(f.offset() - near) <= 3 and f.wide_side == 1


def test_미끄러지면_무엇을_하다_그랬는지_남김(monkeypatch):
    said = []
    monkeypatch.setattr(tb, "note", said.append)
    f = BalanceSim(40)

    def slip(self):
        if self.held is not None and self.now_doing.startswith("재는 중"):
            raise tp.Dropped("공구를 놓쳤습니다(폭 27.0mm -> 18.1mm).")

    def stuck(self):
        raise tp.Stop("공구가 손가락에서 미끄러져 멈췄습니다")
    monkeypatch.setattr(tb.Tilt, "check_held", slip)
    monkeypatch.setattr(tb.Tilt, "rise_empty", stuck)
    with pytest.raises(tp.Stop, match="미끄러져"):
        f.run()
    assert len(said) == 1 and "27.0mm -> 18.1mm" in said[0] and "하던 일: 재는 중" in said[0]


def test_윤곽을_여러_번_찾아_빠진_곳을_메움():
    def box(x0, x1):
        return np.array([[x0, 300], [x1, 300], [x1, 340], [x0, 340]], np.int32)

    class Eyes:
        shots = [box(400, 600), box(440, 640), box(420, 610)]
        asked = 0

        def outlines(self, after, show):
            self.asked += 1
            return [self.shots[self.asked - 1], box(100, 200)]

        def close(self):
            pass
    f = BalanceSim(40)
    f.q, f.eyes = tp.look_pose(), Eyes()
    f.look("")
    assert f.eyes.asked == tb.SHOTS == 3 and len(f.outlines) == 2
    spans = sorted((v[:, 0].min(), v[:, 0].max()) for v in f.outlines)
    assert np.allclose(spans, [(100, 200), (400, 640)], atol=2)


def test_둘레에_물건이_보이면_그_자리를_포기하지_않고_다시_물음(monkeypatch):
    f = BalanceSim(40)
    f.begin()
    f.goal, f.axis, f.moments = 20.0, 30.0, [point(0, 0.1, 290)]

    def blocked(self, dep, q):
        raise tp.Stop("들고 돌릴 때 공구가 지나갈 자리에 다른 물건이 있습니다. 치워 주세요.")
    monkeypatch.setattr(tb.Tilt, "aim", blocked)
    with pytest.raises(tp.Stop, match="지나갈 자리"):
        f.aim(None, None)
    assert f.goal == 20.0 and not f.barred and not f.done


def test_잘못된_입력은_거절():
    assert tb.parse(["run", "--tool", "new", "--center", "22"]).center == 22
    for argv in (["run", "--tool", "새것"], ["run", "--weight-g", "0"], ["run", "--at", "3"]):
        with pytest.raises(SystemExit):
            tb.parse(argv)


def test_실기만큼_흔들려도_무게중심을_찾음():
    """+22mm를 세 번 잰 실기에서 모멘트는 0.025Nm, 무게는 3g쯤 흔들렸다. 무게는 넉넉히 12g으로 시험한다."""
    rng, wrong, tries = np.random.default_rng(3), [], []
    for _ in range(300):
        com, x, weight, points = rng.uniform(-50, 50), rng.uniform(-10, 10), 0.29 * G, []
        for _ in range(tb.TRIES):
            m, w, hold = weight * (com - x) / 1000, weight, rng.uniform(0.02, 0.12)
            if abs(m) > hold:
                w, m = weight - (abs(m) - hold) / ((95 - np.sign(m) * x) / 1000), np.sign(m) * hold
            points.append(Point(x, m + rng.normal(0, 0.025), 0.05, w + rng.normal(0, 0.12)))
            n = tb.decide(points)
            if n.goal is None:
                break
            x = float(np.clip(n.goal, -85, 85))
        wrong.append(abs(n.center - com))
        tries.append(len(points))
    assert np.median(wrong) < 6 and np.percentile(wrong, 90) < 14 and np.mean(tries) < 5


def test_새로_쓰는_이름이_물려받은_이름과_겹치지_않음():
    """2026-12-28: reach와 blocked라는 이름이 물려받은 것과 겹쳐 오류가 났다."""
    import inspect
    import re
    mine = set(re.findall(r"self\.(\w+)(?:, self\.\w+)* = \[\]", inspect.getsource(tb.Balance))) | {"moments", "lost", "fell", "barred", "heads", "goal", "axis", "middle", "next", "spot", "aim_near", "first", "moved_by", "sizes", "widths", "now_doing", "even_spot", "start_spot", "next_blind", "wide_side", "known_spot", "said_known"}
    for c in tb.Balance.__mro__[1:-1]:
        used = set(vars(c)) | set(re.findall(r"self\.(\w+)", inspect.getsource(c)))
        assert not mine & used, c


def judged(*rows):
    """(잡은 곳, 모멘트, 느껴진 g, 웹캠 기울기) -> climb에 넣을 (Point, Call)"""
    out = []
    for at, moment, grams, deg in rows:
        p = point(at, moment, grams)
        top = max(g for _, _, g, _ in rows) / 1000 * G
        out.append((p, tb.call(p, top, (deg, deg), length=SPANNER)))
    return out


def test_웹캠_처진_쪽으로_토크_크기만큼_옮김():
    n = tb.climb(judged((0, 0.03, 285, -6.0)))               # 화살표 쪽이 처짐, 거리는 0.03Nm / 무게
    p = point(0, 0.03, 285)
    assert abs(n.goal - 0.03 / p.weight * 1000) < 1e-6


def test_기운_각이_달라도_토크가_같으면_같은_거리():
    a, b = (tb.climb(judged((0, 0.03, 285, deg))).goal for deg in (-6.0, -15.0))
    assert a > 0 and abs(a - b) < 1e-6


def test_토크가_크면_더_멀리_옮김():
    a, b = (tb.climb(judged((0, m, 285, -6.0))).goal for m in (0.02, 0.06))
    assert 0 < a < b <= tb.STEP[1]


def test_토크와_웹캠이_다르면_웹캠이_본_쪽으로_토크_크기만큼():
    n = tb.climb(judged((0, -0.03, 285, -10.0)))             # 토크는 반대쪽, 웹캠으로는 화살표 쪽이 처짐
    p = point(0, -0.03, 285)
    assert n.goal is not None and abs(n.goal - 0.03 / p.weight * 1000) < 1e-6


def test_높이_들고_재면_많이_기울어도_바닥에_닿았다고_보지_않음():
    p = point(-19, 0.01, 285)
    assert tb.call(p, p.weight, (-20.1, -20.1), length=SPANNER).state == "grounded"           # 40mm만 들면 닿는다
    assert tb.call(p, p.weight, (-20.1, -20.1), length=SPANNER, lift=170.0).state == "heavy"  # 웹캠 앞 보는 자리


def test_끝이_바닥에_닿았으면_더_크게_옮김():
    n = tb.climb(judged((-19, 0.01, 285, -20.1)))            # 2026-12-28 20:01: 화살표 쪽 끝이 바닥에 닿음
    assert n.goal is not None and n.goal - (-19) >= tb.STEP[0]


def test_처진_쪽이_바뀌면_사이에서_기우는_힘이_0인_곳을_잡음():
    n = tb.climb(judged((0, 0.03, 285, -6.0), (20, -0.026, 285, 5.0)))
    assert n.goal is not None and 8 < n.goal < 13 and n.checked == (True, True)


def test_좁혀지면_끝냄():
    n = tb.climb(judged((10, 0.004, 285, -4.0), (16, -0.004, 285, 4.0)))
    assert n.goal is None and 12 < n.center < 14


def test_웹캠으로_수평이면_끝냄_못_재면_토크에_맡김():
    assert tb.climb(judged((11, 0.0, 285, 0.5))).goal is None
    p = point(11, 0.0, 285)
    assert tb.climb([(p, tb.call(p, p.weight))]) is None     # 웹캠이 없으면 토크 방식(decide)으로 정한다


def test_놓친_곳은_건너뛰고_손가락이_못_들어가는_곳_앞에서_멈춤():
    n = tb.climb(judged((0, 0.03, 285, -6.0)), lost=[10])
    assert n.goal >= 10 + tb.HOP - 1e-6
    assert tb.climb(judged((0, 0.03, 285, -6.0)), walls=[10]).goal is None


def asking(f, monkeypatch, items=(), match=None):
    """등록된 공구인지 묻는 흐름을 켠 가상 작업. match를 주면 크기 판단을 그것으로 바꾼다(크기 판단은 test_tool_known에서 본다)."""
    f.options.ask, f.asked = True, []
    monkeypatch.setattr(tb, "load", lambda: (list(items), []))
    if match is not None:
        monkeypatch.setattr(tb, "identify", lambda *a: match)
    ask = f.ask
    f.ask = lambda text, note, *a: (f.asked.append(note), ask(text, note, *a))[1]
    return f


def test_등록되지_않은_공구는_물어보고_아니라면_잡지_않음(tmp_path, monkeypatch):
    f = asking(BalanceSim(30, answers=["", "", ""]), monkeypatch)
    f.run()
    assert "공구 등록을 진행할까요?" in f.asked and f.spots == [] and not list(tmp_path.glob("*-balance-*"))
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_등록하겠다고_하면_무게중심을_찾음(tmp_path, monkeypatch):
    f = asking(BalanceSim(30, answers=["", "", "y"] + [""] * 9), monkeypatch)
    f.run()
    meta, _ = summary(tmp_path)
    assert len(f.spots) >= 2 and abs(meta["center_mm"] - 30) < 12


ITEM = dict(id="wrench_01", kind="wrench", length_mm=190, width_mm=24)


@pytest.mark.parametrize("weight, friction, answer, fewest, most", [
    (290, np.inf, None, 1, 1),                      # 무게가 같으면 한 번 들고 끝낸다
    (420, 0.05, "", 2, 2),                          # 처음엔 기울어 가벼워 넘기고, 수평인 곳에서 다르다고 묻는다. 아니라면 끝낸다
    (420, 0.05, "y", 3, tb.TRIES),                  # 새로 등록하면 이어서 찾는다
    (290, 0.05, None, 2, tb.TRIES)])                # 기울어 가볍게 느껴져도 다르다고 하지 않고, 다음 곳에서 맞으면 끝낸다
def test_크기가_같은_등록_공구는_무게로_확인(tmp_path, monkeypatch, weight, friction, answer, fewest, most):
    item = dict(ITEM, weight_g=weight)
    known = tb.identify.__globals__["Match"]("known", "wrench", 0.9, item, "크기가 같음")
    f = asking(BalanceSim(30, friction=friction, answers=["", "", ""] + ([answer] if answer is not None else []) + [""] * 9),   # 둘레, 첫 집기, 두 번째 집기 다음에 묻는다
               monkeypatch, [item], known)
    f.run()
    assert "공구 등록을 진행할까요?" not in f.asked
    assert ("새로 등록할까요?" in f.asked) == (answer is not None)
    assert fewest <= len(f.spots) <= most and np.abs(f.q - tp.HOME).max() < 0.1
    assert f.match is None                          # 무게로 확인을 마쳤다


@pytest.mark.parametrize("name, saved", [("", "new_01"), ("my-spanner", "my-spanner"), ("나쁜 이름", "new_01")])   # YOLO가 못 보면 --tool 이름(new)이 종류
def test_등록하면_끝난_뒤_이름을_묻고_파일로_남김(tmp_path, monkeypatch, name, saved):
    monkeypatch.setattr(tool_known, "ITEMS", str(tmp_path / "tools"))
    f = asking(BalanceSim(30, answers=["", "", "y"] + [""] * 12), monkeypatch)
    real = f.ask
    f.ask = lambda text, note, *a: name if note == "등록 이름" else real(text, note, *a)
    f.run()
    item = json.loads((tmp_path / "tools" / f"{saved}.json").read_text(encoding="utf-8"))
    meta, _ = summary(tmp_path)
    assert item["center_mm"] == round(meta["center_mm"], 1) and item["sure"] and not item["in_db"]
    assert abs(item["weight_g"] - 290) < 60 and item["center_toward"] == "head" and item["from_head_mm"] > 0
    assert item["record"].endswith("-balance-new") and item["force_n"] == f.force


def test_묻지_않으면_등록_파일을_남기지_않음(tmp_path, monkeypatch):
    monkeypatch.setattr(tool_known, "ITEMS", str(tmp_path / "tools"))
    f = BalanceSim(30)
    f.run()
    assert not (tmp_path / "tools").exists()


class HoleSim(BalanceSim):
    """손잡이에 구멍이 뚫린 가상 망치. 컬러 사진에 공구를 어둡게, 구멍을 책상 색으로 그린다. hole: (가운데에서 머리 쪽 mm, 지름 mm)"""

    def __init__(self, *a, hole=None, **k):
        super().__init__(*a, **k)
        self.hole = hole

    def look(self, note):
        _, dep, q = super().look(note)
        C, z = self.camera(q), dep.astype(float)
        v, u = np.mgrid[0:720, 0:1280]
        ray = np.stack([(u - 640) / 910, (v - 360) / 910, np.ones(u.shape)], -1)
        height = (ray * z[..., None]) @ C[2, :3] + C[2, 3]
        bgr = np.full((720, 1280, 3), 200, np.uint8)
        bgr[(z > 0) & (height > TABLE + 3)] = 60
        if self.hole:
            a = np.radians(self.deg)
            at = np.linalg.inv(C) @ [*(np.array(SPOT) + self.hole[0] * np.array([np.cos(a), np.sin(a)])), TABLE + self.thing, 1]
            spot = np.zeros((720, 1280), np.uint8)
            cv2.circle(spot, (int(910 * at[0] / at[2] + 640), int(910 * at[1] / at[2] + 360)), int(self.hole[1] / 2 * 910 / at[2]), 1, -1)
            bgr[spot > 0] = 200
            hole = spot > 0                                  # 깊이로도 구멍 너머 책상이 보이게 한다
            dep = dep.copy()
            dep[hole] = np.round((TABLE - C[2, 3]) / (ray[hole] @ C[2, :3])).astype(dep.dtype)
        self.bgr = bgr
        return bgr, dep, q


@pytest.mark.parametrize("hole, answers, way", [
    ((-60, 10.0), {}, "hole"),                                  # 찾은 구멍이 맞다
    ((-60, 10.0), {"구멍이 맞나요?": "n", "어떻게 걸까요?": ""}, None),   # 구멍이 아니라고 하면 거는 방법을 묻는다
    (None, {"어떻게 걸까요?": "h"}, "head"),                      # 구멍이 없으면 머리를 걸친다
    (None, {}, None)])                                          # Enter면 나중에 정한다
def test_등록하면_구멍과_거는_값도_남김(tmp_path, monkeypatch, hole, answers, way):
    monkeypatch.setattr(tool_known, "ITEMS", str(tmp_path / "tools"))
    f = asking(HoleSim(30, answers=["", "", "y"] + [""] * 12, hole=hole), monkeypatch)
    real = f.ask
    f.ask = lambda text, note, *a: (f.asked.append(note), answers[note])[1] if note in answers else real(text, note, *a)
    f.run()
    item = json.loads((tmp_path / "tools" / "new_01.json").read_text(encoding="utf-8"))
    h = item["hang"]
    assert h["way"] == way and ("구멍이 맞나요?" in f.asked) == (hole is not None)
    assert ("어떻게 걸까요?" in f.asked) == (way != "hole")
    if way == "hole":
        assert abs(h["hole"] - 10) < 2 and abs(h["hole_at_mm"] + 60) < 5 and h["confirmed"]
        assert h["grip"] == pytest.approx(abs(item["center_mm"] - h["hole_at_mm"]), abs=0.11) and h["grip_from"] == "hole_center"
        assert list(tmp_path.glob("*-balance-new/hole.png"))       # 사람이 보고 답할 사진
    if way == "head":
        assert h["grip"] == item["from_head_mm"] and h["grip_from"] == "head_end"
