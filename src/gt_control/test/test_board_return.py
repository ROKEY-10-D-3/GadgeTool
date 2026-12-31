"""board_return: 가상 작업장에서 망치를 찾아 집고 거는 것까지 돌려 본다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import os
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE, render
from test_tool_pick import Sim, Slips, hammer

from gt_control.rack import board_return as br
from gt_control.rack import hang
from gt_control.pick import tool_pick as tp
from gt_control.common.auto_calib import forward
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import HOME

SCENE = os.path.join(os.path.dirname(__file__), "scene")


class SimReturn(br.Return, Sim):
    ask = Sim.ask
    drop = got = False
    clients = {}

    def __init__(self, *a, hung=(), **kw):
        Sim.__init__(self, *a, **kw)
        self.track, self.opened = [], None
        self.setup("hammer", [2, 3], SCENE, hung)

    def start_spline(self, path, seconds):
        assert 2 <= len(path) <= 100
        self.track += list(path)
        self.q = np.array(path[-1])

    def start_joint(self, goal, vel):
        super().start_joint(goal, vel)
        if self.drop and self.held:                      # 옮기다가 떨어뜨린다
            self.got = False

    def move(self, width, force):
        if self.track and self.opened is None:           # 걸고 벌리는 순간
            self.opened, self.got = self.q.copy(), False
            self.opening = width
            return
        super().move(width, force)

    def width(self):
        return self.opening if self.opened is not None else super().width()


@pytest.mark.parametrize("module, name, args", [(tp, "Pick", []), (br, "Return", ["hammer", "2", "3"])])
def test_기본값과_같은_roi를_직접_주면_안_넓힘(monkeypatch, module, name, args):
    p = Mock()
    monkeypatch.setattr(module, name, lambda cfg: p)
    monkeypatch.setattr(module.settings, "load", dict)
    monkeypatch.setattr("signal.signal", lambda *_: None)
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    for extra in ([], ["--roi", "160,60,960,580"]):
        monkeypatch.setattr("sys.argv", [name, "check", *args, *extra])
        module.main()
        assert p.roi == tp.ROI and p.widen == (not extra)


def test_컬러에서_막히면_같은_사진으로_다시_찾지_않음(monkeypatch):
    p = object.__new__(br.Return)
    p.camera, p.K, p.table = lambda _: None, None, TABLE
    p.hole, p.bgr = dict(size=22), object()
    blocked = tp.Blocked("손가락이 내려갈 자리에 다른 물건이 있습니다.")
    ring = Mock(side_effect=blocked)
    monkeypatch.setattr(tp, "find_ring", ring)
    p.tool, p.hooks = {"way": "hole"}, [(8, np.zeros(3), "bent")]
    with pytest.raises(tp.Blocked) as error:
        p.aim(None, None)
    assert error.value is blocked
    ring.assert_called_once()


def test_다시_찾을_때_상자를_그리지_않음():
    p = object.__new__(br.Return)
    p.go = False
    p.path, p.aim, p.ask = [], Mock(), Mock(side_effect=["r", "q"])

    def look(note):
        img = p.paint(np.zeros((720, 1280, 3), np.uint8))
        assert not img.any()
        return None, None, None

    p.look = look
    assert not p.search(None, None)


def world(deg=-90.0):
    return [BENCH, *hammer(at=np.array([400.0, 40.0]), deg=deg, width=18.0, thick=20.0)]


@pytest.mark.parametrize("deg", [-90.0, 90.0])
def test_찾아서_집고_걸고_홈으로_옴(deg):
    f = SimReturn(world(deg), answers=[""], thing=18.0)
    assert f.run() is True and not f.seen                 # 한 번만 물었으면 걸린 것을 본 사람이 없다
    assert np.abs(f.q - HOME).max() < 0.1 and not f.answers
    a = np.radians(deg)
    end = np.array([400.0, 40.0]) + 95 * np.array([np.cos(a), np.sin(a)])        # 진짜 머리 끝
    assert abs(np.linalg.norm(end - f.found.grasp.point) - (br.TALL + br.GRIP)) < 8
    # 놓는 순간 머리 밑면이 두 후크의 가운데 위 조금 높은 곳에 있다
    tool = {**f.tool, "width": f.found.grasp.width, "grip": np.linalg.norm(end - f.found.grasp.point) - br.TALL}
    spot = hang.held(f.opened, tool, f.camera_up)[:3, 3]
    off = spot - np.mean([h[1] for h in f.hooks], 0)
    assert abs(off @ f.rack.r) < 3 and 0 < off @ f.rack.u - hang.ROD / 2 < 14
    assert forward(f.opened)[-1][:3, 2] @ f.rack.n < -0.98


def around(f):
    """집으러 가기부터 홈까지 관절이 도는 합계와, 한 번에 가장 많이 도는 관절의 각도"""
    legs = [f.path, [f.path[-1], *(s.q for s in f.steps)], f.back]
    return hang.turned(np.vstack(legs)), max(np.abs(np.diff(p, axis=0)).sum(0).max() for p in legs)


@pytest.mark.parametrize("deg, less", [(-90.0, True), (90.0, False)])
def test_훨씬_덜_돌_때만_카메라를_아래로_둔다(monkeypatch, deg, less):
    """12-31 사용자: 카메라를 그렇게 볼 필요가 없는데 고집하느라 관절이 많이 돈다."""
    found = []
    for keep in (True, False):
        f = SimReturn(world(deg), answers=[""], thing=18.0)
        f.home_first = True
        if keep:
            f.easiest = lambda q: None                       # 예전처럼 처음 찾은 길
        assert f.run() is True and np.abs(f.q - HOME).max() < 0.1
        found.append((f.camera_up, *around(f)))
    (up, before, _), (now_up, after, most) = found
    assert up and now_up != less
    if less:
        assert after < before * hang.WORTH and most < 120
    else:
        assert after == pytest.approx(before, abs=5)


def test_덜_도는_길도_부딪히면_쓰지_않는다(monkeypatch):
    f = SimReturn(world(), answers=[""], thing=18.0)
    f.home_first, fits = True, f.fits
    f.fits = lambda above, down: f.camera_up and fits(above, down)       # 아래로 두는 길은 모두 막혔다
    assert f.run() is True and f.camera_up


def test_화면을_보며_맞추는_공구는_위를_먼저_쓴다():
    f = SimReturn(world())
    assert not f.looking()
    f.go = False
    assert f.looking()                                       # 단계마다 사람이 화면을 본다
    f.go, f.tool = True, {**f.tool, "shape": "ring"}
    assert f.looking()                                       # 맞춘 거리(nudge)는 카메라가 위일 때 잰 것이다


def test_반납도_단계마다_확인():
    f = SimReturn(world(), thing=18.0)
    f.go, f.ask = False, Mock(return_value="")
    assert f.run() and f.seen
    assert [c.args[1] for c in f.ask.call_args_list] == [
        "둘레를 비우고 홈포즈로", "볼 자리로", "잡을 곳을 보세요", "공구 위로", "손가락 벌리기", "내려가기",
        "잡기", "들어 올리기", "후크 앞으로", "걸기", "내려 걸기", "손가락 벌리기", "뒤로 빠지기", "홈포즈로"]


def test_반납_전에_쥐고_있으면_움직이지_않음():
    f = SimReturn(world())
    f.got = True
    with pytest.raises(Stop, match="비어"):
        f.run()
    assert not f.moves and not f.log and f.got


def test_든_채_떨어뜨리면_멈춤():
    f = SimReturn(world(), answers=[""] * 5, thing=18.0)
    f.drop = True
    with pytest.raises(Stop, match="놓쳤"):
        f.run()
    assert not f.track                                   # 걸이판 쪽으로 밀어 넣지 않는다


def test_못_잡으면_걸러_가지_않음():
    f = SimReturn(world(), answers=[""] * 5, thing=0.0)
    with pytest.raises(Stop, match="잡지 못"):
        f.run()
    assert not f.track


def test_폭이_다른_공구를_잡으면_놓고_올라옴():
    f = SimReturn(world(), answers=[""], thing=28.0)
    with pytest.raises(Stop, match="아닙니다"):
        f.run()
    assert not f.track and f.held is None and f.opening == f.found.grasp.open_to and f.log[-1] > 0


@pytest.mark.parametrize("answers", [["q"], ["", "q"], ["", "", "q"]])
def test_그만두면_집지_않고_멈춤(answers):
    f = SimReturn(world(), answers=answers, thing=18.0)
    f.go = False
    assert f.run() is False
    assert not f.log and np.allclose(f.q, br.look_pose() if len(answers) == 3 else HOME) and not f.answers


def test_머리에_바짝_잡으면_걸_수_없음(monkeypatch):
    monkeypatch.setattr(hang, "TURNS", (0,))
    monkeypatch.setattr(hang, "BEFORE", (20.0,))
    f = SimReturn(world(), thing=18.0)
    f.from_head, f.q = br.TALL + 30.0, br.look_pose()
    f.begin()
    with pytest.raises(Stop):
        f.aim(f.look("")[1], f.q)
    assert f.steps is None


def test_망치와_렌치만_받음():
    f = SimReturn(world())
    f.setup("wrench", [1], SCENE)
    assert f.hole == {"size": 22.6, "grip": 62.0, "thick": 7.0} and f.from_head is None
    f.setup("hammer", [2, 3], SCENE)
    assert f.hole is None and f.from_head == br.TALL + br.GRIP
    with pytest.raises(Stop, match="이미"):
        f.setup("hammer", [2, 3], SCENE, [("wrench", [2])])


def wrench(at=np.array([400.0, 40.0]), deg=-90.0, hole=22.0, thick=7.0, rest=5.0, floor=TABLE):
    """양 끝에 고리가 달린 렌치. at은 큰 구멍 가운데. 양 끝은 받침(rest mm)에 얹힌다."""
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    z = floor + rest + thick / 2
    other = at + R[:2, :2] @ [-150, 0]
    handle = (np.array([*((at + other) / 2), z]), R, np.array([120, 13, thick]) / 2)
    out = [handle, *ring(at, R, hole, z, thick), *ring(other, R, 16.0, z, thick)]
    for x in (-150, 0):                                             # 양쪽 고리 밑의 받침
        out.append((np.array([*(at + R[:2, :2] @ [x, 0]), floor + rest / 2]), R, np.array([20, 20, rest]) / 2))
    return out


LAYOUT1 = os.path.join(SCENE, "../../../../docs/scene/layout1")


class SimWrench(SimReturn):
    def __init__(self, *a, scene=SCENE, hook=1, hung=(("hammer", [2, 3]),), **kw):
        Sim.__init__(self, *a, **kw)
        self.track, self.opened = [], None
        self.setup("wrench", [hook], scene, list(hung))


@pytest.mark.parametrize("deg, scene, hook", [(-90.0, SCENE, 1), (90.0, SCENE, 1), (-90.0, LAYOUT1, 8), (90.0, LAYOUT1, 8)])     # 1차 배치에서 렌치는 망치(5+6번) 아래 8번
def test_렌치는_구멍을_찾아_구멍에서_grip만큼_떨어진_곳을_잡고_건다(deg, scene, hook):
    at = np.array([400.0, 40.0 if deg < 0 else 200.0])             # 손잡이가 상자 안에 들어오게
    hung = [("hammer", [2, 3])] if scene == SCENE else []          # 1차 배치는 빈 걸이판에서 시작한다
    f = SimWrench([BENCH, *wrench(at, deg)], answers=[""] * 5, thing=13.0, scene=scene, hook=hook, hung=hung)
    assert f.run() is True
    assert np.abs(f.q - HOME).max() < 0.1
    x, y, d = f.found.hole
    assert np.hypot(x - at[0], y - at[1]) < 3 and abs(d - 22.6) < 0.35 * 22.6
    assert abs(np.linalg.norm(at - f.found.grasp.point) - f.tool["grip"]) < 5   # 구멍에서 62mm 떨어진 손잡이
    # 놓는 순간 구멍 가운데가 1번 후크 막대 위에 있다
    tool = {**f.tool, "width": f.found.grasp.width, "grip": float(np.linalg.norm(at - f.found.grasp.point))}
    spot = hang.held(f.opened, tool, f.camera_up)[:3, 3]
    off = spot - f.hooks[0][1]
    assert abs(off @ f.rack.r) < 3


def test_구멍이_안_보이면_집지_않음():
    world = [BENCH, wrench()[0], *wrench()[-2:]]                                  # 링이 없는 손잡이와 받침
    f = SimWrench(world, answers=["q"], thing=13.0)
    assert f.run() is False
    assert not f.log


def test_배치_이름으로_1차_배치를_고름():
    from gt_control.rack.hang_run import scene_dir
    assert os.path.samefile(scene_dir("layout1"), LAYOUT1)
    f = SimReturn(world())
    f.setup("wrench", [8], scene_dir("layout1"))
    assert f.hooks[0][0] == "11행 13-14열"
    with pytest.raises(Stop, match="1~8번"):
        f.setup("wrench", [9], LAYOUT1)


def test_받침_없는_렌치는_lowest를_낮추면_찾아서_건다():
    at = np.array([400.0, 40.0])
    world = [BENCH, *wrench(at, -90.0, rest=0.0)[:-2]]                  # 책상에 바로 누운 7mm 렌치
    f = SimWrench(world, answers=["q"], thing=13.0)
    assert f.run() is False                                          # 기본 8mm로는 못 본다
    f = SimWrench(world, answers=[""] * 5, thing=13.0)
    f.min_rise, f.clear = 4.0, 1.0
    assert f.run() is True
    x, y, d = f.found.hole
    assert np.hypot(x - at[0], y - at[1]) < 3


def ring(center, R, hole, z, thick, side=7.0):
    """구멍 지름 hole인 고리. 상자 8개"""
    out = []
    for x, y, size in ((0, (hole + side) / 2, (hole + 2 * side, side, thick)), (0, -(hole + side) / 2, (hole + 2 * side, side, thick)),
                       ((hole + side) / 2, 0, (side, hole, thick)), (-(hole + side) / 2, 0, (side, hole, thick))):
        out.append((np.array([*(center + R[:2, :2] @ [x, y]), z]), R, np.array(size) / 2))
    c = np.sqrt(0.5)
    R = R @ np.array([[c, -c, 0], [c, c, 0], [0, 0, 1]])             # 모서리를 막아 구멍을 팔각형으로. 네모는 같은 폭의 원보다 넓게 재진다
    for x, y in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        out.append((np.array([*(center + R[:2, :2] @ [x, y] * (hole + side) / 2), z]), R, np.array([side if x else hole * 0.42, hole * 0.42 if x else side, thick]) / 2))
    return out


def two_rings(at=np.array([400.0, 120.0]), deg=0.0, thick=7.0, floor=TABLE):
    """양 끝에 고리가 있는 렌치. at은 큰 구멍(22.6) 가운데, 다른 끝은 작은 구멍(18.8). 책상에 바로 눕는다"""
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    z, far = floor + thick / 2, 117.0
    other = at + R[:2, :2] @ [-far, 0]
    handle = (np.array([*(at + R[:2, :2] @ [-far / 2, 0]), z]), R, np.array([far - 36.0, 13.0, thick]) / 2)
    return [handle, *ring(at, R, 22.6, z, thick), *ring(other, R, 18.8, z, thick)]


class ColorWrench(SimWrench):
    """컬러 사진도 그린다: 책상 200, 공구 120 (구멍 안은 책상이 보인다)"""
    def look(self, note):
        bgr, dep, q = super().look(note)
        tool = render(self.camera(self.q), self.parts, step=2) > 0
        bgr = bgr.copy()
        bgr[tool] = 120
        self.bgr = bgr
        return bgr, dep, q


@pytest.mark.parametrize("deg", [0.0, pytest.param(180.0, marks=pytest.mark.xfail(reason="이 자리의 180도 렌치는 안전한 길을 못 찾아 집지 않고 멈춘다"))])
def test_받침_없는_렌치는_컬러로_큰_고리를_찾아_건다(deg):
    at = np.array([400.0 if deg == 0 else 300.0, 120.0])                 # 잡을 곳이 상자 가운데 가까이 오게
    parts = two_rings(at, deg)
    f = ColorWrench([BENCH, *parts], answers=[""] * 5, thing=13.0)
    f.parts, f.clear = parts, 1.0
    assert f.run() is True
    x, y, d = f.found.hole
    assert np.hypot(x - at[0], y - at[1]) < 3                                  # 작은 고리가 아니라 큰 고리
    assert f.found.top >= f.tool["thick"]                                     # 깊이로 낮게 보여도 등록 두께로 잡는다
    assert abs(np.linalg.norm(at - f.found.grasp.point) - f.tool["grip"]) < 5


def test_컬러에_공구가_없으면_깊이로_찾음():
    f = ColorWrench([BENCH, *wrench()], answers=[""] * 5, thing=13.0)
    f.parts = []                                                              # 컬러에는 아무것도 안 보인다
    assert f.run() is True                                                    # 받침 위 렌치는 깊이로 찾는다


def test_렌치는_높이지_않고_30도_기울여_건다():
    at = np.array([400.0, 120.0])
    parts = two_rings(at, 0.0)
    f = ColorWrench([BENCH, *parts], answers=[""] * 5, thing=13.0, scene=LAYOUT1, hook=8, hung=[("hammer", [5, 6])])
    f.parts, f.clear = parts, 1.0
    assert f.run() is True
    assert f.high == 0 and f.lean == 30
    lean = [np.degrees(np.arcsin(np.clip(s.tool[:3, 2] @ f.rack.u, -1, 1))) for s in f.steps if s.name in ("밀어 넣기", "내려 걸기")]
    assert lean[0] == pytest.approx(30, abs=0.5) and lean[-1] == pytest.approx(0, abs=0.5)
    f.setup("hammer", [5, 6], LAYOUT1)
    assert f.high == br.UP


def test_다른_공구와_섞여_있어도_렌치를_고른다():
    at = np.array([400.0, 120.0])
    parts, other = two_rings(at, 0.0), hammer(at=np.array([330.0, -40.0]), deg=0.0, width=18.0, thick=20.0)
    f = ColorWrench([BENCH, *parts, *other], answers=[""] * 5, thing=13.0, scene=LAYOUT1, hook=8, hung=[])
    f.parts, f.clear = [*parts, *other], 1.0
    assert f.run() is True
    assert np.hypot(f.found.hole[0] - at[0], f.found.hole[1] - at[1]) < 3
    f = ColorWrench([BENCH, *other, *hammer(at=np.array([400.0, 120.0]), deg=0.0, width=18.0, thick=20.0)], answers=["q"], thing=13.0, scene=LAYOUT1, hook=8, hung=[])
    f.parts = other + hammer(at=np.array([400.0, 120.0]), deg=0.0, width=18.0, thick=20.0)
    assert f.run() is False and not f.log                       # 렌치가 없으면 다른 공구를 집지 않는다


class FakeEyes:
    def __init__(self, f, *names):
        self.f, self.names, self.asked = f, names, 0

    def see(self, bgr):
        """그린 공구마다 이름과 윤곽을 준다"""
        self.asked += 1
        out = []
        for name, parts in self.names:
            m = (render(self.f.camera(self.f.q), parts, step=2) > 0).astype(np.uint8)
            out.append((name, 0.9, max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)))
        return out

    def close(self):
        pass


def test_YOLO가_렌치라고_본_것에서만_구멍을_찾는다():
    at = np.array([400.0, 120.0])
    mine, same = two_rings(at, 0.0), two_rings(np.array([400.0, -10.0]), 0.0)        # 모양이 같은 것이 둘. YOLO만 가릴 수 있다
    f = ColorWrench([BENCH, *mine, *same], answers=[""] * 5, thing=13.0, scene=LAYOUT1, hook=8, hung=[])
    f.parts, f.clear = [*mine, *same], 1.0
    f.eyes = FakeEyes(f, ("wrench", mine), ("monkey_wrench", same))
    assert f.run() is True and f.eyes.asked >= 2
    assert np.hypot(f.found.hole[0] - at[0], f.found.hole[1] - at[1]) < 3


def test_YOLO가_렌치를_못_찾으면_집지_않는다():
    parts = two_rings(np.array([400.0, 120.0]), 0.0)
    f = ColorWrench([BENCH, *parts], answers=[""], thing=13.0, scene=LAYOUT1, hook=8, hung=[])
    f.parts, f.eyes = parts, FakeEyes(f, ("monkey_wrench", parts))
    with pytest.raises(Stop):
        f.run()
    assert f.eyes.asked and not f.log


def test_다시_찍을_때_YOLO가_꺼지면_사람에게_묻는다():
    class Once(FakeEyes):
        def see(self, bgr):
            if self.asked:
                raise br.NoEyes("꺼짐")
            return super().see(bgr)

    parts = two_rings(np.array([400.0, 120.0]), 0.0)
    f = ColorWrench([BENCH, *parts], answers=["", "q"], thing=13.0, scene=LAYOUT1, hook=8, hung=[])
    f.parts, f.clear, f.eyes = parts, 1.0, Once(f, ("wrench", parts))
    assert f.run() is False and not f.log and not f.answers


def test_YOLO가_꺼지면_구멍_크기로_고른다():
    class Dead(FakeEyes):
        def see(self, bgr):
            raise br.NoEyes("꺼짐")

    parts = two_rings(np.array([400.0, 120.0]), 0.0)
    f = ColorWrench([BENCH, *parts], answers=[""] * 5, thing=13.0, scene=LAYOUT1, hook=8, hung=[])
    f.parts, f.clear, f.eyes = parts, 1.0, Dead(f)
    assert f.run() is True and f.eyes is None


def test_다시_찍어_공구가_움직였으면_집지_않음(monkeypatch):
    p = object.__new__(br.Return)
    p.found, p.aim, p.ask = object(), Mock(), Mock()
    p.look = Mock(return_value=(None, "새 사진", "새 자세"))
    monkeypatch.setattr(br, "same_tool", Mock(return_value=False))
    with pytest.raises(Stop, match="움직였습니다"):
        p.search("사진", "자세")
    assert p.aim.call_args_list == [(("사진", "자세"),), (("새 사진", "새 자세"),)]
    p.ask.assert_not_called()


@pytest.mark.parametrize("deg", [0.0, 90.0])
def test_집기_전에_집을_손_방향_그대로_바로_위에서_다시_봄(deg):
    at = np.array([400.0, 120.0])
    parts = two_rings(at, deg)
    f = ColorWrench([BENCH, *parts], answers=[""] * 5, thing=13.0, scene=LAYOUT1, hook=8, hung=[])
    f.parts, f.clear, f.eyes, f.close_look = parts, 1.0, FakeEyes(f, ("wrench", parts)), True
    seen, look = [], f.look
    f.look = lambda note: (seen.append((note, f.camera(f.q))), look(note))[1]
    assert f.run() is True and f.closer
    note, C = seen[-1]
    assert "가까이" in note and br.NEAR_LOOK[0] - 5 < C[2, 3] - f.table < br.NEAR_LOOK[-1] + 40
    assert np.linalg.norm(C[:2, 3] - f.found.middle) < 25                          # 공구 바로 위
    F = hang.forward(f.path[-1])[-1][:3, 0]
    assert abs(F @ (C @ np.linalg.inv(f.X))[:3, 0]) > 0.99                         # 집을 때와 같은 손 방향
    assert np.hypot(f.found.hole[0] - at[0], f.found.hole[1] - at[1]) < 3


def test_카메라가_손잡이를_넓게_재도_등록한_폭보다_더_오므린다(monkeypatch):
    """12-30 16:48 실기: 망치 손잡이를 28mm로 재서 16mm까지만 오므려 꽉 물지 못했다."""
    f = SimReturn(world(), answers=[""])
    seen = tp.Pick.find

    def wide(self, dep, q):
        found = seen(self, dep, q)
        return found._replace(grasp=found.grasp._replace(width=28.0, close_to=18.0))
    monkeypatch.setattr(tp.Pick, "find", wide)
    _, dep, q = f.look("")
    assert f.find(dep, q).grasp.close_to <= f.tool["width"] - 8


@pytest.mark.parametrize("stuck, left", [(True, 5.9), (False, 0.7)])
def test_들어_올리다_미끄러지면_도로_놓고_빈손으로_올라온다(stuck, left):
    """12-30 17:04 실기: 렌치가 11.9 -> 5.9mm로 미끄러지자 문 채로 멈춰 give_task를 다시 켜야 했다."""
    class Slippery(Slips, SimReturn):
        pass
    f = Slippery(world(), answers=[""], thing=18.0)
    f.when, f.stuck, f.left_width = "들기", stuck, left
    with pytest.raises(Stop, match="잡지 못했습니다.*미끄러짐"):
        f.run()
    assert f.held is None and not f.track and f.width() > 30
    assert abs(f.posx()[2] - (f.z + tp.ABOVE)) < 1


@pytest.mark.parametrize("home_first", [True, False])
def test_길을_비워_둔다고_했으면_사진에_잠깐_잡힌_것으로_포기하지_않는다(monkeypatch, home_first):
    """12-30 17:03 실기: 망치. 처음에는 길이 나왔는데 1초 뒤 사진에서 길이 막혔다며 건너뛰었다."""
    f = SimReturn(world(), answers=[""], thing=18.0)
    f.home_first = home_first
    f.confirm = False
    _, dep, q = f.look("")
    f.shots = [(None, dep, q)]
    monkeypatch.setattr(tp.Space, "clear", lambda *a, **k: False)
    if home_first:
        f.aim(dep, q)
        assert f.path is not None
        f.others = [(forward(f.path[-1])[-1][:3, 3][None], 30.0)]
        assert not f.open_way(f.path)                    # 걸려 있는 줄 아는 공구는 그대로 피한다
    else:
        with pytest.raises(Stop, match="비어 있는지"):
            f.aim(dep, q)
