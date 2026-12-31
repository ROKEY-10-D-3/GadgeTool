"""holder_take: 가상 꽂이에 기대 선 공구를 찍어 재고, 뽑아서 건네는 것까지 돌려 본다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import os

import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE, box, render
from test_tool_pick import Sim

from gt_control.holder import holder_plan, holder_put, holder_take
from gt_control.pick import tool_give
from gt_control.common.auto_calib import forward
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import HOME, TCP_LENGTH

SCENE = os.path.join(os.path.dirname(__file__), "../../../docs/scene")
SLOTS = holder_plan.load(SCENE)[0]
WIDTH = 24.0


def holder():
    """꽂이의 벽들"""
    a, b = SLOTS[2], SLOTS[1]
    x0, x1 = a.center[0] - a.inner[0] / 2, b.center[0] + b.inner[0] / 2
    (_, y, z), deep = a.center, a.inner[1]
    tall, mid = z - TABLE, (a.center[0] + a.inner[0] / 2 + b.center[0] - b.inner[0] / 2) / 2
    out = [box(((x0 + x1) / 2, y + s * (deep / 2 + 5), TABLE + tall / 2), (x1 - x0 + 20, 10, tall)) for s in (-1, 1)]
    return out + [box((x, y, TABLE + tall / 2), (10, deep, tall)) for x in (x0 - 5, mid, x1 + 5)]


def leaning(name, back, aside):
    """(진짜 자리, 여덟모 기둥 손잡이와 날)"""
    s = holder_plan.leaning(SLOTS[holder_put.PLACE[name]], holder_put.LENGTH[name], WIDTH, back, aside)
    x = np.cross([0.0, 1.0, 0.0], s.up)
    x /= np.linalg.norm(x)
    y, out = np.cross(s.up, x), []
    for a in np.radians([0, 45, 90, 135]):
        u = np.cos(a) * x + np.sin(a) * y
        R = np.stack([u, np.cross(s.up, u), s.up], 1)
        out.append((s.top - s.up * 42.5, R, np.array([WIDTH / 2, WIDTH / 2 * np.tan(np.pi / 8), 42.5])))
    length = holder_put.LENGTH[name] - 85
    return s, [*out, (s.top - s.up * (85 + length / 2), R, np.array([5, 5, length / 2]))]


class SimTake(holder_take.Take, Sim):
    ask = Sim.ask
    clients = {}
    got = False
    slip_at = None

    def __init__(self, name, back=15.0, aside=0.0, answers=("",), other=None):
        self.real, parts = leaning(name, back, aside)
        self.handles = [parts[:4], *([leaning(other, 15.0, 0.0)[1][:4]] if other else [])]
        world = [BENCH, *holder(), *parts, *(leaning(other, 15.0, 0.0)[1] if other else [])]
        Sim.__init__(self, world, answers=answers, thing=WIDTH)
        self.home_first, self.leaving, self.begun = True, lambda: None, True
        self.opening, self.track, self.gripped_at = 60.0, [], None
        self.data = holder_take.settings.DATA_DIR
        self.setup(SCENE)

    def look(self, note):
        """손잡이만 진녹색으로 칠한 사진. 앞의 벽에 가린 곳은 칠하지 않는다"""
        bgr, dep, q = super().look(note)
        for h in self.handles:
            own = render(self.camera(q), h, step=2)
            bgr[(own > 0) & (np.abs(own.astype(float) - dep) < 8)] = (75, 70, 20)
        return bgr, dep, q

    def start_spline(self, path, seconds):
        assert 2 <= len(path) <= 100
        self.track += list(path)
        self.q = np.array(path[-1])

    def pinch(self):
        """손가락 사이 가운데에서 공구 축까지의 거리"""
        F = forward(self.q)[-1]
        at = F[:3, 3] + F[:3, 2] * (TCP_LENGTH + holder_plan.tip_length(WIDTH, 1.0) - holder_plan.PAD)
        return float(np.linalg.norm(np.cross(at - self.real.top, self.real.up)))

    def move(self, width, force):
        closing = width < self.opening
        self.got = closing and self.pinch() < 5
        self.opening = max(width, WIDTH) if self.got else width
        if self.got:
            self.gripped_at = self.q.copy()

    def status(self):
        return holder_take.grip.GRIPPED if self.got else 0

    def width(self):
        return self.opening


@pytest.fixture(autouse=True)
def quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(holder_take.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(tool_give, "wait_pull", lambda rig, newton: rig.check_held())


@pytest.mark.parametrize("name, back, aside, other", [
    ("screwdriver", 15.0, 0.0, None), ("screwdriver", 5.0, 10.0, None), ("screwdriver", 20.0, -8.0, None), ("screwdriver", 28.0, -12.0, None),
    ("file", 15.0, 0.0, None), ("file", 10.0, 10.0, "screwdriver"), ("file", -28.0, 20.0, None)])
def test_기운_공구를_재서_뽑아_건넴(name, back, aside, other):
    f = SimTake(name, back, aside, other=other)
    assert f.run(name) is True
    s, r = f.stuck, f.real
    assert np.degrees(np.arccos(min(s.up @ r.up, 1.0))) < 3 and abs(s.width - WIDTH) < 3
    assert np.linalg.norm(np.cross(s.top - r.top, r.up)) < 3 and abs((s.top - r.top) @ r.up) < 6
    assert len(f.plan.go) == 2 and not np.allclose(f.plan.go[0], HOME, atol=5)      # 찍은 자리에서 홈포즈를 거치지 않고 간다
    grip, give = forward(f.gripped_at)[-1], forward(f.plan.bring[-1])[-1]
    assert (give[:3, :3] @ grip[:3, :3].T @ -r.up)[1] > 0.6   # 건넬 때 날 쪽이 사람 쪽(+y)이다
    for a, b in ((f.plan.go[0], f.plan.go[-1]), f.plan.bring):
        assert np.abs(b - a).max() <= holder_plan.MOST       # 팔이나 손목이 크게 돌지 않는다
    assert f.gripped_at is not None and np.abs(f.q - HOME).max() < 0.1 and not f.answers
    pulled = [forward(q)[-1][:3, 3] - forward(f.plan.pull[0])[-1][:3, 3] for q in f.plan.pull]
    for off in pulled:                                       # 뽑는 동안 칸 안에 든 데가 벽에 닿지 않는다
        P = r.top + off - r.up * np.arange(0, holder_put.LENGTH[name], 4.0)[:, None]
        inside = P[P[:, 2] < f.slot.center[2]]
        assert (np.abs(inside - f.slot.center)[:, :2] < np.array(f.slot.inner) / 2 - 5).all()
    assert (r.top - r.up * holder_put.LENGTH[name] + pulled[-1])[2] > f.slot.center[2] + 15   # 날 끝까지 나왔다


def test_책상의_초록_물건이_손잡이와_겹쳐_보여도_잼():
    f = SimTake("file", 15.0, 0.0)
    block = [box((SLOTS[1].center[0], -130.0, TABLE + 15), (70, 90, 30))]       # 꽂이 바로 앞의 초록 블록
    f.world += block
    f.handles.append(block)
    assert f.run("file") is True
    assert np.degrees(np.arccos(min(f.stuck.up @ f.real.up, 1.0))) < 3


def test_look은_공구를_건드리지_않음():
    f = SimTake("file", answers=())
    stops, look = [], f.look

    def note(text):
        stops.append(f.q.copy())
        return look(text)
    f.look, start = note, f.start_joint
    f.start_joint = lambda goal, vel: (stops.append("홈") if np.allclose(goal, HOME) else None, start(goal, vel))
    assert f.run("file", touch=False) is True
    seen = [n for n, x in enumerate(stops) if not isinstance(x, str) and not np.allclose(x, HOME)]
    assert len(seen) == 3 and seen[-1] - seen[0] == 2        # 사진 사이에 홈포즈를 거치지 않는다
    assert f.gripped_at is None and not f.track and np.abs(f.q - HOME).max() < 0.1


def test_공구_앞에서_그만두면_빈손으로_돌아옴():
    f = SimTake("file", answers=("", "", "q"))
    f.go = False                                             # --step
    assert f.run("file") is False
    assert f.gripped_at is None and not f.track and np.abs(f.q - HOME).max() < 0.1


def test_못_잡으면_벌리고_돌아옴():
    f = SimTake("file")
    f.pinch = lambda: 99.0
    with pytest.raises(Stop, match="잡지 못했습니다"):
        f.run("file")
    assert f.held is None and f.opening > WIDTH + 20 and np.abs(f.q - HOME).max() < 0.1


@pytest.mark.parametrize("name, other", [("file", "screwdriver"), ("screwdriver", "file")])
def test_칸이_바뀌어도_길이로_가려_찾음(monkeypatch, name, other):
    monkeypatch.setitem(holder_put.PLACE, name, holder_put.PLACE[other])      # 가상 공구를 남의 칸에 꽂는다
    f = SimTake(name)
    monkeypatch.undo()
    monkeypatch.setattr(holder_take.settings, "DATA_DIR", f.data)
    f.target(name)
    shots = f.photos()
    stuck, at, _ = holder_take.measure(shots, SLOTS, name)
    assert at == holder_put.PLACE[other] and np.degrees(np.arccos(min(stuck.up @ f.real.up, 1.0))) < 3
    with pytest.raises(Stop, match=holder_take.KO[name]):
        holder_take.measure(shots, SLOTS, other)


def test_빈_칸이면_움직여_잡지_않음():
    f = SimTake("file")
    f.world = [BENCH, *holder()]
    with pytest.raises(Stop, match="보이지 않습니다"):
        f.run("file")
    assert not f.track and f.gripped_at is None
