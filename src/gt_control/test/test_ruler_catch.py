import signal

import numpy as np
import pytest
from gt_vision.ruler_air import BLANK, Air, AirError

from gt_control.common.auto_calib import forward
from gt_control.common import auto_calib as ac
from gt_control.ruler import ruler_catch as rc
from gt_control.common import settings
from gt_control.common.posture import problem
from gt_control.common.robot import Stop, pose_to_mat

HOME = np.array([0, 0, 90, 0, 90, 0.0])
CFG = settings.load()
X, TABLE, WIDTH = np.load(settings.path(CFG["calibration"])), CFG["table_z"] - rc.TIP, CFG["table_width"]
K = np.array([[909.0, 0, 640], [0, 909.0, 360], [0, 0, 1]])
SPOTS = [(x, y) for x in (450, 600, 700) for y in (-120, 0, 120)]
FLAT, UPRIGHT = np.array([0, 1.0, 0]), np.array([0, 0, 1.0])


def way(yaw, slope):
    a, s = np.radians([yaw, slope])
    return np.array([np.cos(a) * np.cos(s), np.sin(a) * np.cos(s), np.sin(s)])


def test_ready_is_far_and_sees_ruler_area():
    assert rc.path(HOME, rc.READY, TABLE) is not None
    C = forward(rc.READY)[-1] @ rc.OFF @ X
    tip = (forward(rc.READY)[-1] @ [0, 0, ac.TCP_LENGTH + rc.TIP, 1])[:3]
    for x, y in SPOTS:
        p = np.array([x, y, TABLE + 200])
        for along in (FLAT, way(90, 45), UPRIGHT):
            assert np.linalg.norm(p + along * np.linspace(-164, 164, 9)[:, None] - tip, axis=1).min() > 150
        u, v, z = K @ (np.linalg.inv(C) @ [*p, 1])[:3]
        assert 100 < u / z < 1180 and 60 < v / z < 660 and z < 900


@pytest.mark.parametrize("yaw,slope", [(y, s) for y in range(0, 360, 45) for s in (-15, 0, 30)] + [(90, 60), (-90, 60), (0, 90), (0, -90), (90, -60)])
def test_plan_reaches_end_with_fingers_across(yaw, slope):
    along, c = way(yaw, slope), np.array([530, 0, TABLE + 220])
    grip = c + along * 124
    hand = c - along * 140 + np.random.default_rng(0).uniform(-40, 40, (200, 3))
    start = rc.READY
    q, down, goal = rc.plan(grip, along, hand, start, TABLE, WIDTH, X)
    for one, back in ((forward(q)[-1], rc.ABOVE), (forward(down[-1])[-1], -rc.DEEP)):
        tip = (one @ [0, 0, ac.TCP_LENGTH + rc.tip_length(rc.RULER, WIDTH), 1])[:3]
        assert np.linalg.norm(tip + one[:3, 2] * back - grip) < 1
        assert abs(one[:3, 0] @ along) < 0.02                 # 손가락은 자를 가로질러 오므린다
        assert abs(one[:3, 2] @ along) <= rc.ALONG
    assert not any(problem(s, TABLE) for s in down)


def test_hand_on_the_way_is_refused():
    start = rc.READY
    grip = np.array([500, 60, TABLE + 200.0])
    hand = grip + [0, 0, 60] + np.random.default_rng(0).uniform(-40, 40, (200, 3))          # 잡을 끝 바로 위의 다른 손
    with pytest.raises(Stop):
        rc.plan(grip, np.array([0, 1.0, 0]), hand, start, TABLE, WIDTH, X)


def test_too_low_is_refused():
    start = rc.READY
    with pytest.raises(Stop):
        rc.plan(np.array([500, 60, TABLE + 20.0]), np.array([0, 1.0, 0]), None, start, TABLE, WIDTH, X)


class Fake:
    """명령을 받으면 바로 가 있는 로봇과 그리퍼"""
    def __init__(self, touch=None):
        self.q, self.did, self.touch, self.w, self.size = HOME.copy(), [], touch, 30.0, 26.0

    def posj(self):
        return self.q.copy()

    def posx(self):
        return ac.mat_to_pose(forward(self.q)[-1] @ rc.OFF, [0] * 6)

    def push(self):
        return np.array([0, 0, 30.0 if self.touch and self.did and self.did[-1][0] == self.touch else 0])

    def set_mode(self, m):
        pass

    def busy(self):
        return False

    def start_joint(self, q, v):
        self.did.append(("joint", v))
        self.q = np.array(q, float)

    def start_line(self, pose, v, turn=20):
        self.did.append(("line", v))
        a, b = forward(self.q)[-1], pose_to_mat(pose) @ np.linalg.inv(rc.OFF)
        assert np.allclose(a[:3, :3], b[:3, :3], atol=1e-3)     # 마지막 접근에서는 손을 돌리지 않는다
        self.q = rc.follow(self.q, [a + (b - a) * k for k in np.linspace(0.05, 1, 20)])[-1]

    def stop(self):
        self.did.append(("stop", 0))

    def command(self, w, f):
        self.did.append(("fingers", w))
        self.w = max(w, self.size) if w == 0 and "line" in [d[0] for d in self.did[-2:]] else w     # 자 앞에서만 물린다

    def width(self):
        return self.w


def rig(monkeypatch, shift=0.0, blind=False, **kw):
    c, f = object.__new__(rc.Catch), Fake(**kw)
    c.robot = c.grip = f
    f.q = rc.READY.copy()
    c.X, c.table, c.width, c.state, c.tcp_ok, c.pulled = X, TABLE, WIDTH, lambda: None, lambda: None, lambda: None
    seen = []

    def measure(wait=30.0, away=None, times=3, old=None):
        seen.append(1)
        if blind and len(seen) == 2:
            raise rc.Again(blind)
        g = np.array([500 + (shift if len(seen) == 2 else 0), 110, TABLE + 200.0])
        return g, np.array([0, 1.0, 0]), g - [0, 230, 0] + np.zeros((50, 3)), 0.9
    c.measure = measure
    c.felt = lambda: (False, f.w)
    c.empty = 0.0
    monkeypatch.setattr(rc.time, "sleep", lambda *_: None)
    return c, f


def test_whole_catch(monkeypatch):
    c, f = rig(monkeypatch, shift=15)
    assert rc.catch(c)
    assert [d[0] for d in f.did] == ["joint", "line", "fingers", "fingers", "line", "joint"]
    assert f.did[1][1] == rc.SLOW and f.did[2][1] == 0 and np.allclose(f.q, rc.READY)


def test_no_at_start_does_not_move(monkeypatch):
    c, f = rig(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda *_: "n")
    rc.run(c)
    assert f.did == []


def test_moved_a_lot_aligns_again(monkeypatch):
    c, f = rig(monkeypatch, shift=80)
    assert rc.catch(c)
    assert [d[0] for d in f.did].count("line") == 2


def test_not_seen_up_close_uses_first_place(monkeypatch):
    c, f = rig(monkeypatch, blind="자가 안 보입니다")
    assert rc.catch(c)


def test_hand_near_grip_goes_back(monkeypatch):
    c, f = rig(monkeypatch, blind="손이 잡을 끝에서 20mm입니다")
    assert not rc.catch(c)
    assert ("fingers", 0) not in f.did and np.allclose(f.q, rc.READY)


def test_thin_side_is_held(monkeypatch):
    c, f = rig(monkeypatch)                                 # 2026-12-30 실기: 얇은 쪽을 물어 폭 2mm인데 놓아 버렸다
    f.size = 0.9
    pulled = []
    c.pulled = lambda: pulled.append(1)
    assert rc.catch(c) and pulled


def test_missed_ruler_is_not_held(monkeypatch):
    c, f = rig(monkeypatch)
    f.size = 0.0
    c.pulled = lambda: pytest.fail("놓쳤는데 쥐고 기다린다")
    assert not rc.catch(c)
    assert f.did[-3] == ("fingers", rc.OPEN) and np.allclose(f.q, rc.READY)


def test_waits_when_way_back_is_blocked(monkeypatch):
    c, f = rig(monkeypatch, blind="손이 가깝다")
    monkeypatch.setattr(rc, "path", lambda a, b, table, people=None: None if people is not None and len(people) and np.allclose(b, rc.READY) else [a, b])
    assert not rc.catch(c)
    assert np.allclose(f.q, rc.READY)


def test_touch_stops(monkeypatch):
    c, f = rig(monkeypatch, touch="line")
    with pytest.raises(Stop, match="닿") as e:
        rc.catch(c)
    assert not isinstance(e.value, rc.Again)                # 닿았으면 다시 하지 않고 끝낸다
    assert f.did[-1][0] == "stop" and ("fingers", 0) not in f.did


def test_holds_until_pulled(monkeypatch):
    c, f = rig(monkeypatch)
    force = iter([0, 0, 0, 20, 0, 0] + [12] * 5)             # 한 번 튄 힘에는 놓지 않는다
    f.push = lambda: np.array([0, 0, float(next(force))])
    rc.Catch.pulled(c)
    assert next(force, None) is None


def test_torso_behind_far_end_of_arm():
    grip = np.array([500.0, 0, 200])
    arm = np.array([[600.0, 0, 200], [800.0, 0, 200]])
    t = rc.torso(arm, grip)
    assert t[:, 0].min() > 750 and t[:, 0].max() > 1000 and t[:, 2].max() > 900
    assert len(rc.torso(arm[:0], grip)) == 0


def test_laid_on_table_counts_as_gone(monkeypatch):
    c, f = rig(monkeypatch)
    t = iter(np.arange(0, 100, 0.3))
    monkeypatch.setattr(rc.time, "monotonic", lambda: float(next(t)))
    seen = iter(["", "", "손이 잡을 끝에서 20mm입니다", rc.ON_TABLE, rc.UNSEEN, rc.ON_TABLE, rc.ON_TABLE])
    n = []
    c.glance = lambda C: (None, n.append(1) or next(seen))
    rc.Catch.gone(c)
    assert len(n) >= 5


def test_three_in_a_row_and_retry(monkeypatch):
    """사용자는 처음 한 번만 대답한다. 못 잡으면 알아서 다시 한다"""
    c, f = rig(monkeypatch, blind="손이 잡을 끝에서 20mm입니다")
    f.q = HOME.copy()
    asked, laid = [], []
    monkeypatch.setattr("builtins.input", lambda t: asked.append(t) or "y")

    def gone():
        laid.append(1)
        if len(laid) == 3:
            raise KeyboardInterrupt
    c.gone = gone
    with pytest.raises(KeyboardInterrupt):
        rc.run(c)
    assert len(asked) == 1 and f.did.count(("fingers", 0)) == 4 and np.allclose(f.q, rc.READY)


def test_home(monkeypatch):
    c, f = rig(monkeypatch)
    monkeypatch.setattr("builtins.input", lambda *_: "y")
    rc.home(c)
    assert np.allclose(f.q, HOME)


def test_stop_signal_works_even_if_ignored_at_start(monkeypatch):
    old = signal.signal(signal.SIGINT, signal.SIG_IGN), signal.getsignal(signal.SIGTERM)
    closed = []

    class C:
        def __init__(self, move):
            pass

        def close(self):
            closed.append(1)

    def run(c):
        signal.raise_signal(signal.SIGINT)
        pytest.fail("멈추지 않았다")
    monkeypatch.setattr(rc, "Catch", C)
    monkeypatch.setattr(rc, "run", run)
    monkeypatch.setattr("sys.argv", ["x", "run"])
    try:
        rc.main()
    finally:
        signal.signal(signal.SIGINT, old[0])
        signal.signal(signal.SIGTERM, old[1])
    assert closed


def test_slipped_out_ruler_is_noticed(monkeypatch):
    c, f = rig(monkeypatch)                                 # 2026-12-30 실기: 자가 빠졌는데 계속 쥐고 기다렸다
    wide = iter([1.5, 1.5, 0.7])
    c.empty, f.width = 0.7, lambda: next(wide)
    rc.Catch.pulled(c)
    assert next(wide, None) is None


def test_fixed_ruler_is_released_by_time(monkeypatch):
    c, f = rig(monkeypatch)
    slept = []
    monkeypatch.setattr(rc.time, "sleep", slept.append)
    c.hold = 5.0
    rc.Catch.pulled(c)
    assert slept == [5.0]


def outline(C, c, along):
    """로봇 좌표의 자가 카메라에 보이는 윤곽"""
    side = np.cross(along, C[:3, 2])
    side *= 13 / np.linalg.norm(side)
    p = np.array([c - along * 164 - side, c + along * 164 - side, c + along * 164 + side, c - along * 164 + side])
    p = (p - C[:3, 3]) @ C[:3, :3] @ K.T
    return p[:, :2] / p[:, 2:]


@pytest.mark.parametrize("x,y", [(500, 0), (600, 80), (550, -80)])
@pytest.mark.parametrize("yaw,slope", [(90, 0), (0, 0), (45, 0), (90, 40), (0, 80)])
def test_beside_keeps_ruler_in_picture(x, y, yaw, slope):
    c, along = np.array([x, y, TABLE + 230.0]), way(yaw, slope)
    C = forward(rc.READY)[-1] @ rc.OFF @ X
    o = outline(C, c, along)
    hand = c - along * 140 + np.random.default_rng(0).uniform(-40, 40, (100, 3))
    q = rc.beside(o, C, K, X, rc.READY, TABLE, hand)
    assert q is not None and np.abs(q - rc.READY).max() <= rc.TURN
    assert rc.path(rc.READY, q, TABLE, hand) is not None
    D = forward(q)[-1] @ rc.OFF @ X
    assert abs(np.linalg.norm(D[:3, 3] - C[:3, 3]) - rc.ASIDE) < 1
    before, now = outline(C, c, along), outline(D, c, along)
    assert np.linalg.norm(before.mean(0) - now.mean(0)) < 130   # 화면에서 많이 벗어나지 않는다


def shiny(monkeypatch, sees=True):
    """처음 자리에서는 반짝여 못 재고, 옮긴 뒤에는 sees면 두 자리로 잰다"""
    c, f = rig(monkeypatch)
    ruler, along = np.array([500, 0, TABLE + 200.0]), np.array([0, 1.0, 0])
    c.K, c.yolo = K, None
    c.fresh = lambda: (np.zeros((720, 1280, 3), np.uint8), np.zeros((720, 1280)))
    c.rulers = lambda img: [outline(forward(f.q)[-1] @ rc.OFF @ X, ruler, along)]
    used = []

    def look(o, depth, k, away=None, table=None, old=None, known=None):
        if known is None or not sees:
            raise AirError(BLANK)
        C = forward(f.q)[-1] @ rc.OFF @ X
        used.append(np.linalg.norm(np.cross(np.array(known) @ C[:3, :3].T + C[:3, 3] - ruler, along), axis=1).max())
        to = lambda p: C[:3, :3].T @ (p - C[:3, 3])
        return Air(to(ruler + along * 64), C[:3, :3].T @ along, None, 200.0, np.array([to(ruler - along * 164)] * 9), 0.1)
    monkeypatch.setattr(rc, "look", look)
    monkeypatch.setattr(rc, "front", lambda *_: np.empty((0, 3)))
    real = rc.cross

    def cross(o, depth, k, before, move):                      # 지금 남은 깊이 대신 자의 참 거리를 넣는다
        C = forward(f.q)[-1] @ rc.OFF @ X
        z = ((ruler - C[:3, 3]) @ C[:3, :3])[2]
        return real(o, np.full((720, 1280), z), k, before, move)
    monkeypatch.setattr(rc, "cross", cross)
    t = iter(np.arange(0, 1000, 0.2))
    monkeypatch.setattr(rc.time, "monotonic", lambda: float(next(t)))
    c.measure = lambda *a, **k: rc.Catch.measure(c, *a, **k)
    return c, f, used


def test_shiny_ruler_is_seen_again_from_the_side(monkeypatch):
    c, f, used = shiny(monkeypatch)
    assert rc.catch(c)
    assert [d[0] for d in f.did].count("line") == 2 and [d[0] for d in f.did][:2] == ["joint", "joint"]
    assert max(used) < 15 and np.allclose(f.q, rc.READY)


def test_still_blank_goes_back(monkeypatch):
    c, f, _ = shiny(monkeypatch, sees=False)
    assert not rc.catch(c)
    assert ("fingers", 0) not in f.did and [d[0] for d in f.did] == ["joint", "joint"] and np.allclose(f.q, rc.READY)


def test_shaking_ruler_does_not_move_robot(monkeypatch):
    c, f, _ = shiny(monkeypatch)
    n, one = iter(range(10000)), c.rulers(None)[0]
    c.rulers = lambda img: [one + [0, 30 * (next(n) % 2)]]
    assert not rc.catch(c) and f.did == []
