"""가상 작업장에서 스캔 전체를 돌려 본다. 진짜 로봇과 카메라는 쓰지 않는다."""
import json
import os
import signal
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gt_control.common import scene_scan as ss
from gt_control.common import space as sp
from gt_control.common.auto_calib import forward
from gt_control.common.robot import Stop

K = np.array([[910.0, 0, 640], [0, 910, 360], [0, 0, 1]])
X = np.array([[-1, 0, 0, 32.2], [0, -1, 0, 78.0], [0, 0, 1, -183.3], [0, 0, 0, 1.0]])
TABLE = 11.6


def box(center, size, lean=0.0):
    """상자: 가운데, 크기, x축 둘레로 기운 각도"""
    return np.array(center, float), Rotation.from_euler("x", lean, degrees=True).as_matrix(), np.array(size, float) / 2


BENCH = box((450, 0, TABLE - 100), (1400, 1400, 200))
RACK = box((500, -480, 260), (440, 20, 480), lean=20)        # 위쪽이 -y로 20도 누운 걸이판
PEGS = [box((760, y, 60), (12, 12, 100)) for y in (60, 110, 160)]
WORLD = [BENCH, RACK, *PEGS]


def render(C, world, step=8):
    """카메라 자세 C에서 본 깊이(mm)"""
    v, u = np.mgrid[step // 2:720:step, step // 2:1280:step]
    ray = np.stack([(u - 640) / 910, (v - 360) / 910, np.ones(u.shape)], -1).reshape(-1, 3) @ C[:3, :3].T
    best = np.full(len(ray), np.inf)
    for c, R, half in world:
        o, d = (C[:3, 3] - c) @ R, ray @ R
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (-half - o) / d, (half - o) / d
        near, far = np.minimum(a, b).max(1), np.maximum(a, b).min(1)
        hit = (near < far) & (near > 0)
        best[hit] = np.minimum(best[hit], near[hit])
    best[~np.isfinite(best) | (best < 280) | (best > 3000)] = 0
    best += np.random.default_rng(0).normal(0, 1.5, len(best)) * (best > 0) * (best / 590) ** 2
    return cv2.resize(best.reshape(u.shape).clip(0).astype(np.uint16), (1280, 720), interpolation=cv2.INTER_NEAREST)


def gap(q, world):
    """로봇 몸에서 물체까지 실제 거리. 책상과 받침은 뺀다."""
    out = []
    for which in (sp.TOOL_BALLS, sp.ARM_BALLS):
        c, r = sp.body(q, which)
        for center, R, half in world:
            d = np.linalg.norm(np.maximum(np.abs((c - center) @ R) - half, 0), axis=1) - r
            out.append(d[which[0] > 1].min())
    return min(out)


class Fake(ss.Scan):
    """로봇 대신 관절각을 기억하고, 카메라 대신 가상 작업장을 그린다."""

    def __init__(self, world, q=ss.HOME, answers=("", "")):
        self.world, self.q, self.answers = world, np.array(q, float), list(answers)
        self.X, self.K, self.table, self.length, self.web = X, K, TABLE, ss.TCP_LENGTH, None
        self.closest, self.moves = np.inf, 0
        self.robot = self
        self.set_mode = lambda m: None
        self.check_empty = lambda: None

    def posj(self):
        return self.q.copy()

    def call(self, name, timeout, check):
        assert name == "motion/check_motion" and not check
        return SimpleNamespace(status=int(self.busy()))

    def load(self, **_):
        self.q_now = self.q.copy()

    def look(self, note):
        return np.full((720, 1280, 3), 200, np.uint8), render(self.camera(self.q), self.world), self.q.copy()

    def ask(self, *_):
        return self.answers.pop(0)

    def start_joint(self, goal, vel):
        for q in sp.between(self.q, goal, 1.0):
            self.closest = min(self.closest, gap(q, self.world))
            self.q = q
        self.moves += 1

    def watch(self, go, left, limit, note):
        go()
        assert left()[0] < 0.5


def test_부딪히지_않고_책상과_걸이판을_찾음(tmp_path, monkeypatch):
    monkeypatch.setattr(ss.settings, "DATA_DIR", str(tmp_path))
    f = Fake(WORLD)
    f.run()
    assert f.closest > 40 and len(f.shots) >= 10
    assert np.abs(f.q - ss.HOME).max() < 0.1
    found = ss.calc(f.folder)
    assert abs(found["bench"]["height"] - TABLE) < 3 and found["bench"]["tilt"] < 0.5
    assert abs(found["rack"]["lean"] - 20) < 1.5
    n = np.array(found["rack"]["normal"])
    c, R, half = RACK
    assert abs((np.array(found["rack"]["point"]) - c) @ n - half[1]) < 6        # 앞면의 위치
    assert found["rack"]["high"][0] - found["rack"]["low"][0] > 330
    assert any(o["low"][0] > 730 and o["low"][1] > 20 for o in found["objects"])


@pytest.mark.parametrize("rack_y", [-330, -260])
def test_걸이판이_가까우면_덜_가고_닿지_않음(rack_y, tmp_path, monkeypatch):
    monkeypatch.setattr(ss.settings, "DATA_DIR", str(tmp_path))
    f = Fake([BENCH, box((500, rack_y, 260), (440, 20, 480), lean=20), *PEGS])
    try:
        f.run()
    except Stop:
        assert f.moves == 0
    assert f.closest > 25


def test_화면에_없던_기둥이_나타나도_길을_막음():
    s = sp.Space(TABLE, ss.HOME)
    C = Fake(WORLD).camera(ss.HOME)
    s.add(render(C, [BENCH]), K, C, ss.HOME)
    goal = np.array(ss.HOME, float) + [15, 0, 0, 0, 0, 0]
    assert s.clear(sp.between(ss.HOME, goal))
    tip = sp.body(goal, sp.TOOL_BALLS)[0][5]
    s.add(render(C, [BENCH, box((tip[0], tip[1], 50), (60, 60, 100))]), K, C, ss.HOME)
    assert not s.clear(sp.between(ss.HOME, goal))


def test_본_적_없는_곳으로는_손을_보내지_않음():
    s = sp.Space(TABLE, ss.HOME)
    assert not s.clear(sp.between(ss.HOME, np.array(ss.HOME, float) + [60, 0, 0, 0, 0, 0]))


@pytest.mark.parametrize("case", ["이동 중 끊김", "두 장 뒤 회복", "출발 전 회복", "출발 전 끊김", "오래된 깊이", "검사 안 함"])
def test_이동할_때_깊이_영상(monkeypatch, case):
    s = ss.Scan.__new__(ss.Scan)
    s.robot = Mock(push=lambda: np.zeros(3), busy=lambda: False)
    s.web = Mock(lost=lambda: False)
    s.pen = SimpleNamespace(write=lambda img, text: img)
    s.state, s.blocked = Mock(), Mock(return_value=False)
    if case != "검사 안 함":
        s.ahead = (1,)
    start, bgr, dep = Mock(), np.zeros((8, 8, 3), np.uint8), np.ones((8, 8), np.uint16)
    now = 10.0
    monkeypatch.setattr(ss, "time", SimpleNamespace(monotonic=lambda: now))

    def frame():
        nonlocal now
        if not start.called:
            if case in ("출발 전 회복", "출발 전 끊김", "오래된 깊이"):
                now += 0.0625
                if case == "출발 전 회복" and now == 10.0625:
                    return now, bgr, None
            if case == "오래된 깊이":
                return now - 1, bgr, dep
            return now, bgr, None if case in ("출발 전 끊김", "검사 안 함") else dep
        if case == "출발 전 회복":
            assert now >= 10.125
        now += 0.05
        return now, bgr, dep if case == "출발 전 회복" or (case == "두 장 뒤 회복" and now > 10.12) else None

    s.ros = SimpleNamespace(frame=frame)

    def move():
        s.watch(start, lambda: (float(now < 10.5), 0), 5, "이동")

    if case in ("두 장 뒤 회복", "출발 전 회복", "검사 안 함"):
        move()
        start.assert_called_once()
        s.robot.stop.assert_not_called()
        assert s.blocked.called == (case != "검사 안 함")
    else:
        with pytest.raises(Stop, match="깊이 영상") as error:
            move()
        assert not isinstance(error.value, ss.Blocked)
        if case == "이동 중 끊김":
            start.assert_called_once()
            s.robot.stop.assert_called_once()
            assert 10.2 <= now <= 10.31
        else:
            start.assert_not_called()
            assert now == 10.25


def test_가는_길에_손이_들어오면_알아챔():
    f = Fake(WORLD)
    goal = np.array(ss.HOME, float) + [15, 10, 0, 0, 0, 0]     # 옆으로 가며 6cm쯤 내려간다
    swept = [sp.body(q, sp.TOOL_BALLS) for q in sp.between(ss.HOME, goal, 6.0)]
    f.ahead = np.concatenate([s[0] for s in swept]), np.concatenate([s[1] for s in swept])
    C = f.camera(ss.HOME)
    assert not f.blocked(render(C, WORLD))
    assert not f.blocked(render(C, [*WORLD, box((400, 150, 40), (120, 80, 20))]))      # 길 아래의 낮은 물건은 괜찮다
    for z in (90, 200):                                       # 200은 카메라에서 28cm보다 가까워 깊이가 빈다
        dep = render(C, [*WORLD, box((400, 150, z), (120, 80, 40))])
        assert ((dep == 0).mean() > 0.03) == (z == 200)
        assert f.blocked(dep), z


def test_지나온_자리는_빼고_남은_길만_살핌():
    mid = np.array(ss.HOME, float)
    turn = np.array([0, -30, 30, 0, 0, 0])
    f = Fake(WORLD, mid - turn)

    def reach(goal, note):
        f.q = mid
        assert len(f.ahead[0]) > 0 and len(f.ahead[0]) % len(f.route) == 0
        C = f.camera(mid)
        for z in (95, 150):
            dep = render(C, [*WORLD, box((200, 20, z), (100, 100, 40))])
            assert ((dep == 0).mean() > 0.03) == (z == 150)
            assert f.blocked(dep), z

        dep = render(C, [*WORLD, box((510, 20, 95), (100, 100, 40))])
        assert not f.blocked(dep)
        way, f.route = f.route, ()
        assert f.blocked(dep)
        f.route = way
        f.q = goal

    f.reach = reach
    f.travel(sp.between(f.q, mid + turn), "이동")
    assert np.allclose(f.q, mid + turn)
    assert len(f.ahead) == len(f.route) == 0


def test_막히면_멈추고_치우면_이어_감():
    f, goal, tried = Fake(WORLD, answers=[""]), np.array(ss.HOME, float) + [5, 0, 0, 0, 0, 0], []
    f.busy = Mock(side_effect=[True, False, False])
    f.fresh = lambda: (None, "비었음")
    f.blocked = lambda dep: dep != "비었음"

    def watch(go, left, limit, note):
        tried.append(1)
        if len(tried) == 1:
            raise ss.Blocked("막힘")
        go()
    f.watch = watch
    f.travel(sp.between(f.q, goal), "이동")
    assert len(tried) == 2 and np.allclose(f.q, goal)


def test_정지_확인_응답도_남은_시간만_기다림(monkeypatch):
    f = Fake(WORLD, answers=[""])
    f.watch = Mock(side_effect=ss.Blocked("막힘"))
    f.route = sp.between(f.q, f.q + 5)
    now = 0.

    def sleep(seconds):
        nonlocal now
        now += seconds

    def motion(name, timeout, check):
        if f.answers:
            return SimpleNamespace(status=0)
        if now == 0:
            sleep(2.85)
            return SimpleNamespace(status=1)
        assert timeout == pytest.approx(0.1)
        sleep(timeout)
        return SimpleNamespace(status=0)

    f.call = motion
    monkeypatch.setattr(ss, "time", SimpleNamespace(monotonic=lambda: now, sleep=sleep))
    with pytest.raises(Stop, match="멈추지 않았습니다"):
        f.reach(f.q + 5, "이동")
    f.watch.assert_called_once()


def test_막혀서_기다리는_동안_움직이면_정지():
    f = Fake(WORLD)
    goal = f.q + [5, 0, 0, 0, 0, 0]
    f.route = sp.between(f.q, goal)
    f.watch = Mock(side_effect=[ss.Blocked("막힘"), None])
    f.busy = lambda: False
    f.fresh = Mock(return_value=(None, "막힘"))
    f.blocked = lambda dep: dep == "막힘"

    def ask(*_):
        f.q[0] += 0.3
        return ""
    f.ask = ask
    with pytest.raises(Stop, match="팔이 움직였습니다"):
        f.reach(goal, "이동")
    f.fresh.assert_called_once()
    f.watch.assert_called_once()


def test_사진을_쓰고_목록을_교체(tmp_path, monkeypatch):
    f = Fake(WORLD)
    f.shots = [(np.zeros((2, 2, 3), np.uint8), np.full((2, 2), 340, np.uint16), f.q)]
    replace = Mock(wraps=os.replace)
    monkeypatch.setattr(os, "replace", replace)
    f.save(tmp_path)
    replace.assert_called_once()
    assert json.loads((tmp_path / "views.json").read_text())["views"][0]["name"] == "01"
    assert (tmp_path / "01.png").is_file() and (tmp_path / "01_depth.png").is_file()


def test_깊이_사진을_못_쓰면_목록을_남겨_두고_정지(tmp_path, monkeypatch):
    f = Fake(WORLD)
    f.shots = [(None, None, f.q)]
    path = tmp_path / "views.json"
    path.write_text("{}")
    monkeypatch.setattr(cv2, "imwrite", Mock(side_effect=[True, False]))
    with pytest.raises(Stop, match="01_depth.png"):
        f.save(tmp_path)
    assert path.read_text() == "{}"


def test_길의_꺾이는_점():
    a, b, c = np.zeros(6), np.full(6, 10.0), np.r_[20.0, np.zeros(5)]
    got = ss.corners_of(np.r_[sp.between(a, b), sp.between(b, c)[1:]])
    assert len(got) == 2 and np.allclose(got[0], b) and np.allclose(got[1], c)
    assert len(forward(got[1])) == 6


@pytest.mark.parametrize("kind", [signal.SIGHUP, signal.SIGTERM])
def test_SSH가_끊기면_정지_명령을_보냄(kind, monkeypatch):
    sent = []

    class Moving(ss.Scan):
        """이동 중에 터미널이 닫히는 상황. 이동 감시는 진짜 watch를 쓴다."""

        def __init__(self, _):
            self.web = None
            self.robot = SimpleNamespace(push=lambda: np.zeros(3), stop=lambda: sent.append("정지"))

        def show(self, *_):
            os.kill(os.getpid(), kind)
            time.sleep(1)

        def run(self):
            self.watch(lambda: None, lambda: (100.0, 0.0), 5, "이동")

        def close(self):
            sent.append("닫음")
    monkeypatch.setattr(ss, "Scan", Moving)
    monkeypatch.setattr(ss.settings, "load", dict)
    monkeypatch.setattr(ss.sys, "argv", ["scene_scan", "run"])
    old = {k: signal.getsignal(k) for k in (signal.SIGHUP, signal.SIGTERM)}
    try:
        with pytest.raises(KeyboardInterrupt):
            ss.main()
    finally:
        for k, handler in old.items():
            signal.signal(k, handler)
    assert sent == ["정지", "닫음"]


def test_같은_면에_떨어져_있는_것은_빼고_가장_큰_덩어리만_남김():
    x, z = np.meshgrid(np.arange(0, 400, 6.0), np.arange(0, 300, 6.0))
    board = np.stack([x.ravel(), np.zeros(x.size), z.ravel()], 1)
    person = board[board[:, 0] < 100] - [300, 0, 0]
    keep = ss.biggest(np.r_[person, board])
    assert not keep[:len(person)].any() and keep[len(person):].mean() > 0.98


def test_구역을_자세_번호로_고름(monkeypatch):
    scan = Mock()
    monkeypatch.setattr(ss, "Scan", Mock(return_value=scan))
    monkeypatch.setattr(ss.settings, "load", dict)
    monkeypatch.setattr(ss, "signal", Mock())
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    for what in ("check", "run"):
        for args, want in [([], ()), (["--area", "all"], ()), (["--area", "desk"], tuple(range(1, 11))),
                           (["--area", "rack"], tuple(range(11, 24))), (["--only", "2,11"], (2, 11))]:
            monkeypatch.setattr(ss.sys, "argv", ["scene_scan", what, *args])
            ss.main()
            assert scan.only == want
        monkeypatch.setattr(ss.sys, "argv", ["scene_scan", what, "--area", "all", "--only", "2"])
        with pytest.raises(SystemExit, match="2"):
            ss.main()


def test_걸이판만_고르면_첫_화면을_저장하지_않음(tmp_path, monkeypatch):
    f = Fake(WORLD)
    f.close = Mock()
    monkeypatch.setattr(ss, "Scan", Mock(return_value=f))
    monkeypatch.setattr(ss.settings, "load", dict)
    monkeypatch.setattr(ss.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ss, "signal", Mock())
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setattr(ss.sys, "argv", ["scene_scan", "run", "--area", "rack"])
    ss.main()
    with open(f"{f.folder}/views.json") as file:
        views = json.load(file)["views"]
    rack = [C for group, C in ss.camera_poses(X) if group == "rack"]
    assert views and all(any(np.allclose(v["camera"], C, atol=0.05) for C in rack) for v in views)


def test_고른_자세만_찍어_지난_스캔에_합침(tmp_path, monkeypatch):
    monkeypatch.setattr(ss.settings, "DATA_DIR", str(tmp_path / "a"))
    first = Fake(WORLD)
    first.only = (1, 2, 11, 12)
    first.run()
    monkeypatch.setattr(ss.settings, "DATA_DIR", str(tmp_path / "b"))
    f = Fake(WORLD)
    f.only, f.before = (21, 22, 23), first.folder
    f.run()
    assert f.closest > 40 and len(f.shots) == 1 + len(first.shots) + 3
    assert ss.calc(f.folder)["rack"]["high"][2] > ss.calc(first.folder)["rack"]["high"][2] + 40


def test_뒤의_벽이_더_넓어도_걸이판을_고름():
    rng = np.random.default_rng(0)
    bench = np.c_[rng.uniform([100, -350], [900, 400], (8000, 2)), rng.normal(TABLE, 1, 8000)]
    t = rng.uniform([345, 50], [838, 530], (5000, 2))
    rack = np.c_[t[:, 0], -350 - t[:, 1] * np.tan(np.radians(12)), t[:, 1]]
    w = rng.uniform([-300, 60], [1050, 730], (20000, 2))
    wall = np.c_[w[:, 0], np.full(20000, -710.0), w[:, 1]]
    found = ss.analyze(np.r_[bench, rack, wall], TABLE)["rack"]
    assert abs(found["lean"] - 12) < 1 and found["low"][0] > 330 and found["high"][0] < 850


def test_한두_장만_막히면_계속_가고_잇따라_막히면_멈춤():
    s = ss.Scan.__new__(ss.Scan)
    s.last_depth, s.ahead, s.web = None, (1, 1), Mock()
    s.blind = Mock(return_value=False)
    s.pen = Mock(write=lambda img, *a: img)
    s.blocked = lambda dep: dep == "막힘"
    now, image, count = ss.time.monotonic(), np.zeros((72, 128, 3), np.uint8), iter(range(99))

    def go(deps, same=False):
        t = now + next(count) * 0.001
        for dep in deps:
            t = t if same else now + next(count) * 0.001
            s.ros = Mock(frame=lambda: (t, image, dep))
            s.show("이동: 시험")
    s.last_depth = now
    go(["막힘", "막힘", "비었음", "막힘", "막힘", "비었음"])
    go(["막힘"] * 5, same=True)                  # 같은 화면을 여러 번 세지 않는다
    s.hits = 0
    with pytest.raises(ss.Blocked):
        go(["막힘"] * 3)
    s.hits, s.seen_at, dep = 0, None, "막힘"
    for i in range(6):                           # 컬러만 새로 와 시각이 바뀌어도 같은 깊이는 한 번만 센다
        t = now + 0.01 + i * 0.001
        s.ros = Mock(frame=lambda: (t, image, dep), depth=(now, None))
        s.show("이동: 시험")
    assert s.hits == 1


def test_모서리에_가려_빈_띠는_물건으로_보지_않음():
    """2026-12-29 15:03 실기: 걸이판 오른쪽 모서리 옆의 띠 때문에 헛경보로 멈췄다. 343mm 판, 뒤는 700mm."""
    f, u, v = 909.4, np.arange(2, 1280, 24), np.full(54, 360)
    width = int(f * ss.EYES * (1 / 343 - 1 / 700))
    dep = np.full((720, 1280), 343, np.uint16)
    dep[:, 940:] = 700
    dep[:, 940:940 + width] = 0
    empty = dep[v, u] == 0
    assert empty.sum() >= 2 and ss.shadow(dep, u[empty], v[empty], f).all()
    assert ss.shadow(dep[:, ::-1], 1279 - u[empty], v[empty], f).all()
    hand = dep.copy()
    hand[:, 940:940 + 2 * width] = 0                          # 모서리에 손이 더 들어왔다
    empty = hand[v, u] == 0
    assert not ss.shadow(hand, u[empty], v[empty], f).any()
    hand = np.full((720, 1280), 343, np.uint16)
    hand[:, 600:680] = 0                                      # 같은 판 앞에 가까운 손가락
    empty = hand[v, u] == 0
    assert empty.any() and not ss.shadow(hand, u[empty], v[empty], f).any()
