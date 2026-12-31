"""재기부터 건네기까지 가짜 팔, 카메라, 사람 손으로 돌려 본다. 진짜 로봇은 쓰지 않는다."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from test_board_look import CFG, SCENE, Camera, bl, result

from gt_control.rack import board_give as bg
from gt_control.common import grip, scene_scan
from gt_control.rack import hang, overview
from gt_control.pick import tool_give as tg
from gt_control.common.auto_calib import mat_to_pose
from gt_control.common.robot import Stop, pose_to_mat
from gt_control.common.tool_shoot import HOME, TIP


class Fake(Camera, bg.Give):
    """hand(기다린 시간)이 사람이 당기는 힘을 준다."""
    begun_at = None
    hand = staticmethod(lambda t: (6, 0, 0) if t > 3 else (0, 0, 0))

    def push(self):
        if not self.waiting:
            return super().push()
        now = tg.time.monotonic()
        self.begun_at = now if self.begun_at is None else self.begun_at
        self.n = getattr(self, "n", 0) + 1
        return np.array([0.1 * (-1) ** self.n, 0, 0]) + self.hand(now - self.begun_at)

    def soft_pull(self, lift, out):
        self.pull_way = self.pull.copy()                      # run이 끝나면 pull을 되돌린다
        super().soft_pull(lift, out)

    def start_line(self, goal, speed):
        """부모는 손이 늘 걸이판을 똑바로 본다고 확인한다. 돌리며 뺄 때는 여기서 받은 자세를 남긴다."""
        if self.frames is None:
            return super().start_line(goal, speed)
        assert self.soft
        name = "위로 들기" if self.events[-1] == "켜기" else "막대를 따라 빼기"
        self.events.append(name)
        self.commands.append(name)
        F = pose_to_mat(goal)
        self.leaned.append(np.degrees(np.arccos(np.clip(-F[:3, 2] @ self.rack.n, -1, 1))))
        F[:3, 3] -= bg.TCP_LENGTH * F[:3, 2]
        self.q = bg.posture.follow(self.q, bg.sweep([hang.forward(self.q)[-1], F]))[-1]

    def begin(self):
        return bg.Give.begin(self) if self.measured or self.stand_at is not None else super().begin()

    def measure(self, shots, rack, hooks, tool):
        assert np.allclose(self.q, self.last) and not self.widths and len(shots) == 2      # 마지막으로 찍은 자리에서 잰다
        return self.result

    def show(self, note, *_):
        self.notes.append(note)


@pytest.fixture
def robot(monkeypatch, tmp_path):
    now = [0.0]
    monkeypatch.setattr(tg, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    p = Fake()
    p.cfg, p.K, p.result, p.go, p.notes = CFG, bl.K, result(), True, []
    p.setup("hammer", [5, 6], SCENE, [("wrench", [8])])
    p.leaned = []
    monkeypatch.setattr(bl.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(scene_scan, "wait_depth", lambda rig, clock: clock())
    monkeypatch.setitem(sys.modules, "gt_control.rack.hung_look", SimpleNamespace(measure=p.measure))
    return p


def test_재고_빼서_홈에서_당기면_놓음(robot):
    assert robot.run()
    assert np.allclose(robot.q, HOME) and robot.held is None and not robot.got
    assert robot.commands[-1] == "공구를 들고 홈포즈로"                      # 책상으로 가지 않고, 놓은 뒤 움직이지 않는다
    assert robot.asked == ["둘레를 비우고 홈포즈로", "공구를 가져가세요"]   # 처음 한 번만 묻고 끝까지 간다
    assert robot.widths[-1] == robot.release and len(robot.widths) == 3


def test_당기지_않으면_쥔_채로_끝낼_수_있음(robot):
    robot.hand, robot.refuse = lambda t: (0, 0, 0), "공구를 쥐고 있습니다"
    with pytest.raises(Stop, match="gripopen"):
        robot.run()
    assert robot.got and robot.held and np.allclose(robot.q, HOME) and not robot.waiting


def test_기다리는_중에_놓치면_멈춤(robot):
    def slip(t):
        if t > 1:
            robot.opening = 0.5
        return 0, 0, 0
    robot.hand = slip
    with pytest.raises(Stop, match="놓쳤"):
        robot.run()


def test_재기에_실패하면_빼지_않음(robot):
    robot.result = result(ok=False, why="가림", side=np.nan)
    with pytest.raises(Stop, match="가림"):
        robot.run()
    assert not robot.widths and robot.begun_at is None


def at_home(q):
    a, b = hang.forward(q)[-1], hang.forward(np.array(HOME, float))[-1]
    down = np.degrees(np.arccos(np.clip(a[:3, 2] @ b[:3, 2], -1, 1)))
    return np.linalg.norm(a[:3, 3] - b[:3, 3]) < 12 and down < 3


@pytest.mark.parametrize("name, hooks, hung", [("hammer", [5, 6], []), ("hammer", [3, 4], [("wrench", [5])]),
                                               ("wrench", [5], []), ("wrench", [8], [("hammer", [5, 6])])])
def test_손잡이를_사람_쪽으로_들고_옴(name, hooks, hung):
    p = bg.Give(CFG)
    p.setup(name, hooks, SCENE, hung)
    p.preview()
    end = p.moves[-1].path[-1]
    assert p.moves[-1].width == p.release and at_home(end)
    assert np.allclose(end, HOME) or name == "wrench" and hooks == [8]
    assert p.carried(end)[1, 1] < -0.9                               # 머리는 -y, 손잡이는 +y
    for a, b in zip(p.moves, p.moves[1:]):
        assert np.allclose(a.path[-1], b.path[0])


def test_쥐고_있으면_올라가지도_않음(monkeypatch):
    p, rose = bg.Give(CFG), []
    p.held = None
    p.rg = SimpleNamespace(check_ready=lambda: 0, width=lambda: 16.0, status=lambda: grip.GRIPPED)
    monkeypatch.setattr(tg.Give, "rise", lambda self: rose.append(1))
    monkeypatch.setattr(bl.Look, "connect_gripper", lambda self: None)
    with pytest.raises(Stop, match="비어"):
        p.connect_gripper()
    assert not rose


def test_끝까지_닫힌_빈손이면_시작함(robot):
    robot.opening, robot.got = 0.0, True                              # 12-30 실기: 폭 0mm인데 '잡음'이 켜져 있었다
    assert robot.run() and robot.held is None


STOPPED = np.array([2.94, 17.41, 61.51, -59.32, 96.07, -11.59])       # 12-30 실기: 볼 자리 1로 가다가 멈춘 관절각, 59도 기울었다


def stopped(q, tip=None):
    """q에 서 있는 로봇. tip: 손끝이 책상에서 이만큼 떠 있게 책상을 옮긴다."""
    p, went = bg.Give(CFG), []
    p.setup("hammer", [5, 6], SCENE)
    q = np.array(q, float)
    F = hang.forward(q)[-1]
    F[:3, 3] += 208.4 * F[:3, 2]

    def load(max_tilt, min_tip):
        p.now, p.q_now = mat_to_pose(F, [0] * 6), q
    p.tip = TIP
    if tip is not None:
        p.table += p.height(mat_to_pose(F, [0] * 6)) - tip
    p.robot = SimpleNamespace(set_mode=lambda m: went.append(m), posj=lambda: q, start_joint=lambda goal, v: went.append(tuple(goal)))
    p.load, p.leaving, p.watch = load, lambda: None, lambda start, left, limit, note: start()
    p.move = lambda pose, note: went.append(round(pose[2] - F[2, 3]))
    p.ask = lambda text, note: pytest.fail("묻지 않아야 한다")
    return p, went


@pytest.mark.parametrize("q", [STOPPED, [*HOME[:3], bg.FLIPPED, -90, 0], [0, 0, 90, 177.5, -90, 0]])
def test_어떤_자세든_묻지_않고_홈부터_감(q):
    p, went = stopped(q)
    p.go_home(0.0)
    assert went == [1, tuple(HOME)]


def test_홈이면_움직이지_않고_끈_프로그램은_그대로_둠():
    p, went = stopped(HOME)
    p.go_home(0.0)
    p, more = stopped(STOPPED)
    p.home_first = False
    p.go_home(0.0)
    assert not went and not more


def test_낮으면_수직으로_먼저_올라간_뒤_홈으로_감():
    p, went = stopped([0, 20, 90, 0, 70, 0], tip=60.0)
    p.go_home(0.0)
    assert went == [1, 90, tuple(HOME)]


def test_책상을_뚫는_길이면_움직이지_않음():
    p, went = stopped(STOPPED)
    p.table = 400.0                                                   # 홈포즈가 책상보다 낮다
    with pytest.raises(Stop, match="책상"):
        p.go_home(0.0)
    assert not went


def test_찍은_자리에서_홈을_거치지_않고_공구로_감(robot):
    assert robot.run()
    names = robot.commands
    i = names.index("공구 앞으로")
    assert not any("홈포즈로" in n for n in names[1:i]), names          # 처음 한 번 말고는 홈에 가지 않는다
    assert np.allclose(robot.leave, robot.last) and not np.allclose(robot.last, HOME)
    assert np.allclose(robot.moves[0].path[0], robot.last)
    assert np.abs(np.diff(robot.moves[0].path, axis=0)).max() <= 2.01


def test_바로_가는_길이_막히면_홈을_거침(robot, monkeypatch):
    monkeypatch.setattr(bg.Give, "direct", lambda self, go: None)
    assert robot.run()
    assert np.allclose(robot.leave, HOME) and np.allclose(robot.moves[0].path[0], HOME) and robot.held is None


def test_바로_가는_길도_걸이판과_공구를_검사함(robot):
    robot.run()
    go = robot.moves[0].path
    middle = hang.forward(go[len(go) // 2])[-1][:3, 3]
    robot.hung = [(middle[None], 30.0)]
    assert robot.direct(go) is None


@pytest.fixture
def finder(robot, monkeypatch):
    """걸이판 전체 사진에서 찾은 결과(found)를 정해 준다. 인식 모델과 사진 판정은 팀원 시험이 본다."""
    robot.found = [5, 6], [("wrench", [8]), ("monkey_wrench", [4])], [], []   # 가짜 카메라 자리로는 3, 4번을 볼 수 없다
    robot.space = SimpleNamespace(clear=lambda way: True)
    robot.saved = []

    def spot(folder, board, name):
        assert np.allclose(robot.q, overview.RACK) and len(robot.shots) == 1 and (folder / "views.json").exists()
        if isinstance(robot.found, Exception):
            raise robot.found
        return robot.found
    monkeypatch.setattr(bg, "spot_tools", spot)
    monkeypatch.setattr(bg, "ToolEyes", lambda: SimpleNamespace(close=lambda: None))
    return robot


def test_번호_없이_찾아서_건넴(finder):
    assert finder.find_and_run("hammer", SCENE)
    assert finder.args[1] == [5, 6] and finder.args[3] == [("wrench", [8]), ("monkey_wrench", [4])]
    assert finder.held is None and np.allclose(finder.q, HOME)
    homes = [n for n in finder.commands if "홈포즈" in n]
    assert homes == ["공구를 들고 홈포즈로"], finder.commands                 # 찾고, 재고, 빼는 사이에 홈으로 돌아가지 않는다


@pytest.mark.parametrize("found, why", [(([], [("wrench", [5])], [], []), "보이지 않"), (Stop("hammer가 두 곳"), "두 곳"),
                                        (([3], [], [], []), "두 개")])
def test_못_찾으면_빼지_않음(finder, found, why):
    finder.found = found
    with pytest.raises(Stop, match=why):
        finder.find_and_run("hammer", SCENE)
    assert not finder.widths and finder.held is None


def test_인식_모델이_없거나_길을_모르면_출발하지_않음(finder, monkeypatch):
    finder.space, finder.refuse = SimpleNamespace(clear=lambda way: False), "둘레를 확인하세요"
    with pytest.raises(Stop, match="끝냈"):
        finder.find_and_run("hammer", SCENE)

    def none():
        raise bg.NoEyes("없음")
    monkeypatch.setattr(bg, "ToolEyes", none)
    with pytest.raises(Stop, match="모델"):
        finder.find_and_run("hammer", SCENE)
    assert not finder.commands


@pytest.mark.parametrize("hooks, hung", [([5, 6], [("wrench", [8]), ("monkey_wrench", [4])]), ([3, 4], [("wrench", [5]), ("monkey_wrench", [8])])])
def test_전체를_찍은_자리에서_사람_쪽으로_더_나가지_않고_바로_감(hooks, hung):
    p = bg.Give(CFG)
    p.setup("hammer", hooks, SCENE, hung)
    p.stand_at = np.array(overview.RACK, float)
    first = p.views(0.0)[0]
    assert np.allclose(first, bg.between(p.stand_at, first[-1]))
    with pytest.raises(Stop, match="더 나갑니다"):
        p.come_in(bg.between(p.stand_at, p.stand_at + [15, 0, 0, 0, 0, 0]), 0.0)


@pytest.mark.parametrize("args", [["check", "hammer"], ["run", "hammer", "--hung", "wrench", "8"]])
def test_번호가_있어야_하는_명령(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["board_give", *args])
    with pytest.raises(SystemExit) as e:
        bg.main()
    assert e.value.code == 2


def test_사람_쪽_한계를_꺼도_찾아서_건넴(finder, monkeypatch):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    finder.space = SimpleNamespace(clear=lambda way: False)               # 길을 다 못 봐도 사람이 Enter를 누르면 간다
    assert finder.find_and_run("hammer", SCENE) and finder.held is None
    assert "둘레를 확인하세요" in finder.asked


def test_치수_없는_공구도_끝까지_피하고_모르는_후크는_물어봄(finder):
    from gt_task.board_cycle import Board
    rack = Board(SCENE).rack
    axes, origin = np.stack([rack.r, rack.u, rack.n]), rack.hooks[0][1]
    x, y = np.meshgrid(np.arange(-30, 30, 2.0), np.arange(-150, 0, 2.0))
    P = np.stack([x.ravel(), y.ravel(), np.full(x.size, 16.0)], 1)
    thing = bg.lump(P, axes, origin)
    assert np.isclose(((thing[0] - origin) @ rack.n).max() + thing[1], 16)
    finder.found = [5, 6], [], [("pliers", [1], thing)], [2]
    assert finder.find_and_run("hammer", SCENE)
    assert any(o is thing for o in finder.others) and any(o is thing for o in finder.hung)    # 재고 다시 계산한 뒤에도 남는다
    assert finder.asked.count("후크가 비었는지 보세요") == 1
    finder.refuse = "후크가 비었는지 보세요"
    finder.q, finder.widths, finder.got = np.array(HOME, float), [], False
    with pytest.raises(Stop, match="끝냈"):
        finder.find_and_run("hammer", SCENE)
    assert not finder.widths


@pytest.mark.parametrize("side", [13.6, -13.6, 6.0])
def test_밀려_걸린_망치는_들고_가운데로_옮겨서_뺌(robot, side):
    robot.result = result(side=side, up=-5., roll=0., spots=((51., side, 16.), (71., side, 16.)))
    assert robot.run() and robot.held is None
    axes = np.stack([robot.rack.r, robot.rack.u, robot.rack.n])
    way = (robot.pull_way - robot.pull_way[0]) @ axes.T
    assert np.allclose(way[1][[0, 2]], 0, atol=0.1) and way[1][1] > 8               # 똑바로 들고
    assert np.allclose(way[2] - way[1], [-side, 0, 0], atol=0.1)                   # 옆으로만 옮기고
    assert np.allclose(way[2:, 0], -side, atol=0.1) and way[-1][2] > 60           # 가운데에서 앞으로 나온다


def test_너무_밀렸으면_빼지_않음(robot):
    robot.result = result(side=16.5)
    with pytest.raises(Stop, match="오른쪽"):
        robot.run()
    assert not robot.widths


def test_예상한_자리에서_안_재지면_옆에서_다시_잼():
    rack = hang.load(SCENE)[0]
    hooks, seen = rack.hooks[2:4], []

    class M(SimpleNamespace):
        def _replace(self, **kw):
            return M(**{**vars(self), **kw})

    def measure(shots, rack, at, tool):
        seen.append(round(float((at[0][1] - hooks[0][1]) @ rack.r), 1))
        return M(**vars(result(side=5.6, spots=((45., 5.6, 16.),), ok=len(seen) == 2)))
    m = bg.Give.measure_near(measure, [], rack, hooks, {"way": "head"})
    assert seen == [0, 8] and np.isclose(m.side, 13.6) and np.isclose(m.spots[0][1], 13.6)


def test_재기만_하면_공구를_건드리지_않고_홈으로(robot):
    robot.only_look = True
    assert robot.run() and np.allclose(robot.q, HOME) and not robot.widths and robot.held is None


@pytest.mark.parametrize("name, hook", [("monkey_wrench", 6), ("wrench", 6)])
def test_구멍_공구는_조금_들고_후크를_따라_뺌(robot, monkeypatch, name, hook):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)                     # 실제로 돌릴 때와 같게
    robot.setup(name, [hook], SCENE)
    w, grip_at = robot.expected, robot.tool["grip"]
    robot.caught_width = w
    monkeypatch.setattr(bg, "on_hook", lambda *a: result(side=0., up=0., roll=1., width=w, front=0., spots=((grip_at, 0., w),), seen=dict(measured=3)))
    assert robot.run() and robot.held is None
    axes = np.stack([robot.rack.r, robot.rack.u, robot.rack.n])
    way = (robot.pull_way - robot.pull_way[0]) @ axes.T
    lift = (robot.tool["hole"] - hang.ROD) / 2
    assert np.allclose(way[1], [0, lift, 0], atol=0.2)                           # 구멍 가운데까지만 든다
    assert way[-1][2] > 60 or name == "monkey_wrench"                            # 꺾인 만큼 올라가며 나온다
    if name == "wrench":
        assert np.abs(way[:, 0]).max() < 0.1 and way[-1][1] > lift + 9 and not robot.leaned
    else:
        assert robot.leaned[0] < 0.1 and np.isclose(max(robot.leaned), 30, atol=0.5)      # 똑바로 든 다음 꺾인 데에서 돌린다


def found(slope=0.0, offset=1.0, front=16.5):
    down = np.arange(15, 160, 0.5)
    middle = slope * down + offset
    return bg.hung_find.Found(down, middle - 13, middle + 13, slope, offset, front, 0.0, 1.0)


@pytest.mark.parametrize("founds, why", [([found(), found(offset=1.5)], ""), ([found(), found(offset=6)], "사진마다"),
                                         ([found(offset=9)] * 2, "벗어나"), ([found(front=40.)] * 2, "앞뒤")])
def test_구멍은_안_보고_후크_자리로_정함(monkeypatch, founds, why):
    tool, hooks, rack, *_ = bg.board_take.choose("monkey_wrench", [6], SCENE)
    left = list(founds)
    monkeypatch.setattr(bg.hung_find, "find", lambda *a: left.pop(0))
    m = bg.on_hook([0, 1], rack, hooks[0], tool)
    assert m.ok is (not why) and why in m.why
    if m.ok:
        assert (m.side, m.up) == (0, 0) and np.isclose(m.width, 26) and len(m.spots) > 5


def test_손가락_홈이_있으면_튀어나온_데에_걸쳐_잡음(monkeypatch):
    tool, hooks, rack, *_ = bg.board_take.choose("monkey_wrench", [6], SCENE)
    f = found()
    deep = [1.0, 2.2, 4.0]
    for k, ok in zip(deep, (True, True, False)):
        wavy = f._replace(left=f.left + k / 2 * (1 - np.cos(f.down * 2 * np.pi / 14)))      # 14mm마다 파인 홈
        asked = []
        monkeypatch.setattr(bg.hung_find, "find", lambda shot, rack, hooks, down: asked.append(down) or wavy)
        m = bg.on_hook([0, 1], rack, hooks[0], tool)
        assert m.ok is ok and max(asked) < 90                                      # 벌어진 머리(약 90mm 아래)는 보지 않는다
        if ok:
            assert np.isclose(m.width, 26, atol=0.6)


def test_후크_막대만_지우고_걸린_공구는_남김():
    rack = hang.load(SCENE)[0]
    T, K = np.eye(4), bl.K
    T[:3, :3] = np.stack([rack.r, -rack.u, -rack.n], 1) @ bl.posture.rot("x", 25)     # 비스듬히 본다
    T[:3, 3] = rack.hooks[1][1] - 450 * T[:3, 2]
    v, u = np.mgrid[:720, :1280]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1) @ T[:3, :3].T
    board = ((rack.hooks[0][1] - T[:3, 3]) @ rack.n) / (ray @ rack.n)
    depth, image = board.copy(), np.full((720, 1280, 3), 180, np.uint8)
    for out, high in hang.rod("bent")[::3]:                                    # 막대를 그린다
        c = (rack.hooks[1][1] + rack.n * out + rack.u * high - T[:3, 3]) @ T[:3, :3]
        x, y = (K @ c)[:2] / c[2]
        bg.cv2.circle(depth, (round(x), round(y)), round(3 * K[0, 0] / c[2]), float(c[2]), -1)
    assert (board - depth > 18).sum() > 300
    clean, flat = bg.without_rods(image, depth.astype(np.uint16), K, T, rack)
    assert (board - flat > 18).sum() == 0
    tool = (board - 20).astype(np.uint16)                                       # 앞을 통째로 가린 공구
    assert ((board - bg.without_rods(image, tool, K, T, rack)[1]) > 18).mean() > 0.9


def test_돌리며_빼는_동안_구멍이_막대에_닿지_않음():
    tool = hang.load(SCENE)[1]["monkey_wrench"]
    start = (17.0, 0.0, 0.0)                                                    # 들고 난 자리
    for lean, least in zip(bg.LEANS, (1.2, 0.8, 0.3)):
        way = [start, *bg.tilted(tool, lean)]
        assert min(bg.room(tool, *w) for a, b in zip(way, way[1:]) for w in np.linspace(a, b, 40)) > least
    assert min(bg.room(tool, d, u, 0) for d in (47.0,) for u in np.arange(-2, 14, 0.5)) < 0     # 세운 채로는 어디로 가도 닿는다
    assert max(bg.room(tool, 47.0, u, 0) for u in np.arange(-2, 14, 0.5)) < 0


@pytest.mark.parametrize("name, hook", [*(("monkey_wrench", n) for n in (5, 6, 7, 8)), *(("monkey_wrench_blue", n) for n in (6, 8))])
def test_몽키는_어느_후크에서나_손과_공구가_같이_돌며_나옴(monkeypatch, name, hook):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    p = bg.Give(CFG)
    p.setup(name, [hook], SCENE)
    p.check()
    out, back = p.moves[3].path, p.moves[4].path
    for k, F in enumerate(p.frames[1:], 1):
        assert np.allclose(F[:3, 3] + bg.TCP_LENGTH * F[:3, 2], p.pull[k])
    ends = [p.carried(q) for q in (out[0], out[-1], back[-1])]
    tilt = [np.degrees(np.arcsin(np.clip(-T[:3, 1] @ p.rack.n, -1, 1))) for T in ends]
    assert abs(tilt[0]) < 0.1 and 19 < tilt[1] < 31 and abs(tilt[2]) < 0.1        # 위쪽이 판으로 기울었다가 다시 선다
    grip = [T[:3, 3] - T[:3, 1] * p.tool["grip"] for T in ends]
    assert (grip[1] - ends[1][:3, 3]) @ p.rack.n > 15                             # 손 쪽은 판에서 멀어진다
    for a, b in zip(p.moves, p.moves[1:]):
        assert np.allclose(a.path[-1], b.path[0], atol=0.01)


@pytest.mark.parametrize("name, hook, far", [*(("monkey_wrench", n, 450) for n in (5, 6, 7, 8)), ("monkey_wrench_blue", 6, 600)])
def test_몽키는_손잡이_끝을_사람_쪽으로_짧게_가져옴(monkeypatch, name, hook, far):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    p = bg.Give(CFG)
    p.setup(name, [hook], SCENE)
    p.check()
    way = p.moves[-1].path
    assert at_home(way[-1]) and p.carried(way[-1])[1, 1] > 0.9              # 후크에 걸렸던 손잡이 끝이 +y(사람 쪽)
    assert (np.abs(way) <= hang.RANGE - hang.ROOM).all()
    tips = np.array([(F := hang.forward(q)[-1])[:3, 3] + bg.TCP_LENGTH * F[:3, 2] for q in way])
    assert np.linalg.norm(np.diff(tips, axis=0), axis=1).sum() < far        # 아랫줄에서 1m 돌던 것(12-30 실기)
    assert np.allclose(way[0], p.moves[-2].path[-1])


@pytest.mark.parametrize("answer", ["", "q"])
def test_건넨_뒤_비켰다고_해야_손목을_되돌림(answer):
    p, went, asked = bg.Give(CFG), [], []
    p.ask, p.travel = lambda text, note: asked.append(text) or answer, lambda path, note: went.append(path)
    q = np.array([*HOME[:3], bg.FLIPPED, -90, 0], float)
    p.finish(q)
    assert len(asked) == 1 and "크게" in asked[0] and len(went) == (answer == "")
    if went:
        assert np.allclose(went[0][0], q) and np.allclose(went[0][-1], HOME)
    p.finish(np.array(HOME, float))
    assert len(went) == (answer == "")                                       # 홈포즈면 움직이지 않는다


def test_손목을_뒤집은_홈에서는_힘이_치우쳐_있어도_기준을_잡음():
    """12-30 실기: 손을 대지 않아도 옆으로 4.3N이라 기준을 못 잡고 끝없이 기다렸다."""
    from gt_control.pick.tool_give import RELEASE, WAIT, Pull
    rest = np.array([-1.3, -4.1, -0.2])
    for calm, ready in (({}, False), (bg.Give.calm, True)):
        pull, said = Pull(0.0, **calm), []
        for n in range(40):
            said.append(pull.update(0.1 * (n + 1), rest + 0.1 * (-1) ** n)[0])
        assert (said[-1] == WAIT) is ready
    for n in range(40, 45):
        said.append(pull.update(0.1 * (n + 1), rest + [0, 6, 0] + 0.1 * (-1) ** n)[0])
    assert said[-1] == RELEASE


@pytest.mark.parametrize("widths, ok", [([22.3, 25.0], True), ([22.3] * 3, True), ([25.4], True), ([18.0] * 3, False), ([30.0] * 3, False)])
def test_빈손으로_벌릴_때_지나치면_약하게_다시_맞춤(widths, ok):
    p, forces, left = bg.Give(CFG), [], list(widths)
    p.held, p.expected, p.wide, p.force = None, 13.5, 25.5, 40
    p.fingers = lambda width: (forces.append(p.force), (left.pop(0), False))[1]
    if ok:
        p.open_hand()
    else:
        with pytest.raises(Stop, match="벌어지지"):
            p.open_hand()
    assert not left and forces == [40, bg.SOFT, bg.SOFT][:len(widths)] and p.force == 40


def test_파란_몽키는_고무보다_안쪽에_있는_쇠_목까지_들어가_잡음(monkeypatch):
    """12-30 17:33 실기: 손끝이 판에서 9.9mm까지만 가서 앞면이 12mm인 목 앞에서 헛닫혔다(폭 5.7mm)."""
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    p = bg.Give(CFG)
    p.setup("monkey_wrench_blue", [6], SCENE)
    p.check()
    F = hang.forward(p.moves[1].path[-1])[-1]
    tip = F[:3, 3] + F[:3, 2] * (hang.TCP_LENGTH + hang.tip_length(17.4, hang.TABLE_WIDTH))
    assert 1.5 < (tip - p.hooks[0][1]) @ p.rack.n < 4         # 5mm에서는 17.9mm로 물고도 빼다가 빠졌다(17:49). 판 앞면은 사진으로 2.0~2.8mm다


def test_파란_몽키만_뺄_때도_끝까지_오므림(monkeypatch):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    for name, hook, close in (("monkey_wrench_blue", 6, 0.0), ("monkey_wrench", 8, 16.0)):
        p = bg.Give(CFG)
        p.setup(name, [hook], SCENE)
        p.check()
        assert p.moves[1].width == pytest.approx(close)


@pytest.mark.parametrize("width, back", [(0.3, True), (10.9, False)])
def test_손가락끼리_맞닿아_잡음_신호가_켜져도_헛잡은_것으로_봄(robot, monkeypatch, width, back):
    """끝까지 닫히면 빈손도 '잡음'이다. 무언가 어설프게 물었으면(10.9mm) 벌리지 않고 멈춘다."""
    real, missed = type(robot).fingers, []
    monkeypatch.setattr(type(robot), "fingers", lambda self, w: (width, True) if w < self.expected else real(self, w))
    robot.missed = missed.append
    with pytest.raises(Stop, match="잡은 폭이 다릅니다"):
        robot.run()
    assert bool(missed) == back and robot.held is None


@pytest.mark.parametrize("got", [False, True])
def test_헛잡으면_벌리고_들어온_길로_빠짐(monkeypatch, got):
    p, way, went = bg.Give(CFG), np.arange(12.0).reshape(2, 6), []
    p.wide = 29.4
    p.fingers = lambda width: (width, got)
    p.robot = SimpleNamespace(posj=lambda: way[-1])
    p.follow = lambda path, note: went.append(path)
    if got:                                                                  # 벌려도 무언가 걸려 있으면 움직이지 않는다
        with pytest.raises(Stop):
            p.missed(way)
        assert not went
    else:
        p.missed(way)
        assert np.allclose(went[0], [way[-1], *way[::-1]])


class Pushed:
    """판이 plan보다 deep만큼 더 들어간 데에 있는 가짜 로봇"""

    def __init__(self, q, deep):
        self.q, self.deep, self.F = np.array(q, float), deep, hang.forward(q)[-1]

    def far(self):
        return float((hang.forward(self.q)[-1][:3, 3] - self.F[:3, 3]) @ self.F[:3, 2])

    def posj(self):
        return self.q.copy()

    def push(self):
        return np.array([0, 0, 9.0 if self.far() >= self.deep else 0.5])

    def busy(self):
        return False

    def start_spline(self, path, seconds):
        self.path = path


def reaching(monkeypatch, deep, widths):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    monkeypatch.setattr(bg.time, "sleep", lambda s: None)
    p = bg.Give(CFG)
    p.setup("monkey_wrench_blue", [6], SCENE)
    p.check()
    p.robot, asked = Pushed(p.moves[1].path[-1], deep), []

    def watch(start, left, limit, note):
        start()
        for q in p.robot.path:
            p.robot.q = np.array(q)
            left()

    def fingers(self, width):
        asked.append(width)
        return widths.pop(0), width < self.expected
    p.watch, p.left = watch, lambda goal: lambda: (0.0, 0.0)
    monkeypatch.setattr(bg.Look, "fingers", fingers)
    return p, asked


def test_파란_몽키는_판에_닿는_데까지_넣어_잡음(monkeypatch):
    """12-30 18:04 실기: 계산보다 7mm 더 들어가서야 판에 닿았고, 거기서 잡으니 놓치지 않았다."""
    p, asked = reaching(monkeypatch, 7.0, [17.5])
    before = np.array(p.pull)
    assert p.fingers(7.0) == (17.5, True) and asked == [7.0]
    assert p.robot.far() == pytest.approx(7.0 - bg.EASE_OFF, abs=0.6) and p.felt == pytest.approx(p.robot.far(), abs=0.1)
    went = []
    monkeypatch.setattr(bg.Look, "soft_pull", lambda self, lift, out: went.append(np.array(self.pull)))
    p.soft_pull(p.moves[2], p.moves[3])
    moved = went[0] - before
    assert np.allclose(moved[:-1], p.robot.F[:3, 2] * p.robot.far(), atol=0.1) and np.allclose(moved[-1], 0)


def test_고무_턱에_걸치면_머리_쪽으로_옮겨_다시_잡음(monkeypatch):
    p, asked = reaching(monkeypatch, 5.0, [19.4, 29.4, 17.6])
    assert p.fingers(7.0) == (17.6, True) and asked == [7.0, p.wide, 7.0]
    moved = hang.forward(p.robot.q)[-1][:3, 3] - p.robot.F[:3, 3]
    assert -moved @ p.rack.u == pytest.approx(bg.REGRIP, abs=0.5)


def test_판에_닿지_않으면_잡지_않음(monkeypatch):
    p, asked = reaching(monkeypatch, 99.0, [])
    with pytest.raises(Stop, match="닿지 않아"):
        p.fingers(7.0)
    assert not asked


def test_다른_공구는_깊이를_재지_않음(monkeypatch):
    p, asked = reaching(monkeypatch, 5.0, [26.0])
    p.setup("monkey_wrench", [8], SCENE)
    p.fingers(16.0)
    assert asked == [16.0] and p.robot.far() == 0


def test_찍은_자리에서_바로_못_가면_손목을_되돌리며_홈을_거침(finder, monkeypatch):
    """아랫줄은 손목을 뒤집고 찍는다. 12-30에 걸어 둔 렌치 7번이 재고 나서 '팔 자세가 바뀝니다'로 멈췄다(계산)."""
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    monkeypatch.setattr(bg.Give, "direct", lambda self, go: None)
    finder.X = np.load(CFG["calibration"])                    # 가짜 카메라 자리로는 아랫줄을 볼 수 없다
    finder.setup("wrench", [7], SCENE)
    w, at = finder.expected, finder.tool["grip"]
    finder.caught_width, finder.found = w, ([7], [("hammer", [3, 4])], [], [])
    monkeypatch.setattr(bg, "on_hook", lambda *a: result(side=0., up=0., roll=0., width=w, front=0., spots=((at, 0., w),), seen=dict(measured=3)))
    assert finder.find_and_run("wrench", SCENE) and finder.held is None
    assert finder.last[4] < 0


def test_공구_앞까지_덜_도는_순서로_찍고_같은_길을_두_번_계산하지_않음(monkeypatch):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    p = bg.Give(CFG)
    p.setup("monkey_wrench", [8], SCENE)
    p.stand_at = np.array(overview.RACK, float)
    stops = [path[-1] for path in p.views(p.wide)[:-1]]
    front, = p.before_tool()
    best = bl.turning([p.stand_at, *stops, front])
    assert best <= min(bl.turning([p.stand_at, *way, front]) for way in ([stops[2], stops[1], stops[0]], [stops[1], stops[0], stops[2]])) + 0.01
    moves = p.check()
    assert np.allclose(moves[0].path[-1][:5], front[:5], atol=1)               # 어림한 자리가 실제로 설 자리와 같다
    monkeypatch.setattr(p, "plan", lambda spot: pytest.fail("다시 계산함"))
    assert p.check() is moves
    p.views(p.wide)
    assert not p.planned


@pytest.mark.parametrize("widths, shift, ok", [((8.5, 9.1, 13.3), 0.2, True), ((7.0, 9.1, 10.8), 0.2, False), ((8.5, 9.1, 18.0), 0.2, False),
                                               ((8.5, 5.0, 13.3), 0.2, False), ((8.5, 9.1, 13.3), 0.8, False)])
def test_홈을_가장자리로_본_렌치는_가운데_선으로_잡는다(monkeypatch, widths, shift, ok):
    """12-31 16:22 실기: 회색 렌치의 홈 때문에 폭이 사진마다 달라 잡을 곳을 못 정했다. 셋 다 좁거나 가운데 선이 다르면 그대로 멈춘다."""
    tool = dict(way="hole", hole=22.6, thick=7.0, grip=62.0, width=13.0)
    down = np.arange(15, 74, 0.5)
    found = [bg.hung_find.Found(down, np.full(len(down), i * shift - w / 2), np.full(len(down), i * shift + w / 2), 0.0, i * shift, 15.0, 0.0, 1.0)
             for i, w in enumerate(widths)]
    monkeypatch.setattr(bg.hung_find, "find", lambda shot, *_: found[shot])
    monkeypatch.setattr(bg.hung_look, "seat", lambda *_: 11.5)
    rack, _ = bg.hang.load(bg.hang_scene() if hasattr(bg, "hang_scene") else SCENE)
    m = bg.on_hook(range(3), rack, rack.hooks[0], tool)
    assert m.ok is ok
    if ok:
        (at, side, width), = m.spots
        assert at == 62.0 and width == 13.0 and abs(side - shift) < 0.01
