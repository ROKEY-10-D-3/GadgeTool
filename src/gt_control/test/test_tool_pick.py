"""가상 작업장에서 집기 전체를 돌려 본다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import cv2
import numpy as np
import pytest
from test_scene_scan import BENCH, K, TABLE, X, Fake, box, render

from gt_control.common import grip, posture
from gt_control.pick import tool_pick as tp
from gt_control.common.auto_calib import forward, mat_to_pose
from gt_control.common.grasp import CLEAR, PAD, grip_height, tip_length
from gt_control.common.robot import Stop, pose_to_mat
from gt_control.common.tool_shoot import Shoot

CFG = dict(table_z=TABLE + 31, table_width=1.0)
SPOT = np.array([370.0, 60.0])


def hammer(at=SPOT, deg=30.0, thick=24.0, width=24.0, head=70.0, floor=TABLE):
    """손잡이와 머리로 된 망치. (상자들, 잡을 곳의 실제 가운데)"""
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    out = []
    for x, size in ((-12, (166, width, thick)), (83, (24, head, thick + 4))):
        out.append((np.array([*(at + R[:2, :2] @ [x, 0]), floor + size[2] / 2]), R, np.array(size) / 2))
    return out


class Sim(tp.Pick, Fake):
    """로봇과 그리퍼를 흉내 낸다. 손끝이 가장 낮았던 높이를 기억한다."""

    def __init__(self, world, answers=(), thing=24.0, floor=TABLE, slip=False):
        Fake.__init__(self, world, answers=answers)
        self.cfg, self.rg, self.thing, self.floor, self.slip = CFG, self, thing, floor, slip
        self.opening, self.lowest, self.log = 60.0, np.inf, []

    def connect_gripper(self):
        pass

    def show(self, *_):
        return 255

    def look(self, note):
        dep = render(self.camera(self.q), self.world, step=2)
        return np.full((720, 1280, 3), 200, np.uint8), dep, self.q.copy()

    def posx(self):
        off = np.eye(4)
        off[2, 3] = self.length
        return list(mat_to_pose(forward(self.q)[-1] @ off, [0, 0, 0, 0, 180, 0]))

    def tip(self):
        return self.posx()[2] - tip_length(self.opening, 1.0) - self.floor

    def start_line(self, pose, vel):
        off = np.eye(4)
        off[2, 3] = self.length
        here = np.array(self.posx(), float)
        go = np.subtract(pose[:3], here[:3])                   # 옆으로 옮기는 직선(webcam_tilt.slide)도 나눠 따라간다
        steps = [pose_to_mat([*(here[:3] + t * go), *pose[3:]]) @ np.linalg.inv(off) for t in np.linspace(0, 1, 12 + int(np.hypot(*go[:2]) // 20))[1:]]
        self.q = posture.follow(self.q, steps)[-1]
        if abs(go[2]) > 0.3 or np.hypot(*go[:2]) < 0.3:
            self.log.append(round(pose[2] - here[2]))
        self.lowest = min(self.lowest, self.tip())

    # 그리퍼
    def check_ready(self):
        return 0

    def move(self, width, force):
        low = self.tip() < self.thing
        for w in np.linspace(self.opening, max(width, self.thing if low and width < self.opening else 0), 20):
            self.opening = w
            self.lowest = min(self.lowest, self.tip())
        self.got = low and width < self.thing

    def wait(self):
        return self.status()

    def status(self):
        return grip.GRIPPED if self.got and not (self.slip and self.tip() > 30) else 0

    def width(self):
        return self.opening if self.status() or not self.got else 0.0

    def busy(self):
        return False


class Slips:
    """들고 있던 공구를 when에서 놓친다. stuck이면 다 오므라들어도 그리퍼가 계속 '잡음'이라고 알린다."""
    when, stuck, left_width, slid_out, stops = "", True, 0.7, False, 0

    def lose(self):
        self.slid_out, self.opening = True, self.left_width

    def start_line(self, pose, vel):
        here = self.posx()[2]
        holding = self.got and not self.slid_out
        if holding and self.when == ("들기" if pose[2] > here else "내려놓기"):
            pose = [*pose[:2], (here + pose[2]) / 2, *pose[3:]]    # 가는 길의 절반에서 놓친다
            super().start_line(pose, vel)
            return self.lose()
        super().start_line(pose, vel)

    def move(self, width, force):
        super().move(width, force)
        self.slid_out = False

    def status(self):
        return (grip.GRIPPED if self.stuck else 0) if self.slid_out else super().status()

    def width(self):
        return self.opening if self.slid_out else super().width()

    def stop(self):
        self.stops += 1

    # 진짜 watch를 쓴다
    def push(self):
        return np.zeros(3)

    def state(self):
        return 1

    def watch(self, *a):
        return Shoot.watch(self, *a)


class PickSlips(Slips, Sim):
    def show(self, note, *_):
        if "들고 있는지" in note and self.when == "버티기" and not self.slid_out:
            self.lose()
        return 255


@pytest.mark.parametrize("stuck", [True, False])
@pytest.mark.parametrize("when, log", [("들기", [-150, 15, 135]), ("버티기", [-150, 30, 120]), ("내려놓기", [-150, 30, -15, 135])])
def test_놓치면_내려가지_않고_올라감(monkeypatch, when, log, stuck):
    said = []
    monkeypatch.setattr(tp, "note", said.append)
    f = PickSlips([BENCH, *hammer()], ["", ""])
    f.when, f.stuck = when, stuck
    f.run(1)
    assert f.log == log and f.opening < 1                    # 그 자리에서 벌리지도 않는다
    assert f.stops == (when != "버티기")
    assert "실패" in said[0] and "놓쳤" in said[0]
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_미끄러졌지만_아직_물고_있으면_그_자리에서_멈춤():
    f = PickSlips([BENCH, *hammer()], ["", ""])
    f.when, f.left_width = "들기", 15.0
    with pytest.raises(Stop, match="받치고"):
        f.run(1)
    assert f.log == [-150, 15]


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tp.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(tp, "note", lambda _: None)
    monkeypatch.setattr(tp, "HOLD", 0.05)


@pytest.mark.parametrize("deg", [0, 30, 75, 120, 160])
def test_망치의_가운데와_방향과_높이(deg):
    f = Sim([BENCH, *hammer(deg=deg)])
    f.q = tp.look_pose()
    got = tp.find(f.look("")[1], K, f.camera(f.q), TABLE, f.q)
    g = got.grasp
    a = np.radians(deg)
    off = np.array(g.point) - SPOT
    assert abs(off @ [-np.sin(a), np.cos(a)]) < 3 and abs(off @ [np.cos(a), np.sin(a)]) < 8
    assert abs((g.close_deg - deg - 90 + 90) % 180 - 90) < 3
    assert abs(g.width - 24) < 6 and abs(got.top - 24) < 4 and abs(got.floor - TABLE) < 2


def test_세_번_집고_바닥에_닿지_않음(monkeypatch):
    said = []
    monkeypatch.setattr(tp, "note", said.append)
    f = Sim([BENCH, *hammer()], [""] * 4)
    f.run(3)
    assert len(said) == 3 and all("성공" in s for s in said)
    assert tp.DEEP - 0.5 < f.lowest < 24
    assert f.log[:4] == [-150, 30, -30, 150]
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_드는_동안_떨어지면_실패(monkeypatch):
    said = []
    monkeypatch.setattr(tp, "note", said.append)
    Sim([BENCH, *hammer()], ["", ""], slip=True).run(1)
    assert len(said) == 1 and "실패" in said[0]


@pytest.mark.parametrize("width", [5, 15, 24, 40, 65])
@pytest.mark.parametrize("top", [6, 10, 15, 24, 40])
@pytest.mark.parametrize("floor", [0, 8])
def test_고무_면이_가운데에_오고_놓쳐도_바닥에_안_닿음(width, top, floor):
    close_to = max(width - 10, 0)
    got = grip_height(CFG["table_z"], 1.0, width, close_to, top, floor)
    if got is None:
        return
    z, tip, raised = got
    ground = TABLE + floor
    assert min(z - tip_length(w, 1.0) for w in np.linspace(close_to, 100, 50)) >= ground + CLEAR - 1e-6
    assert np.isclose(z - tip_length(width, 1.0) - ground, tip) and tip <= top - 4
    assert raised or np.isclose(tip + PAD, top / 2)


def test_바닥_여유를_줄이면_그만큼_깊게_물고_놓쳐도_닿지_않음():
    args = TABLE + tp.TIP, 1.0, 31.5, 21.5, 17.9
    usual, deep = grip_height(*args), grip_height(*args, clear=0.5)
    assert usual[1] - deep[1] == pytest.approx(CLEAR - 0.5)
    assert deep[0] - tip_length(21.5, 1.0) - TABLE == pytest.approx(0.5)


@pytest.mark.parametrize("cls", ["pick", "tilt"])
@pytest.mark.parametrize("argv, want", [([], (40, 0.5)), (["--force", "20", "--clear", "3"], (20, 3.0))])
def test_힘과_바닥_여유가_그리퍼까지_전해짐(cls, argv, want, monkeypatch, tmp_path):
    from gt_control.measure import tool_tilt as tt
    module, name = (tp, "Pick") if cls == "pick" else (tt, "Tilt")
    forces, made = [], []

    class Robot(getattr(module, name)):
        def __init__(self, _):
            self.rg = self
            made.append(self)

        def check_ready(self):
            return 0

        def move(self, width, force):
            forces.append(force)

        def wait(self):
            return 0

        def width(self):
            return 0.0

        def run(self, times):
            self.fingers(10)

        def close(self):
            pass
    monkeypatch.setattr(module, name, Robot)
    monkeypatch.setattr(tp.settings, "load", dict)
    monkeypatch.setattr(tt.torque_log, "OUT", tmp_path)
    monkeypatch.setattr("signal.signal", lambda *_: None)
    monkeypatch.setattr("sys.argv", ["x", "run", *argv])
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    module.main()
    assert (forces[0], made[0].clear) == want


@pytest.mark.parametrize("argv", [["--force", "50"], ["--clear", "0"], ["--clear", "11"], ["--clear", "nan"], ["--clear", "a"]])
def test_잘못된_힘과_여유는_거절(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["tool_pick", "run", *argv])
    with pytest.raises(SystemExit):
        tp.main()


def test_얇으면_바닥_가까이까지_내려가고_너무_얇으면_거절():
    assert grip_height(42.6, 1.0, 24, 14, 40)[2] is False
    z, tip, raised = grip_height(42.6, 1.0, 24, 14, 11)      # 2026-12-28에 미끄러진 몽키스패너
    assert raised and 3 < tip < 4.5
    assert grip_height(42.6, 1.0, 24, 14, 5) is None


@pytest.mark.parametrize("cls", ["pick", "tilt"])
def test_헛집으면_잡음_신호가_켜져도_들지_않음(cls, monkeypatch, tmp_path):
    from gt_control.measure import tool_tilt as tt

    class Misses:
        def move(self, width, force):
            self.opening, self.got = width, width < 40

        def status(self):
            return grip.GRIPPED if self.got else 0

        def measure(self, text):
            return np.zeros((5, 13))
    f = type("F", (Misses, Sim, tt.Tilt) if cls == "tilt" else (Misses, Sim), {"connect_torque": lambda self: None})(
        [BENCH, *hammer()], ["", ""])
    f.run(1)
    assert f.log == ([-150, 150] if cls == "tilt" else [-150, 150])


def test_손끝이_내려오는_길이는_OnRobot_도면과_같음():
    from gt_control.common.robot import finger_reach
    assert abs(finger_reach(0) - finger_reach(110) - (213 - 174)) < 1


@pytest.fixture
def photo(monkeypatch):
    """책상을 수직으로 본 깊이 사진. 로봇은 화면에 없다."""
    monkeypatch.setattr(tp, "inside", lambda points, q, extra: np.zeros(len(points), bool))
    dep = np.full((720, 1280), 500, np.uint16)
    T = np.diag([1., -1., -1., 1.])
    T[2, 3] = 500
    return dep, K, T, 0, None


def test_상자에_걸친_공구를_전체에서_찾음(photo):
    dep = photo[0]
    dep[300:340, 90:410] = 475
    dep[10:55, 500:950] = 475                         # 더 크지만 상자 밖
    areas = []
    got = tp.find(*photo, widen=True, refine=True, on_roi=areas.append)
    assert areas == [tp.ROI, (0, 0, 1280, 720)]
    assert got.outline[:, 0].min() == 90 and got.outline[:, 0].max() == 409


def test_상자_끝에_닿아야_넓힘(photo):
    x, y, w, h = tp.ROI
    for gap in (2, 0):
        end = x + w - gap
        photo[0][300:340, 800:end] = 475
        line = np.array([[800, 300], [end - 1, 300], [end - 1, 339], [800, 339]])
        for outlines in ([], [line]):
            areas = []
            tp.find(*photo, outlines=outlines, widen=True, on_roi=areas.append)
            assert areas == ([tp.ROI] if gap else [tp.ROI, tp.WHOLE])


def test_화면_끝에서_잘리면_거절(photo):
    photo[0][300:340, :410] = 475
    with pytest.raises(Stop, match="화면 밖으로"):
        tp.find(*photo, widen=True, refine=True)


@pytest.mark.parametrize("color", [False, True])
def test_상자에_비슷하게_걸친_후보가_둘이면_멈춤(photo, rings, color):
    bgr, hole = rings
    if color:
        bgr[450:550] = bgr[280:380]                     # 깊이에는 하나만 보인다
    else:
        photo[0][450:550] = photo[0][280:380]
    with pytest.raises(Stop, match="공구가 2개" if color else "여러 개"):
        tp.find(*photo, hole=hole, bgr=bgr if color else None, widen=True, refine=True)


@pytest.mark.parametrize("left", [90, 180])
def test_깊이_후보_둘_중_화면에서_하나만_찾아도_멈춤(photo, left):
    photo[0][300:340, 90:410] = 475
    photo[0][450:490, 90:410] = 475
    line = np.array([[left, 300], [409, 300], [409, 339], [left, 339]])
    with pytest.raises(tp.Unclear, match="여러 개"):
        tp.find(*photo, outlines=[line], widen=True)


def test_화면에서_작은_후보만_찾아도_많이_겹친_쪽을_고름(photo):
    photo[0][300:340, 90:460] = 475
    photo[0][450:490, 90:260] = 475
    line = np.array([[90, 450], [259, 450], [259, 489], [90, 489]])
    got = tp.find(*photo, outlines=[line], widen=True)
    assert not got.by_eye and got.outline[:, 1].min() == 300


def test_화면_윤곽도_넓힌_뒤_상자와_겹친_넓이로_고름(photo):
    line = np.array([[90, 300], [409, 300], [409, 339], [90, 339]])
    photo[0][300:340, 90:410] = 475
    photo[0][450:490, 90:410] = 475
    other = line + [0, 150]
    with pytest.raises(Stop, match="여러 개"):
        tp.find(*photo, outlines=[line, other], widen=True, refine=True)
    other[1:3, 0] = 270
    got = tp.find(*photo, outlines=[other, line], widen=True, refine=True)
    assert got.by_eye and got.outline[:, 1].min() == 300


def test_상자_밖_후보가_둘이면_멈춤(photo):
    photo[0][10:50, 200:520] = 475
    photo[0][660:700, 400:720] = 475
    areas = []
    with pytest.raises(Stop, match="솟은 물건이 없"):
        tp.find(*photo, widen=True, refine=True, on_roi=areas.append)
    assert areas == [tp.ROI]


def test_상자가_비고_밖에_공구가_하나면_멈춤(photo):
    photo[0][10:50, 200:520] = 475
    areas = []
    with pytest.raises(Stop, match="솟은 물건이 없"):
        tp.find(*photo, widen=True, refine=True, on_roi=areas.append)
    assert areas == [tp.ROI]


def test_직접_준_상자_밖은_안_봄(photo):
    photo[0][300:340, 90:410] = 475
    with pytest.raises(Stop, match="밖으로"):
        tp.find(*photo, roi=(200, 60, 900, 580), widen=True, refine=True)


def test_전체에서_찾아도_손가락_자리의_물건을_거절(photo):
    photo[0][35:75, 300:620] = 475
    photo[0][5:22, 430:490] = 475
    with pytest.raises(Stop, match="다른 물건"):
        tp.find(*photo, widen=True, refine=True)


def test_상자_안에서_찾아도_상자_밖_손가락_자리를_확인함(photo):
    photo[0][62:102, 300:620] = 475
    photo[0][25:45, 430:490] = 475
    areas = []
    with pytest.raises(tp.Blocked, match="손가락이 내려갈 자리"):
        tp.find(*photo, widen=True, on_roi=areas.append)
    assert areas == [tp.ROI]


def test_컬러_윤곽과_그림자_그리고_잘못된_컬러(photo):
    photo[0][300:340, 300:620] = 475
    bgr = np.full((720, 1280, 3), 200, np.uint8)
    bgr[300:350, 300:620] = 155                       # 옅은 그림자
    bgr[304:338, 300:620] = 40
    got = tp.find(*photo, bgr=bgr, widen=True, refine=True)
    assert got.outline[:, 1].min() == 304 and got.outline[:, 1].max() == 337
    assert got.top == pytest.approx(25)
    bgr[290:350, 290:630] = 40                        # 깊이보다 너무 넓다
    assert np.array_equal(tp.find(*photo, bgr=bgr, widen=True, refine=True).outline, tp.find(*photo).outline)


def test_같은_가운데에서_돌아가면_다시_찾음(photo):
    photo[0][300:340, 300:620] = 475
    f = tp.find(*photo)
    g = f.grasp
    assert not tp.same_tool(f, f._replace(grasp=g._replace(handle_deg=g.handle_deg + 6)))
    back = f._replace(grasp=g._replace(handle_deg=g.handle_deg + 180))
    assert tp.same_tool(f, back)
    assert not tp.same_tool(f._replace(grasp=g._replace(head=True)), back)
    assert not tp.same_tool(f, f._replace(grasp=g._replace(point=np.add(g.point, [0, 6]))))
    assert not tp.same_tool(f._replace(hole=(0, 0, 22)), f._replace(hole=(0, 6, 22)))


@pytest.mark.parametrize("reverse", [False, True])
def test_끝_폭이_문턱에서_흔들려도_같은_공구임(photo, reverse):
    from gt_control.measure.tool_balance import Balance
    from gt_control.measure.tool_tilt import Tilt

    dep, K, T, table, q = photo
    K = K.copy()
    K[0, 0] = K[1, 1] = 950                            # 공구 위에서 한 픽셀이 0.5mm
    if reverse:
        a = np.radians(210)
        T[:2, :2] = [[np.cos(a), np.sin(a)], [np.sin(a), -np.cos(a)]]
    dep[295:365, 300:620] = 475
    for cls in (Tilt, Balance):
        p = object.__new__(cls)
        p.K, p.camera, p.table, p.roi = K, lambda _: T, table, tp.WHOLE
        dep[:, 540:620] = 500
        dep[285:375, 540:620] = 475                     # 90 / 70
        before = p.find(dep, q)
        dep[284:376, 540:620] = 475                     # 92 / 70
        now = p.find(dep, q)
        assert not before.grasp.head and now.grasp.head
        if reverse:
            assert before.grasp.handle_deg == pytest.approx(30, abs=1)
            assert now.grasp.handle_deg == pytest.approx(210, abs=1)
        assert tp.same_tool(before, now) and tp.same_tool(now, before)


def test_가운데를_클릭한_망치의_머리가_뒤집히면_다시_찾음(photo):
    dep = photo[0]
    dep[300:340, 300:620] = 475
    dep[260:380, 580:620] = 475
    before = tp.find(*photo, tp.WHOLE, at=(0, 0), exact=True)
    dep[:, 300:620] = dep[:, 300:620][:, ::-1]
    now = tp.find(*photo, tp.WHOLE, at=(0, before.grasp.handle_deg), exact=True)
    assert before.grasp.head and not now.grasp.head
    assert not tp.same_tool(before, now)


@pytest.fixture
def rings(photo):
    bgr = np.full((720, 1280, 3), 200, np.uint8)
    bgr[318:343, 130:351] = 80
    for x, outer, inner in ((130, 33, 20), (350, 28, 15)):
        cv2.circle(bgr, (x, 330), outer, (80,) * 3, -1)
        cv2.circle(bgr, (x, 330), inner, (200,) * 3, -1)
    photo[0][bgr[:, :, 0] == 80] = 488
    return bgr, dict(size=22.6, grip=62.0, thick=7.0)


def test_렌치가_상자에_걸쳐도_넓혀_찾음(photo, rings):
    bgr, hole = rings
    areas = []
    got = tp.find(*photo, bgr=bgr, hole=hole, widen=True, refine=True, on_roi=areas.append)
    assert areas == [tp.ROI, tp.WHOLE]
    distance = photo[2][2, 3] - hole["thick"]
    assert abs(got.hole[0] - (130 - K[0, 2]) * distance / K[0, 0]) < 3


def outline_of(mask):
    return cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0].astype(float)


@pytest.mark.parametrize("by_yolo", [True, False])
def test_상자에_걸친_렌치를_다른_물건_사이에서_고름(photo, rings, by_yolo):
    bgr, hole = rings
    line = outline_of(bgr[:, :, 0] == 80)
    bgr[500:530, 400:640] = 80                               # 상자 안에 온전히 들어온 다른 물건
    photo[0][500:530, 400:640] = 480
    areas = []
    got = tp.find(*photo, bgr=bgr, hole=hole, regions=[line] if by_yolo else None, widen=True, refine=True, on_roi=areas.append)
    distance = photo[2][2, 3] - hole["thick"]
    assert areas == [tp.ROI, tp.WHOLE] and abs(got.hole[0] - (130 - K[0, 2]) * distance / K[0, 0]) < 3


def test_YOLO가_고른_것이_맞지_않으면_깊이로_넘어가지_않음(photo, rings, monkeypatch):
    bgr, hole = rings
    bgr[500:530, 400:640] = 80
    monkeypatch.setattr(tp, "find_depth", lambda *a, **kw: pytest.fail("깊이로 다시 찾음"))
    wrong = np.array([[400, 500], [639, 500], [639, 529], [400, 529]], float)
    outside = np.array([[20, 100], [60, 100], [60, 300], [20, 300]], float)
    for line in (wrong, outside):
        with pytest.raises(tp.Several):
            tp.find(*photo, bgr=bgr, hole=hole, regions=[line], widen=True, refine=True)


@pytest.mark.parametrize("left", [97, 115])
def test_화면_윤곽_안의_두_구멍을_깊이로_찾음(photo, rings, left):
    bgr, hole = rings
    line = cv2.findContours((bgr[:, :, 0] == 80).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    line[:, 0, 0] = np.maximum(line[:, 0, 0], left)       # 화면에서 큰 고리의 왼쪽을 놓친 경우
    got = tp.find(*photo, outlines=[line[:, 0]], hole=hole, widen=True)
    assert got.by_eye and got.hole[2] == pytest.approx(22, abs=2)


def test_작은_고리만_보이면_멈춤(photo, rings):
    bgr, hole = rings
    bgr[:] = 200
    got = tp.find(*photo, bgr=bgr, hole=hole, widen=True, refine=True)
    assert got.hole[2] == pytest.approx(22, abs=2)
    cv2.circle(photo[0], (130, 330), 20, 488, -1)
    with pytest.raises(Stop, match="컬러 사진.*깊이.*양 끝"):
        tp.find(*photo, bgr=bgr, hole=hole, widen=True, refine=True)


def test_깊이가_빠진_곳은_큰_구멍이_아님(photo, rings):
    _, hole = rings
    cv2.circle(photo[0], (130, 330), 20, 0, -1)
    with pytest.raises(Stop, match="양 끝"):
        tp.find(*photo, hole=hole, widen=True, refine=True)


def test_컬러_실패_뒤_깊이로_찾은_장애물도_그대로_알림(photo, rings):
    bgr, hole = rings
    bgr[:] = 200
    photo[0][390:405, 230:260] = 475
    with pytest.raises(tp.Blocked, match="손가락이 내려갈 자리에 다른 물건"):
        tp.find(*photo, bgr=bgr, hole=hole, widen=True, refine=True)


def test_장애물로_멈추면_깊이로_다시_찾지_않음(photo, rings, monkeypatch):
    bgr, hole = rings
    photo[0][390:405, 230:260] = 475
    monkeypatch.setattr(tp, "find_depth", lambda *a, **kw: pytest.fail("깊이로 다시 찾음"))
    with pytest.raises(tp.Blocked, match="손가락이 내려갈 자리에 다른 물건"):
        tp.find(*photo, bgr=bgr, hole=hole, widen=True, refine=True)


@pytest.mark.parametrize("world, word", [
    ([], "솟은 물건이 없"),
    ([*hammer(), box((*(SPOT + [-22, 38]), 30), (20, 20, 36))], "다른 물건|길쭉|폭이"),
    ([box((370, 60, 30), (90, 90, 36))], "길쭉"),
])
def test_집으면_안_되는_경우(world, word):
    f = Sim([BENCH, *world])
    f.q = tp.look_pose()
    with pytest.raises(Stop, match=word):
        tp.find(f.look("")[1], K, f.camera(f.q), TABLE, f.q)


def test_바닥_높이가_설정과_다르면_움직이지_않음():
    f = Sim([box((450, 0, TABLE + 20 - 100), (1400, 1400, 200)), *hammer(floor=TABLE + 20)], ["", "q"])
    f.run(1)
    assert f.log == [] and f.path is None


def drawn(f, x0, x1, half, at=SPOT, deg=30.0):
    """바닥의 공구 좌표 네모(길이 방향 x0~x1, 폭 2*half)를 화면의 윤곽으로"""
    a = np.radians(deg)
    P = np.array([[x0, -half], [x1, -half], [x1, half], [x0, half]], float) @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + at
    return f.project(f.camera(f.q), np.c_[P, np.full(4, TABLE + 20.0)])


def test_화면_윤곽이_있으면_그것을_쓰고_높이는_깊이로_정함():
    f = Sim([BENCH, *hammer()])
    dep = f.look("")[1]
    f.outlines = [drawn(f, -95, 95, 14)]
    got = f.find(dep, f.q)
    assert got.by_eye and abs(got.grasp.length - 190) < 6 and abs(got.top - 24) < 3
    f.outlines = []
    assert not f.find(dep, f.q).by_eye


@pytest.mark.parametrize("line", ["납작한 것", "상자 밖"])
def test_공구가_아닌_화면_윤곽은_버리고_깊이로_찾음(line):
    f = Sim([BENCH, *hammer()])
    f.outlines = [drawn(f, -60, 60, 10, at=SPOT + [0, 130])] if line == "납작한 것" else [np.array([[1200, 100], [1270, 100], [1270, 400], [1200, 400]])]
    got = f.find(f.look("")[1], f.q)
    assert not got.by_eye and np.hypot(*np.subtract(got.middle, SPOT)) < 5


def test_찾은_뒤_옮기면_다시_찾음():
    f = Sim([BENCH, *hammer()], ["", "", "q"])
    old, count = f.look, []

    def look(note):
        count.append(note)
        if "그대로" in note:
            f.world = [BENCH, *hammer(SPOT + [0, 30])]
        return old(note)
    f.look = look
    f.run(1)
    assert f.log == [] and sum("그대로" in c for c in count) == 1


def test_팔이_움직여도_윤곽이_공구를_따라가고_오므리면_사라짐():
    f = Sim([BENCH, *hammer()])
    f.q = tp.look_pose()
    f.shots = [("bench", f.look("")[1], f.q.copy())]
    f.aim(f.look("")[1], f.q)

    def green():
        img = f.paint(np.zeros((720, 1280, 3), np.uint8))
        return np.argwhere((img == (0, 220, 0)).all(-1))[:, ::-1]
    before = green().mean(0)
    f.q = f.q + [4, 3, -2, 0, 3, 8]
    now, real = green(), tp.find(f.look("")[1], K, f.camera(f.q), TABLE, f.q).outline
    assert np.linalg.norm(now.mean(0) - before) > 40         # 화면에서는 많이 움직였다
    away = np.linalg.norm(now[:, None] - real[None], axis=2).min(1)
    assert np.percentile(away, 95) < 12                      # 새 자리에서 다시 찾은 윤곽과 겹친다(픽셀)
    f.caught(24.0, True)
    assert not len(green())


def test_팔의_케이블이_가까이_보여도_멀어지는_길은_감():
    from gt_control.common.space import MARGIN, Space, between
    from gt_control.common.tool_shoot import HOME
    s = Space(11.6, HOME)
    s.free[:] = True
    s.solid[:] = s.centers[..., 2] < 11.6
    start = np.array(tp.look_pose(), float)
    away, closer = start + [12, 0, 0, 0, 0, 0], start + [-12, 0, 0, 0, 0, 0]
    near = np.linalg.norm(s.centers - [140, 180, 250], axis=-1) < 25
    s.solid |= near                                          # 실기에서 케이블이 보인 자리
    s.refresh()
    assert 30 < s.room(start)[1] < MARGIN
    assert not s.clear(between(start, away))
    s.stand(start)
    assert s.clear(between(start, away)) and not s.clear(between(start, closer))


def at_pixel(f, x, y):
    """화면의 (x, y)에 보이는 바닥의 자리"""
    T = f.camera(f.q)
    way = T[:3, :3] @ np.linalg.inv(f.K) @ [x, y, 1]
    return (T[:3, 3] + way * (TABLE - T[2, 3]) / way[2])[:2]


@pytest.mark.parametrize("by_eye", [True, False])
def test_상자가_없으면_화면_가장자리의_공구도_찾음(by_eye):
    f = Sim([])
    f.q = tp.look_pose()
    at = at_pixel(f, 1080, 360)                              # 전에는 노란 상자의 오른쪽 끝(1120)에 걸렸다
    f.world = [BENCH, *hammer(at, 0)]
    dep = f.look("")[1]
    f.outlines = [drawn(f, -95, 95, 14, at, 0)] if by_eye else []
    f.widen = False
    with pytest.raises(Stop, match="찾는 범위 밖"):
        f.find(dep, f.q)
    f.roi = tp.WHOLE
    got = f.find(dep, f.q)
    assert got.by_eye == by_eye and np.hypot(*np.subtract(got.middle, at)) < 6 and abs(got.floor - TABLE) < 2


@pytest.mark.parametrize("by_eye", [True, False])
def test_상자가_없어도_가장자리의_큰_물건보다_가운데의_공구가_먼저임(by_eye):
    f = Sim([])
    f.q = tp.look_pose()
    side, f.roi = at_pixel(f, 1200, 360), tp.WHOLE
    f.world = [BENCH, *hammer(), box((*side, TABLE + 20), (60, 260, 40))]
    dep = f.look("")[1]
    f.outlines = [drawn(f, -30, 30, 130, side, 0), drawn(f, -95, 95, 14)] if by_eye else []
    got = f.find(dep, f.q)
    assert got.by_eye == by_eye and np.hypot(*np.subtract(got.middle, SPOT)) < 5


def test_화면에_공구의_가운데를_흰_점으로_그림():
    f = Sim([])
    f.q, f.roi, f.world = tp.look_pose(), tp.WHOLE, [BENCH, *hammer()]
    f.shots = [f.look("")]
    _, dep, q = f.shots[0]
    f.aim(dep, q)
    f.found = f.found._replace(middle=tuple(np.add(f.found.middle, (20, 0))))      # 잡을 점과 겹치지 않게
    img = f.paint(np.zeros((720, 1280, 3), np.uint8))
    want = f.project(f.camera(q), np.array([[*f.found.middle, f.found.floor + f.found.top]]))[0]
    white = np.argwhere((img == 255).all(-1))[:, ::-1]
    assert len(white) > 40 and np.linalg.norm(white.mean(0) - want) < 2


def test_찾는_범위를_그리지_않고_잘린_공구는_멈춤():
    f = Sim([])
    f.q, f.marks, f.roi = tp.look_pose(), (), tp.WHOLE
    img = np.zeros((720, 1280, 3), np.uint8)
    assert not f.paint(img.copy()).any()
    f.roi = tp.ROI
    assert not f.paint(img.copy()).any()
    f.roi, f.world = tp.WHOLE, [BENCH, *hammer(at_pixel(f, 1270, 360), 0)]
    with pytest.raises(Stop, match="화면 밖"):
        f.find(f.look("")[1], f.q)
