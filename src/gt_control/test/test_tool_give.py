"""가상 작업장에서 집기부터 건네기까지 돌려 본다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
from types import SimpleNamespace

import numpy as np
import pytest
from test_scene_scan import BENCH
from test_tool_pick import Sim, Slips, hammer

from gt_control.pick import tool_give as tg
from gt_control.pick import tool_pick as tp
from gt_control.common.auto_calib import pose_to_mat
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import TIP


class GiveSim(tg.Give, Sim):
    """hand(기다린 시간)이 사람이 당기는 힘을 준다."""
    got = False

    def __init__(self, *a, hand=lambda t: (6, 0, 0) if t > 3 else (0, 0, 0), **kw):
        super().__init__(*a, **kw)
        self.hand, self.begun, self.n, self.opened, self.asked = hand, None, 0, [], []

    def state(self):
        return 1

    def height(self, pose):                              # Sim은 tip을 다른 뜻으로 쓴다
        return (pose_to_mat(pose) @ [0, 0, TIP, 1])[2] - self.table

    def load(self, max_tilt=45, min_tip=0):
        super().load()
        self.now = self.posx()
        if self.height(self.now) < min_tip:
            raise Stop("팔이 너무 낮습니다")

    def push(self):
        if self.begun is None:
            self.begun = tg.time.monotonic()
        self.n += 1
        return np.array([-0.8, -0.8, -2.6]) + self.hand(tg.time.monotonic() - self.begun) + 0.1 * (-1) ** self.n

    def move(self, width, force):
        if width > self.opening:
            self.opened.append((self.q.copy(), self.got))
        super().move(width, force)

    def ask(self, text, note):
        self.asked.append(note)
        return super().ask(text, note)


class GiveSlips(Slips, GiveSim):
    """push와 watch는 이 시험에서도 가상의 것을 쓴다."""
    push, watch = GiveSim.push, Sim.watch


@pytest.fixture(autouse=True)
def quiet(tmp_path, monkeypatch):
    now = [0.0]

    def sleep(s):
        now[0] += s
    monkeypatch.setattr(tp.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(tp, "note", lambda _: None)
    monkeypatch.setattr(tg, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=sleep))


def at_home(f):
    return np.abs(f.q - tp.HOME).max() < 0.1


def test_집어서_홈에서_당기면_놓음():
    f = GiveSim([BENCH, *hammer()], ["", "", ""])
    f.run()
    assert f.log == [-150, 150]                                      # 집어서 올린 뒤 다시 내려가지 않는다
    assert [held for _, held in f.opened][-1] and np.abs(f.opened[-1][0] - tp.HOME).max() < 0.1
    assert f.held is None and not f.status() and at_home(f)
    assert f.asked[-1] == "공구를 가져가세요"


@pytest.mark.parametrize("deg", [0, 60, 90, 135])
def test_망치_방향이_달라도_홈까지_들고_감(deg):
    f = GiveSim([BENCH, *hammer(deg=deg)], ["", "", ""])
    f.run()
    assert f.done and at_home(f)


def test_당기지_않으면_쥐고_있다가_다시_기다림():
    f = GiveSim([BENCH, *hammer()], ["", "", "", ""], hand=lambda t: (6, 0, 0) if t > 25 else (0, 0, -8))
    f.run()
    assert f.asked[-2:] == ["공구를 쥐고 있습니다", "공구를 가져가세요"] and f.done


def test_그만두면_쥔_채로_끝냄():
    f = GiveSim([BENCH, *hammer()], ["", "", "q"], hand=lambda t: (0, 0, 0))
    with pytest.raises(Stop, match="gripopen"):
        f.run()
    assert f.status() and f.held and at_home(f)


def test_드는_중에_놓치면_홈으로_들고_가지_않음():
    f = GiveSlips([BENCH, *hammer()], ["", "", "q"])
    f.when = "들기"
    f.run()
    assert not f.done and f.begun is None                            # 당기기를 기다리지 않는다


def test_기다리는_중에_놓치면_멈춤():
    f = GiveSlips([BENCH, *hammer()], ["", "", ""])
    f.hand = lambda t: (f.lose() if t > 1 else None) or (0, 0, 0)
    with pytest.raises(Stop, match="놓쳤"):
        f.run()


def test_못_잡으면_건네지_않음():
    f = GiveSim([BENCH, *hammer()], ["", "", "q"])
    f.thing = 0
    f.run()
    assert not f.done and f.begun is None


def test_망치가_지나갈_자리에_물건이_있으면_집지_않음():
    f = GiveSim([BENCH, *hammer(deg=90)], ["", ""])
    f.q = tp.look_pose()
    f.begin()
    _, dep, q = f.look("")
    f.aim(dep, q)
    way = tg.between(f.path[-1], tp.HOME)
    assert f.tool_clear(way)
    tip = max(f.marks[0], key=lambda p: np.linalg.norm(p[:2] - f.found.grasp.point))
    i, _ = f.space.cells((tip + [0, 0, tg.ABOVE])[None])
    f.space.solid[tuple(i.T)] = True
    f.space.refresh()
    assert not f.tool_clear(way)


def test_이미_쥐고_있으면_시작하지_않음(monkeypatch):
    monkeypatch.setattr(tp.Pick, "connect_gripper", lambda self: None)
    f = tg.Give.__new__(tg.Give)
    f.rg = SimpleNamespace(status=lambda: tg.grip.GRIPPED)
    with pytest.raises(Stop, match="이미"):
        f.connect_gripper()


def low(answers, tip=-22.0):
    """벌린 채 책상 가까이에서 시작한다. tip은 닫은 손끝 기준 높이고, 12-30 실기에서 -22mm였다."""
    f = GiveSim([BENCH, *hammer()], answers)
    f.opening = 100.0
    pose = f.posx()
    pose[2] -= f.height(pose) - tip
    f.start_line(pose, 1)
    f.log.clear()
    return f


def test_낮으면_수직으로_올라간_뒤_이어_감():
    f = low(["", "", "", ""])
    at, start = np.array(f.posx()[:2]), []
    line = f.start_line
    f.start_line = lambda pose, vel: (start.append(pose[:3]), line(pose, vel))
    f.run()
    assert f.log == [172, -150, 150] and np.allclose(start[0][:2], at, atol=0.5)
    assert f.done and at_home(f)


@pytest.mark.parametrize("what", ["run", "check"])
def test_그만두거나_check면_낮아도_움직이지_않음(what):
    f = low(["q"])
    q = f.q.copy()
    with pytest.raises(Stop):
        getattr(f, what)()
    assert not f.log and not f.moves and np.allclose(f.q, q)


def test_잡을_곳만_바뀌면_그대로고_공구가_옮겨지면_아님():
    f = GiveSim([BENCH, *hammer()])
    f.q = tp.look_pose()
    f.begin()
    _, dep, q = f.look("")
    a = f.find(dep, q)
    slid = a._replace(grasp=a.grasp._replace(point=np.add(a.grasp.point, [0, 28, 0][:len(a.grasp.point)])))
    assert not tp.same_tool(a, slid) and f.same(a, slid)
    assert not f.same(a, slid._replace(middle=np.add(a.middle, [8, 0, 0][:len(a.middle)])))
    turned = a.grasp._replace(handle_deg=a.grasp.handle_deg + 10)
    assert not f.same(a, a._replace(grasp=turned))


@pytest.mark.parametrize("argv", [["--pull", "1"], ["--pull", "30"], ["--pull", "a"], ["--force", "50"]])
def test_잘못된_옵션은_거절(argv, monkeypatch):
    monkeypatch.setattr("sys.argv", ["tool_give", "run", *argv])
    with pytest.raises(SystemExit):
        tg.main()
