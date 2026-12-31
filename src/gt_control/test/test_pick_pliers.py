"""롱노즈의 한쪽 손잡이를 깊이로 찾아 집는다. 가상 작업장만 쓴다."""
import cv2
import numpy as np
import pytest
from gt_vision import plier
from gt_vision.grasp import CannotGrasp
from test_scene_scan import BENCH, K, TABLE, box, render
from test_tool_pick import Sim

from gt_control.pick import tool_pick as tp
from gt_control.common.robot import Stop

AT = np.array([380.0, 40.0])
# 2026-12-29 사진에서 자로 어림한 롱노즈. 관절 아래가 (0, 0), 날이 +y. 두께는 재지 않아 12로 뒀다
HANDLE = [(9, 4), (20, -20), (33, -42), (39, -60), (38, -78)]
JAW = [(6, 12), (11, 28), (13, 50)]


def sticks(jaws=True):
    """(시작, 끝, 폭, 두께)들"""
    out = [((-9, 6), (9, 6), 14, 10)]
    for s in (-1, 1):
        out += [((s * a[0], a[1]), (s * b[0], b[1]), 12, 12) for a, b in zip(HANDLE, HANDLE[1:])]
        if jaws:
            out += [((s * a[0], a[1]), (s * b[0], b[1]), 7, 8) for a, b in zip(JAW, JAW[1:])]
    return out


def turn(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def longnose(deg=0.0, at=AT, jaws=True):
    R, out = turn(deg), []
    for a, b, wide, thick in sticks(jaws):
        a, b = R @ a + at, R @ b + at
        d = b - a
        L = np.eye(3)
        L[:2, 0], L[:2, 1] = d / np.linalg.norm(d), [-d[1] / np.linalg.norm(d), d[0] / np.linalg.norm(d)]
        out.append((np.array([*(a + b) / 2, TABLE + thick / 2]), L, np.array([np.linalg.norm(d) + 6, wide, thick]) / 2))
    return out


def outline(jaws=True):
    img = np.zeros((900, 900), np.uint8)
    for a, b, wide, _ in sticks(jaws):
        cv2.line(img, *[tuple(int(v * 4 + 450) for v in p) for p in (a, b)], 1, wide * 4)
    return max(cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0] / 4 - 112.5


class Dark:
    """색 사진에서 책상은 밝고 솟은 물건은 어둡게 보인다."""
    def look(self, note):
        dep = render(self.camera(self.q), self.world, step=2)
        up = tp.ground(dep, self.K, self.camera(self.q), self.table, tp.WHOLE)[3] > 4
        bgr = np.full((720, 1280, 3), 170, np.uint8)
        bgr[cv2.morphologyEx(up.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))) > 0] = 50
        self.bgr = bgr
        return bgr, dep, self.q.copy()


class SimPick(Dark, Sim):
    pass


def ready(world, answers=()):
    f = SimPick(world, answers, thing=12.0)
    f.pliers = True
    return f


def look(f):
    f.shots = [f.look("")]
    return f.shots[0][1:]


def off_handle(g, side, deg):
    """잡을 점이 진짜 손잡이의 가운뎃줄에서 벗어난 거리와, 그 마디의 방향과 손가락 방향이 직각에서 벗어난 각도"""
    p, s = turn(deg).T @ (np.array(g.point) - AT), -1 if side == "left" else 1
    best = []
    for a, b in zip(HANDLE, HANDLE[1:]):
        a, b = np.array([s * a[0], a[1]]), np.array([s * b[0], b[1]])
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        best.append((np.linalg.norm(p - a - t * (b - a)), np.degrees(np.arctan2(*(a - b)[::-1])) + deg))
    far, way = min(best)
    return far, abs((g.close_deg - way - 90 + 90) % 180 - 90)


def blocks(g, inside):
    """벌린 두 손가락(폭 20, 두께 17)의 자리에 있는 공구 윤곽 점의 수"""
    a = np.radians(g.close_deg)
    d = (inside - g.point) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return int(((np.abs(d[:, 1]) < 10) & (np.abs(d[:, 0]) > g.open_to / 2) & (np.abs(d[:, 0]) < g.open_to / 2 + 17)).sum())


@pytest.mark.parametrize("side", plier.SIDES)
@pytest.mark.parametrize("jaws", [True, False])
def test_날이_안_보여도_같은_손잡이를_고르고_손가락이_안_닿음(side, jaws):
    P = outline(jaws)
    g = plier.plan(P, side)
    assert (g.point[0] < 0) == (side == "left")
    assert off_handle(g._replace(point=tuple(np.array(g.point) + AT)), side, 0)[0] < 1.5
    assert abs(g.width - 12) < 2 and blocks(g, P) == 0
    assert np.sin(np.radians(g.handle_deg)) > 0.5                 # 손잡이에서 날 쪽으로


def test_벌어지지_않은_모양은_거절():
    for P in ([(0, 0), (150, 0), (150, 20), (0, 20)], [(0, 0), (60, 0), (60, 60), (0, 60)], [(0, 0), (1, 0)]):
        with pytest.raises(CannotGrasp):
            plier.plan(np.array(P, float), "left")


@pytest.mark.parametrize("deg", range(0, 360, 45))
def test_깊이로_두_손잡이를_찾음(deg):
    f = ready([BENCH, *longnose(deg)])
    dep, q = look(f)
    for side in plier.SIDES:
        got = tp.find(dep, K, f.camera(q), TABLE, q, side=side, widen=True)
        far, tilt = off_handle(got.grasp, side, deg)
        assert far < 3 and tilt < 12, (side, far, tilt)
        assert abs(got.grasp.width - 12) < 6 and abs(got.top - 12) < 4
        assert blocks(got.grasp, outline() @ turn(deg).T + AT) == 0


def test_색이_비슷하거나_솟은_것이_없으면_찾지_않음():
    f = ready([BENCH, *longnose()])
    bgr, dep, q = f.look("")
    with pytest.raises(Stop, match="색이 비슷"):
        tp.pliers_outline(np.full_like(bgr, 170), dep, K, f.camera(q), TABLE)
    flat = ready([BENCH]).look("")[1]                         # 책상에 그려진 롱노즈
    with pytest.raises(Stop, match="솟은 물건"):
        tp.pliers_outline(bgr, flat, K, f.camera(q), TABLE)


def wrench(at, deg=60.0, size=(170, 24, 9)):
    a = np.radians(deg)
    return np.array([*at, TABLE + size[2] / 2]), np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]), np.array(size) / 2


@pytest.mark.parametrize("deg, at", [(0, (480, 30)), (180, (270, 20)), (90, (380, -75))])
def test_옆에_더_큰_공구가_있어도_롱노즈를_고름(deg, at):
    f = ready([BENCH, *longnose(deg), wrench(at, 90.0 if deg % 180 == 0 else 0.0, (190, 40, 9))])
    f.aim(*look(f))
    assert off_handle(f.found.grasp, f.side, deg)[0] < 3


def test_롱노즈가_없거나_둘이면_집지_않음():
    f = ready([BENCH, wrench((380, 30))])
    with pytest.raises(Stop, match="벌어진 공구가 보이지"):
        f.aim(*look(f))
    f = ready([BENCH, *longnose(at=np.array([320.0, 30.0])), *longnose(at=np.array([450.0, 30.0]))])
    with pytest.raises(Stop, match="여러 개"):
        f.aim(*look(f))


def test_집었다_내려놓고_바닥에_닿지_않음(monkeypatch, tmp_path):
    monkeypatch.setattr(tp.settings, "DATA_DIR", str(tmp_path))
    said = []
    monkeypatch.setattr(tp, "note", said.append)
    monkeypatch.setattr(tp, "HOLD", 0.05)
    f = ready([BENCH, *longnose(90)], [""] * 4)
    f.run(1)
    assert len(said) == 1 and "성공" in said[0]
    assert tp.DEEP - 0.5 < f.lowest < 12 and np.abs(f.q - tp.HOME).max() < 0.1


def test_한쪽이_막히면_다른_손잡이를_잡고_다_막히면_멈춤():
    f = ready([BENCH, *longnose()])
    dep, q = look(f)
    spots = {}
    for side in plier.SIDES:
        spots[side] = tp.find(dep, K, f.camera(q), TABLE, q, side=side, widen=True).grasp

    def block(side):
        g = spots[side]
        a, s = np.radians(g.close_deg), -1 if side == "left" else 1
        d = np.array([np.cos(a), np.sin(a)])
        d *= np.sign(d[0]) * s                                    # 손잡이의 바깥쪽
        return box((*(np.array(g.point) + d * (g.open_to / 2 + 14)), TABLE + 10), (10, 10, 20))
    for side, other in (("left", "right"), ("right", "left")):
        f = ready([BENCH, *longnose(), block(side)])
        f.aim(*look(f))
        assert f.side == other and f.path is not None
    f = ready([BENCH, *longnose(), block("left"), block("right")])
    with pytest.raises(Stop, match="왼쪽.*오른쪽"):
        f.aim(*look(f))
    assert f.path is None


def test_옵션을_주어야_손잡이를_잡음(monkeypatch):
    seen = []
    monkeypatch.setattr(tp.settings, "load", dict)
    monkeypatch.setattr(tp.Pick, "__init__", lambda self, cfg: None)
    monkeypatch.setattr(tp.Pick, "close", lambda self: None)
    monkeypatch.setattr(tp.Pick, "check", lambda self: seen.append(self.pliers))
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    for argv in (["check"], ["check", "--pliers"]):
        monkeypatch.setattr("sys.argv", ["tool_pick", *argv])
        tp.main()
    assert seen == [False, True]
