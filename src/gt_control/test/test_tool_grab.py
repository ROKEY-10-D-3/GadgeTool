"""가상 작업장에서 중심 근처를 끝까지 오므려 잡아 본다(tool_grab). 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import json

import cv2
import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE
from test_tool_pick import SPOT, Slips, hammer
from test_tool_tilt import TiltSim, quick  # noqa: F401
from test_webcam_tilt import FakeSide

from gt_control.measure import webcam_tilt as wt

from gt_control.measure import tool_grab as tg
from gt_control.pick import tool_pick as tp
from gt_control.common.robot import Stop

# 가상 망치(test_tool_pick.hammer): 손잡이 166x24 두께 24(가운데 -12), 머리 24x70 두께 28(가운데 +83). 길이의 가운데가 SPOT이다
AREA = (166 * 24 * -12 + 24 * 70 * 83) / (166 * 24 + 24 * 70)
VOLUME = (166 * 24 * 24 * -12 + 24 * 70 * 28 * 83) / (166 * 24 * 24 + 24 * 70 * 28)


class GrabSim(tg.Grab, TiltSim):
    find_holes = False                                       # 구멍 찾기는 아래 HoleGrab에서 본다

    def __init__(self, deg=30.0, center="volume", answers=("",) * 3, hole=None):
        TiltSim.__init__(self, deg, 0.0, answers=answers)
        self.world = [BENCH, *hammer(deg=deg)]
        self.options = tg.parse(["check", "--tool", "hammer", "--center", center])
        self.center, self.squeezes, self.hole = center, [], hole

    def move(self, width, force):
        self.squeezes.append((width, force))
        super().move(width, force)

    def look(self, note):
        """컬러 사진에 공구를 어둡게, 구멍을 책상 색으로 그리고 깊이로도 구멍 너머 책상이 보이게 한다(test_tool_balance.HoleSim과 같다).
        hole: (가운데에서 머리 쪽 mm, 지름 mm) 또는 그런 것들의 목록"""
        _, dep, q = super().look(note)
        C, z = self.camera(q), dep.astype(float)
        v, u = np.mgrid[0:720, 0:1280]
        ray = np.stack([(u - 640) / 910, (v - 360) / 910, np.ones(u.shape)], -1)
        bgr = np.full((720, 1280, 3), 200, np.uint8)
        bgr[(z > 0) & ((ray * z[..., None]) @ C[2, :3] + C[2, 3] > TABLE + 3)] = 60
        holes = [self.hole] if self.hole and np.isscalar(self.hole[0]) else (self.hole or [])
        if holes:
            a = np.radians(self.deg)
            spot = np.zeros((720, 1280), np.uint8)
            for place, size in holes:
                at = np.linalg.inv(C) @ [*(np.array(SPOT) + place * np.array([np.cos(a), np.sin(a)])), TABLE + 24, 1]
                cv2.circle(spot, (int(910 * at[0] / at[2] + 640), int(910 * at[1] / at[2] + 360)), int(size / 2 * 910 / at[2]), 1, -1)
            hole = spot > 0
            bgr[hole] = 200
            dep = dep.copy()
            dep[hole] = np.round((TABLE - C[2, 3]) / (ray[hole] @ C[2, :3])).astype(dep.dtype)
        self.bgr = bgr
        return bgr, dep, q


class HoleGrab(GrabSim):
    find_holes = True


class SideGrab(tg.FacesHole, wt.Side, GrabSim):
    connect_gripper = GrabSim.connect_gripper                # 진짜 웹캠을 켜지 않는다


class GrabSlips(Slips, GrabSim):
    when = "들기"


@pytest.fixture(autouse=True)
def short_hold(monkeypatch):
    monkeypatch.setattr(tg, "HOLD", 0.05)


def along(f, deg):
    a = np.radians(deg)
    return float((np.array(f.found.grasp.point) - SPOT) @ [np.cos(a), np.sin(a)])


@pytest.mark.parametrize("deg", [0, 30, 200])
def test_check는_움직이지_않고_면적_중심_근처를_잡을_곳으로_보여_줌(tmp_path, deg):
    f = GrabSim(deg, "area")
    before = f.q.copy()
    f.check()
    s = f.spot
    assert s.on_tool and abs(abs(s.center) - AREA) < 5
    assert abs(abs(along(f, deg)) - AREA) < 6                # 실제로 그 근처를 잡으려 한다
    assert f.path is not None and np.array_equal(f.q, before) and f.log == [] and f.squeezes == []
    assert len(list(tmp_path.glob("grab_check_*.png"))) == 3                 # 그린 것, 원본, 깊이
    assert np.hypot(*(f.center_at[:2] - SPOT)) == pytest.approx(AREA, abs=5)


def test_부피_중심은_두꺼운_머리_쪽으로_더_감():
    f = GrabSim(30, "volume")
    f.check()
    a = np.radians(30)
    area, volume = ((p[:2] - SPOT) @ [np.cos(a), np.sin(a)] for p in (f.area_at, f.center_at))
    assert volume - area == pytest.approx(VOLUME - AREA, abs=2)
    assert volume == pytest.approx(VOLUME, abs=5) and "부피 중심" in f.spot.why


def test_깊이가_거의_없으면_면적_중심을_씀(monkeypatch):
    f = GrabSim(30, "volume")
    monkeypatch.setattr(f, "volume", lambda *_: (np.zeros((0, 2)), np.zeros(0), 0.1))
    f.check()
    assert "면적 중심" in f.spot.why and np.allclose(f.center_at, f.area_at)


def test_손가락이_들어갈_곳이_없으면_멈춤(monkeypatch):
    f = GrabSim(30)
    monkeypatch.setattr(tg.grip_spot, "WIDEST", 20.0)          # 어디서도 손가락이 벌어지지 못하게
    with pytest.raises(Stop, match="없습니다"):
        f.check()


def test_run은_0mm_40N으로_잡아_들었다가_내려놓고_홈으로(tmp_path):
    f = GrabSim(30)
    f.run(1)
    shut = [m for m in f.squeezes if m[0] < 10]
    assert shut == [(tg.SHUT, 40)]                            # 끝까지, RG2 최대 힘으로 한 번 오므렸다
    assert f.lowest > 0                                       # 손끝이 바닥에 닿지 않았다
    assert tg.LIFT in f.log and np.abs(f.q - tp.HOME).max() < 0.1
    assert f.held is None and f.squeezes[-1][0] > 30          # 내려놓고 벌렸다
    folder, = tmp_path.glob("pick_*")
    assert (folder / "01.png").exists()


def test_run에서_들다_놓치면_닫힌_채_올라가고_홈으로():
    f = GrabSlips(30, answers=("",) * 3)
    f.run(1)
    assert f.slid_out and f.lowest > 0                            # 들다 놓쳤고, 손끝은 바닥에 닿지 않았다
    assert f.held is None and np.abs(f.q - tp.HOME).max() < 0.1
    assert [m for m in f.squeezes if m[0] < 10] == [(tg.SHUT, 40)]


def test_잡은_공구를_들_때만_힘_검사를_끔(monkeypatch):
    seen, before = [], tg.Balance.watch

    def watch(self, go, left, limit, text):
        seen.append((text, self.push_limit))
        return before(self, go, left, limit, text)
    monkeypatch.setattr(tg.Balance, "watch", watch)
    f = GrabSim(30)
    f.run(1)
    assert (tg.LIFTING, None) in seen                        # 들 때는 보지 않는다
    others = [limit for text, limit in seen if text != tg.LIFTING]
    assert others and all(limit == tg.PUSH_LIMIT for limit in others)   # 내려가기, 오가기는 그대로 본다
    assert any(text == "이동: 내려가기" for text, _ in seen)
    assert f.push_limit == tg.PUSH_LIMIT


def test_바닥_여유는_기본_마이너스_1mm이고_마이너스_1까지만_받음():
    assert tg.parse(["run"]).clear == -1
    assert tg.parse(["run", "--clear", "0.5"]).clear == pytest.approx(0.5)
    with pytest.raises(SystemExit):
        tg.parse(["run", "--clear", "-1.5"])


def test_바닥_여유를_마이너스_1로_하면_0보다_1mm_낮게_뭄():
    z = {}
    for clear in (0.0, -1.0):
        f = GrabSim(30)
        f.world = [BENCH, *hammer(deg=30, thick=12.0)]       # 얇아야 바닥 여유가 깊이를 정한다(24mm면 두께의 가운데가 정한다)
        f.clear = clear
        f.check()
        z[clear] = f.z
    assert z[-1.0] == pytest.approx(z[0.0] - 1, abs=0.05)


def test_잡을_곳이_흔들려도_공구가_그대로면_앞에서_정한_곳을_잡음(monkeypatch):
    calls, choose = [], tg.grip_spot.choose

    def jitter(*args, **kw):                                  # 실기처럼 찾을 때마다 -5mm, +10mm를 오간다
        s = choose(*args, **kw)
        calls.append(s.at)
        return s._replace(at=s.at + (15.0 if len(calls) % 2 == 0 else 0.0))
    monkeypatch.setattr(tg.grip_spot, "choose", jitter)
    f = GrabSim(30, answers=("",) * 3)
    f.run(1)
    assert len(calls) == 2                                    # Enter 뒤 한 번만 다시 찾고 바로 잡았다
    assert [m for m in f.squeezes if m[0] < 10] == [(tg.SHUT, 40)]


def head_way(f):
    """마지막으로 정한 잡을 곳을 망치 머리 쪽으로 잰 거리(mm). run이 끝나면 found를 지우므로 grip_now로 잰다."""
    at, deg = f.grip_now()
    return at if np.cos(np.radians(deg - f.deg)) > 0 else -at


def test_끝_쪽의_구멍은_잡을_곳을_정하기_전에_찾아_기록하고_화면에_그림(tmp_path, monkeypatch):
    f = HoleGrab(30, hole=(-80, 10.0))
    chosen, choose = [], tg.grip_spot.choose
    monkeypatch.setattr(tg.grip_spot, "choose", lambda *a, **k: (chosen.append(bool(f.holes)), choose(*a, **k))[1])
    f.run(1)
    assert chosen == [True, True]                            # Enter 전에 한 번(구멍을 알고), Enter 뒤 공구가 그대로인지 볼 때 한 번
    (h,) = f.hole_list
    assert abs(h["width_mm"] - 10) < 2 and abs(abs(h["at_mm"]) - 80) < 4
    assert [m for m in f.squeezes if m[0] < 10] == [(tg.SHUT, 40)] and np.abs(f.q - tp.HOME).max() < 0.1
    assert list(tmp_path.glob("grab_holes_*/hole_close*.png"))
    (p, size, h_at), = f.hole_marks                          # 화면에 그릴 구멍: 실제 자리에 있다
    a = np.radians(30)
    assert np.hypot(*(p[:2] - (np.array(SPOT) - 80 * np.array([np.cos(a), np.sin(a)])))) < 3
    f.q = np.array(f.watching, float)                         # 구멍을 찾던 볼 자리에서 본 화면
    T = f.camera(f.robot.posj())
    u, v = (int(t) for t in f.project(T, p[None])[0])
    shown = f.paint_holes(np.zeros((720, 1280, 3), np.uint8))
    ring = shown[max(v - 60, 0):v + 60, max(u - 60, 0):u + 60]
    assert ((ring[..., 2] > 200) & (ring[..., 1] > 100) & (ring[..., 1] < 180) & (ring[..., 0] < 50)).sum() > 30   # 주황 원


@pytest.mark.parametrize("holes, kept", [
    ([(19, 10.0)], None),                                    # 가운데 가까운 것(나사 둘레 같은 것)은 구멍이 아니다
    ([(-80, 12.0), (30, 6.0)], -80),                         # 가장 넓은 끝 쪽 하나만
    ([(-80, 8.0), (40, 12.0)], None)])                       # 가장 넓은 것이 가운데 가까우면 구멍 없음
def test_가장_넓은_것_하나가_가운데에서_70mm_넘게_떨어져야_구멍(holes, kept):
    first = GrabSim(30)
    first.check()
    f = HoleGrab(30, hole=holes)
    f.run(1)
    if kept is None:
        assert f.hole_list == [] and f.hole_marks == () and f.holes == ()
    else:
        (h,) = f.hole_list
        assert abs(abs(h["at_mm"]) - abs(kept)) < 4
    if kept is None:
        assert abs(head_way(f) - head_way(first)) < 4        # 구멍이 없으면 잡을 곳은 그대로다(찍을 때마다 2mm쯤 흔들린다)
    else:
        assert head_way(f) > head_way(first) + 4             # 구멍이 있으면 구멍(-80mm)과 먼 쪽으로 옮겨 잡는다


def test_check는_구멍을_찾으러_움직이지_않음():
    f = HoleGrab(30, hole=(-80, 10.0))
    before = f.q.copy()
    f.check()
    assert f.hole_shot is None and np.array_equal(f.q, before) and f.log == []


@pytest.mark.parametrize("up, level", [(1.0, True), (-15.0, True), (19.5, True), (25.0, False)])
def test_홈_자세_높이에서_웹캠으로_기울기를_보고_20도까지_잘_잡은_것으로_기록(tmp_path, up, level):
    f = SideGrab(30)
    f.side_eye = FakeSide(f, up)
    heights = []
    measure = f.measure
    f.measure = lambda text: (heights.append(f.posx()[2]), measure(text))[1]
    f.run(1)
    assert f.view[3][:2] == (368.0, 6.0) and f.view[3][2] == pytest.approx(tg.VIEW_Z)
    assert len(heights) == 4 and np.allclose(heights, tg.VIEW_Z, atol=0.5)    # 들고 두 번, 빈손 두 번 모두 홈 자세 높이에서 쟀다
    meta = json.loads(next(tmp_path.glob("*-tilt-hammer/meta.json")).read_text(encoding="utf-8"))
    g = meta["grab"]
    assert g["level"] is level and g["tilt_deg"] == pytest.approx(up) and abs(g["weight_g"] - 290) < 15
    assert g["holes"] == [] and g["grip_mm"] == pytest.approx(f.grip_now()[0], abs=0.1)
    assert [m for m in f.squeezes if m[0] < 10] == [(tg.SHUT, 40)] and np.abs(f.q - tp.HOME).max() < 0.1
    assert len(f.side_eye.seen) == 2                         # 들고 두 번(돌리기 전, 180도 돌린 뒤) 찍었다


def test_웹캠이_못_보면_수평을_모른다고_남김(tmp_path):
    f = SideGrab(30)
    f.side_eye = FakeSide(f, 0.0, lost=True)
    f.run(1)
    meta = json.loads(next(tmp_path.glob("*-tilt-hammer/meta.json")).read_text(encoding="utf-8"))
    assert meta["grab"]["level"] is None and meta["grab"]["tilt_deg"] is None


def test_웹캠과_구멍은_기본으로_켜지고_끌_수_있음():
    a = tg.parse(["run"])
    assert not a.no_webcam and not a.no_holes
    a = tg.parse(["run", "--no-webcam", "--no-holes"])
    assert a.no_webcam and a.no_holes


@pytest.mark.parametrize("place", [-80, 80])
def test_손목_카메라가_구멍_쪽_끝을_향하게_잡음(place):
    f = HoleGrab(30, hole=(place, 10.0))
    f.world = [BENCH, *hammer(deg=30, head=24.0)]            # 머리를 손잡이 폭으로 줄여 양 끝 어디에나 구멍을 뚫을 수 있게
    f.run(1)
    assert len(f.hole_list) == 1
    hole, grip = f.hole_marks[0][0][:2], np.array(SPOT)     # 잡은 곳은 가운데 근처다
    cam = f.camera(f.taken_q)[:3, 3][:2]                     # 잡았을 때의 손목 카메라 자리
    assert (cam - grip) @ (hole - grip) > 0


def test_camera_toward_hole은_구멍이_없으면_어느_쪽이든_됨():
    f = GrabSim(30)
    assert f.camera_toward_hole(np.zeros(6))


@pytest.mark.parametrize("place", [-80, 80])
def test_화살표는_구멍_반대쪽을_가리키고_잡을_곳은_구멍과_먼_쪽(place):
    f = HoleGrab(30, hole=(place, 10.0))
    f.world = [BENCH, *hammer(deg=30, head=24.0)]
    f.run(1)
    at, deg = f.grip_now()
    (_, _, h_at), = f.hole_marks
    assert h_at < 0 < at                                     # 구멍은 화살표 반대쪽, 잡을 곳은 화살표 쪽


def test_윤곽의_끝이_잘려도_공구가_그대로면_같은_곳을_같은_기준으로_잡음(monkeypatch):
    """2026-12-28 사진: 몽키의 고리가 윤곽에서 빠져 같은 공구의 길이가 20mm쯤 달라졌다. 가운데가 10mm 옮겨져 '움직였다'고 했다."""
    f, looks, find = GrabSim(30, answers=("",) * 3), [], tg.find

    def cut(dep, K, T, *a, **kw):
        looks.extend([1] if kw.get("at") is None else [])
        if len(looks) < 2:
            return find(dep, K, T, *a, **kw)
        if kw.get("at"):                                      # 진짜 find는 잘리지 않은 윤곽의 가운데에서 세므로 그만큼 고쳐 준다
            at, deg = kw["at"]
            more = 9 * np.cos(np.radians(deg - 30))
            kw.update(at=(at + more, deg))
        got = find(dep, K, T, *a, **kw)
        P, d = np.asarray(got.outline, float), np.radians(30)    # Enter 뒤: 손잡이 끝 18mm가 빠졌다
        z = got.floor + got.top
        s = (tg.to_plane(P, K, T, z) - SPOT) @ [np.cos(d), np.sin(d)]
        middle = tuple(np.add(got.middle, 9 * np.array([np.cos(d), np.sin(d)])))
        return got._replace(outline=P[s > s.min() + 18], middle=middle)
    monkeypatch.setattr(tg, "find", cut)
    f.run(1)
    assert len(looks) == 2                                    # 다시 찾으라고 하지 않고 바로 잡았다
    assert [m for m in f.squeezes if m[0] < 10] == [(tg.SHUT, 40)]


@pytest.mark.parametrize("moved, cut, same", [((0, 0), 0, True), ((9, 0), 18, True), ((9, 0), 0, False), ((0, 9), 0, False), ((20, 0), 40, False)])
def test_same_place는_끝이_잘린_것과_밀린_것을_가림(moved, cut, same):
    f = GrabSim(30)
    f.kept, f.kept_ends = (np.zeros(2), np.zeros(2), 0.0), (-100.0, 100.0)
    x0, x1 = (-100 + cut, 100) if cut else (-100 + moved[0], 100 + moved[0])
    flat = np.array([[x0, moved[1] - 10], [x1, moved[1] - 10], [x1, moved[1] + 10], [x0, moved[1] + 10]], float)
    assert f.same_place(moved, 0.0, flat) is same
    assert f.same_place(moved, 180.0, flat) is same           # 머리를 반대로 봐도 같다


def test_잡을_곳의_색은_그_깊이와_함께_찍은_컬러로_봄():
    f = GrabSim(30)
    f.check()
    dep = f.shots[0][1]
    assert f.color_of(np.zeros_like(dep), f.q, 0.0, (0, 0), 0.0) is None   # 함께 찍은 컬러가 없다
    f.colors = [(dep, np.full((720, 1280, 3), 60, np.uint8)), (np.zeros_like(dep), np.full((720, 1280, 3), 250, np.uint8))]
    look = f.color_of(dep, f.q, TABLE + 24, SPOT, 30.0)
    x = np.arange(-40, 41, 5.0)
    assert np.allclose(look(x, np.full_like(x, 20.0), np.zeros_like(x))[..., 0], 60, atol=6)


@pytest.mark.parametrize("neck, ok", [(6.5, True), (3.0, False)])
def test_잡을_곳만_낮게_재지면_기준을_낮춰_다시_잼(monkeypatch, neck, ok):
    """2026-12-28 사진 181927_02: 반짝이는 쇠 목이 6mm로 재져 멈췄다. 바닥과 가리지 못할 만큼 낮으면 그대로 멈춘다."""
    f = GrabSim(0.0)
    f.checking = True
    f.begin()
    _, dep, q = f.shots[0]
    f.aim(dep, q)
    at, _ = f.grip_now()
    C = f.camera(q)
    v, u = np.mgrid[0:720, 0:1280]
    ray = np.stack([(u - 640) / 910, (v - 360) / 910, np.ones(u.shape)], -1) @ C[:3, :3].T
    P = ray * dep[..., None].astype(float) + C[:3, 3]
    low = (np.abs(P[..., 0] - SPOT[0] - at) < 14) & (P[..., 2] > TABLE + 3)
    worn = dep.copy()
    worn[low] = np.round((TABLE + neck - C[2, 3]) / ray[low][:, 2]).astype(dep.dtype)
    f.outlines = [np.int32(f.found.outline)]                 # 컬러로 찾은 윤곽은 그대로다
    first = f.found
    if ok:
        got = f.find(worn, q)
        assert 5 < got.top < 8 and np.hypot(*np.subtract(got.grasp.point, first.grasp.point)) < 3
    else:
        with pytest.raises(Stop, match="높이를 잴 수 없"):
            f.find(worn, q)


def test_공구를_반대로_돌려_놓고_다시_찾으면_구멍도_다시_찾음():
    """구멍을 처음 한 번만 찾아, 그 자리에서 반대로 돌려 놓으면 옛 구멍 쪽을 피해 진짜 구멍 쪽을 잡았다."""
    f = HoleGrab(30, hole=(-80, 10.0), answers=("", "r", "", "", ""))
    f.world = [BENCH, *hammer(deg=30, head=24.0)]
    ask = f.ask

    def turned(*a, **k):
        said = ask(*a, **k)
        if said == "r":
            f.hole = (80, 10.0)
        return said
    f.ask = turned
    f.run(1)
    a = np.radians(30)
    u = np.array([np.cos(a), np.sin(a)])
    (p, _, _), = f.hole_marks
    assert (p[:2] - SPOT) @ u == pytest.approx(80, abs=4)
    assert (f.kept[1] - SPOT) @ u < 0                        # 새 구멍과 먼 쪽을 잡는다


def test_구멍을_찾다_멈췄으면_다음에_다시_찾음():
    f = HoleGrab(30, hole=(-80, 10.0), answers=("",) * 5)
    shots, tries = f.close_shots, []

    def first_fails():
        tries.append(1)
        if len(tries) == 1:
            raise Stop("시험으로 멈춤")
        return shots()
    f.close_shots = first_fails
    f.run(1)
    assert len(tries) == 2 and len(f.hole_list) == 1


class HoleSlips(Slips, HoleGrab):
    when = "들기"


class SideHoleSlips(Slips, tg.FacesHole, wt.Side, HoleGrab):
    when = "들기"
    connect_gripper = GrabSim.connect_gripper


@pytest.mark.parametrize("sim", [HoleSlips, SideHoleSlips])
@pytest.mark.parametrize("when, looks", [("들기", 2), ("", 1)])
def test_놓쳤으면_구멍부터_다시_찾고_잘_내려놓았으면_그대로_씀(sim, when, looks):
    f = sim(30, hole=(-80, 10.0), answers=("",) * 8)
    f.stuck, f.when = False, when
    if sim is SideHoleSlips:
        f.side_eye = FakeSide(f, 0.0)
    shots, tries = f.close_shots, []
    f.close_shots = lambda: (tries.append(1), shots())[1]
    f.run(2)
    assert len(tries) == looks and len(f.hole_list) == 1


def test_내려놓을_때_조금_밀린_공구는_자리를_새로_정함():
    """SAME(5mm) 안쪽으로 밀린 것을 그대로라고 보아 옛 좌표를 잡으면, 공구에서는 그만큼 다른 곳을 문다."""
    f = GrabSim(30)
    f.begin()
    _, dep, q = f.look("")
    f.aim(dep, q)
    before = np.array(f.found.grasp.point)
    f.asked = False                                          # 잡고 내려놓았다
    push = 4.0 * np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])
    f.world = [BENCH, *hammer(at=SPOT + push, deg=30)]
    _, dep, q = f.look("")
    f.aim(dep, q)
    assert np.hypot(*(np.array(f.found.grasp.point) - before - push)) < 2


@pytest.mark.parametrize("deg", [0, 110, 250])
def test_고른_자리를_그대로_잡음(deg):
    """고른 뒤 둘레 3mm에서 더 넓게 닿는 곳으로 옮기던 것이, 몽키에서 +13mm를 +10mm(고무 경계 쪽)로 끌고 갔다."""
    f = GrabSim(deg)
    f.checking, f.roi = True, tp.WHOLE
    f.begin()
    _, dep, q = f.shots[0]
    f.aim(dep, q)
    assert np.hypot(*(np.array(f.found.grasp.point) - f.kept[1])) < 1.0


@pytest.mark.parametrize("hole, warned", [((-80, 10.0), False), (None, True)])
def test_구멍을_못_찾았으면_Enter를_물을_때_알림(monkeypatch, hole, warned):
    f, seen = HoleGrab(30, hole=hole, answers=("", "", "", "")), []
    monkeypatch.setattr(tg.Balance, "ask", lambda self, text, note, draw=None: (seen.append(note), self.answers.pop(0))[1], raising=False)
    f.run(1)
    assert any("구멍 못 찾음" in t for t in seen) is warned


# 색으로 구멍을 못 찾는 은색 고리 (2026-12-30 실기)
K_RING, T_RING = np.array([[910.0, 0, 640], [0, 910.0, 360], [0, 0, 1]]), np.diag([1.0, -1, -1, 1])
T_RING[:3, 3] = 0, 0, 300                                    # 책상(0)에서 300mm 위에서 똑바로 내려다본다


def ring_shot(inside=0.0, wall=60):
    """흰 책상 위의 높이 10mm인 은색 막대 끝에 지름 16mm 고리가 있는 사진 (컬러, 깊이, 막대 윤곽). inside: 고리 안의 높이, wall: 안쪽 벽의 밝기"""
    mm = 910 / 290
    bgr = np.full((720, 1280, 3), 205, np.uint8)
    dep = np.full((720, 1280), 300, np.uint16)
    line = np.int32([[640 - 13 * mm, 360 - 13 * mm], [640 + 80 * mm, 360 - 13 * mm], [640 + 80 * mm, 360 + 13 * mm], [640 - 13 * mm, 360 + 13 * mm]])
    cv2.fillPoly(bgr, [line], (190, 190, 190))
    cv2.fillPoly(dep, [line], 290)
    for r in np.arange(8 * mm, 4 * mm, -1):                  # 안쪽 벽은 위쪽 테두리에서 가장 어둡고 책상 쪽으로 차츰 밝아진다
        cv2.circle(bgr, (640, 360), round(r), (int(np.interp(r, [4 * mm, 8 * mm], [205, wall])),) * 3, -1)
    cv2.circle(dep, (640, 360), round(8 * mm), int(300 - inside), -1)
    return bgr, dep, line


def test_책상과_색이_비슷한_고리를_벽과_깊이로_찾는다():
    bgr, dep, line = ring_shot()
    found = tg.ring_holes(bgr, dep, line, K_RING, T_RING, 0.0, 10.0)
    assert found
    best = min(found, key=lambda h: h.width)
    assert np.hypot(best.x, best.y) < 1.5 and 11 < best.width < 18


@pytest.mark.parametrize("shot", [dict(inside=9.0), dict(wall=195)])
def test_막힌_원과_벽이_없는_원은_구멍이_아니다(shot):
    bgr, dep, line = ring_shot(**shot)
    assert not tg.ring_holes(bgr, dep, line, K_RING, T_RING, 0.0, 10.0)


def test_구멍을_가까이_찍은_뒤_처음_윤곽과_사진으로_돌아온다():
    f = HoleGrab(hole=(-80, 14))
    look = f.look
    kept = {}

    def shots():
        kept.update(lines=f.outlines, bgr=f.bgr)
        f.outlines, f.bgr = [np.int32([[0, 0], [9, 0], [9, 9]])], np.zeros((720, 1280, 3), np.uint8)   # 실기에서는 가까이 찍은 사진의 것으로 바뀌었다
        return []
    f.close_shots, f.close_holes = shots, lambda: ([], [])
    _, dep, q = look("처음")
    f.look_holes(dep, q)
    assert f.outlines is kept["lines"] and f.bgr is kept["bgr"]
