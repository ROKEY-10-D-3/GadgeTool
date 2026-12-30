"""가상 작업장에서 중심 근처를 끝까지 오므려 잡아 본다(tool_grab). 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import json

import cv2
import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE
from test_tool_pick import SPOT, Slips, hammer
from test_tool_tilt import TiltSim, quick  # noqa: F401
from test_webcam_tilt import FakeSide

from gt_control import webcam_tilt as wt

from gt_control import tool_grab as tg
from gt_control import tool_pick as tp
from gt_control.robot import Stop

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
    assert f.lost and f.lowest > 0                            # 들다 놓쳤고, 손끝은 바닥에 닿지 않았다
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
