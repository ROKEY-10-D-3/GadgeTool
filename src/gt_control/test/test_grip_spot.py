"""면적 중심과 잡을 곳 고르기(grip_spot). 가상 윤곽을 쓴다. 로봇, 그리퍼, 카메라는 쓰지 않는다.
맨 아래는 실제 몽키 사진에서 뽑은 값(data/monkey_1228.json)으로, 실기에서 버틴 자리를 고르는지 본다."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from gt_control.measure import grip_spot as gs
from gt_vision.grasp import FACE


def box(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def turn(P, deg, shift=(0.0, 0.0)):
    a = np.radians(deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return P @ R.T + shift


def hammer():
    """손잡이 200x20(-100~+100), +x 끝에 머리 30x80. 하나로 이은 윤곽"""
    return np.array([[-100, -10], [70, -10], [70, -40], [100, -40], [100, 40], [70, 40], [70, 10], [-100, 10]], float)


def test_bar_center_is_middle():
    s = gs.choose(box(-100, 100, -10, 10), (0, 0), 0)
    assert s.center == pytest.approx(0, abs=0.5) and s.on_tool
    assert s.at == pytest.approx(0, abs=1) and s.width == pytest.approx(20, abs=1.5)


def test_turned_and_moved_gives_same_spot():
    flat = turn(box(-100, 100, -10, 10), 30, (400, -120))
    s = gs.choose(flat, (400, -120), 30)
    assert s.center == pytest.approx(0, abs=0.5) and s.at == pytest.approx(0, abs=1)


def test_head_pulls_center_and_grip_stays_on_even_handle():
    s = gs.choose(hammer(), (0, 0), 0)
    # 넓이: 손잡이 170x20 가운데 -15, 머리 30x80 가운데 +85
    want = (3400 * -15 + 2400 * 85) / 5800
    assert s.center == pytest.approx(want, abs=1)
    assert s.at + FACE / 2 <= 70                             # 손끝 면이 머리의 턱에 걸리지 않는다
    assert s.width == pytest.approx(20, abs=1.5)


def test_hole_is_avoided():
    s = gs.choose(box(-100, 100, -10, 10), (0, 0), 0, holes=[(0.0, 12.0)])
    assert abs(s.at) >= 6 + FACE / 2
    assert abs(s.at) <= gs.SLACK + 1                          # 그래도 중심에서 SLACK 안이다


def test_l_shape_center_off_tool_but_grip_on_tool():
    L = np.array([[0, 0], [200, 0], [200, 20], [20, 20], [20, 150], [0, 150]], float)
    s = gs.choose(L, (100, 10), 0)
    assert not s.on_tool and "공구 밖" in s.why
    assert s.at is not None and -100 + FACE / 2 <= s.at <= 100 - FACE / 2


def test_too_wide_everywhere_has_no_spot():
    s = gs.choose(box(-100, 100, -60, 60), (0, 0), 0)
    assert s.at is None and s.width == 0 and "없습니다" in s.why


def test_far_even_spot_only_when_nothing_near():
    x = np.arange(-100, 100.5, 0.5)
    wide = np.where(np.abs(x) < 40, 90.0, 20.0)               # 가운데 80mm는 손가락이 못 벌어질 만큼 넓다
    at, w, b = gs.pick(x, wide, 0.0)
    assert 40 + FACE / 2 - 1 <= abs(at) <= 40 + FACE / 2 + gs.EDGE + gs.SMOOTH / 2 + 1 and w == 20 and b < gs.FLAT   # 턱에서 EDGE만큼 더 떨어진다


def wrench(bulge):
    """몽키처럼: -100~+20은 옆면이 40mm마다 bulge(mm)씩 볼록하고 오목한 고무 손잡이(폭 26), +20~+60은 옆면이 곧은 쇠 목(폭 20), 그 뒤는 머리"""
    x = np.arange(-100, 100.5, 0.5)
    wide = np.where(x < 20, 26 + 2 * bulge * np.sin(2 * np.pi * x / 40), np.where(x < 60, 20.0, 50.0))
    return x, wide, np.zeros_like(x)


def test_중심_근처가_볼록하면_조금_멀어도_옆면이_곧은_목을_잡음():
    x, wide, y = wrench(4.0)
    at, w, b = gs.pick(x, wide, 0.0, y=y)
    assert 20 + FACE / 2 - 1 <= at <= 60 - FACE / 2 + 1 and w == 20 and b < gs.FLAT     # 턱에 걸리지 않는 목 위


def test_볼록함이_잡음_정도면_중심을_잡음():
    x, wide, y = wrench(0.1)
    at, w, b = gs.pick(x, wide, 0.0, y=y)
    assert abs(at) < 2


def test_옆면이_한쪽으로_휘면_폭이_같아도_굽은_것으로_봄():
    x = np.arange(-100, 100.5, 0.5)
    wide = np.full_like(x, 20.0)
    y = np.where(np.abs(x) < 15, 3 * np.cos(np.pi * x / 30), 0.0)   # 가운데 30mm가 옆으로 3mm 휘었다(폭은 그대로)
    at, w, b = gs.pick(x, wide, 0.0, y=y)
    assert abs(at) >= 20 and b < gs.FLAT


def test_옆면이_곧은_곳이_둘이면_구멍과_먼_쪽을_잡음():
    x = np.arange(-100, 100.5, 0.5)
    wide = np.where(x < 0, 26.0, np.where(x < 50, 20.0, 50.0))   # 구멍 쪽 고무 손잡이와 먼 쪽 쇠 목이 모두 곧다
    near, _, _ = gs.pick(x, wide, 0.0)
    far, w, b = gs.pick(x, wide, 0.0, holes=[(-90.0, 13.0)])
    assert near < 0 < far <= 50 - FACE / 2 + 1 and w == 20 and b < gs.FLAT


def test_모양이_같아도_색이_바뀌는_경계에는_걸치지_않음():
    x = np.arange(-100, 100.5, 0.5)
    wide = np.full_like(x, 20.0)
    for left, right in (((120, 110, 90), (150, 128, 128)), ((30, 128, 128), (170, 128, 128))):   # 파란 고무와 쇠, 검은 고무와 쇠
        color = np.repeat(np.where(x[:, None] < 3, left, right).astype(float)[:, None], 2, 1)
        assert abs(gs.pick(x, wide, 0.0)[0]) < 1
        at, _, _ = gs.pick(x, wide, 0.0, color=color)
        assert abs(at - 3) >= FACE / 2 and gs.seam(x, color, at) <= gs.PLAIN
        color[:, 0] = left                                    # 한쪽 옆면의 무늬일 뿐이면 피하지 않는다
        assert abs(gs.pick(x, wide, 0.0, color=color)[0]) < 1


def test_색을_못_읽은_곳은_없는_것으로_봄():
    x = np.arange(-100, 100.5, 0.5)
    color = np.full((len(x), 2, 3), np.nan)
    assert gs.seam(x, color, 0.0) == 0
    assert gs.pick(x, np.full_like(x, 20.0), 0.0, color=color)[0] == pytest.approx(0, abs=1)


def test_tint는_기울어_놓인_공구에서도_자리마다의_색을_읽음():
    K, T = np.array([[910.0, 0, 640], [0, 910, 360], [0, 0, 1]]), np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1, -1]), (400, 0, 550)   # 아래를 내려다보는 카메라
    deg, mid = 30.0, (410.0, 10.0)
    img = np.full((720, 1280, 3), 230, np.uint8)
    for part, color in ((box(-80, 5, -10, 10), (150, 90, 20)), (box(5, 80, -10, 10), (160, 160, 160)),
                        (box(-50, -20, -4, 4), (40, 40, 220))):   # 파란 손잡이, 쇠, 손잡이 가운데의 빨간 상표
        P = (np.c_[turn(part, deg, mid), np.full(4, 20.0)] - T[:3, 3]) @ T[:3, :3]
        cv2.fillPoly(img, [np.int32(P[:, :2] / P[:, 2:] * 910 + [640, 360])], color)
    x = np.arange(-78, 79, 1.0)
    c = gs.tint(img, K, T, 20.0, mid, deg, x, np.full_like(x, 20.0), np.zeros_like(x))
    blue, steel = c[x < 0].mean((0, 1)), c[x > 10].mean((0, 1))
    assert blue[2] < 105 and abs(steel[2] - 128) < 3
    s = [gs.seam(x, c, v) for v in (-30, 5, 40)]
    assert s[1] > 20 > gs.PLAIN > max(s[0], s[2])


PHOTOS = json.loads((Path(__file__).parent / "data" / "monkey_1228.json").read_text(encoding="utf-8"))["photos"]


def color(f):
    c = np.array(f["color"], float).reshape(-1, 2, 3)
    at = f["color_from"] + np.arange(len(c))
    return lambda x, wide, y: np.stack([[np.interp(x, at, c[:, k, i]) for i in range(3)] for k in (0, 1)]).transpose(2, 0, 1)


def test_실기에서_버틴_자리와_놓친_자리():
    """아래 시험의 기준. 고무 손잡이 끝에서 잰 거리로 쇠 목 안은 모두 버텼고 그 둘레는 모두 놓쳤다."""
    steel = [(f["grip"] - f["rubber_end"], f["result"]) for f in PHOTOS if f["result"] and f["grip"] - f["rubber_end"] > -22]
    assert {r for d, r in steel if 12 <= d <= 22} == {"held"} and sum(r == "held" for _, r in steel) == 4
    assert {r for d, r in steel if not 12 <= d <= 22} == {"lost"}


@pytest.mark.parametrize("hole", [True, False])
@pytest.mark.parametrize("f", PHOTOS, ids=[f["photo"] for f in PHOTOS])
def test_실제_몽키_사진에서_버텼던_쇠_목을_고름(f, hole):
    holes = [(f["rubber_end"] - 101, 14.0)] if hole else []   # 고리의 가운데는 고무 끝에서 101mm
    s = gs.choose(np.array(f["outline"]), (0, 0), 0, holes, (f["center"], 0.0, True), "부피 중심", color(f))
    if hole:
        assert 12 <= s.at - f["rubber_end"] <= 22
    else:                                                    # 구멍을 모르면 고무 쪽을 잡을 수도 있다. 그래도 경계에는 걸치지 않는다
        assert not -10 < s.at - f["rubber_end"] < 10
