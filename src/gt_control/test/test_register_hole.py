"""등록할 때 공구 구멍 찾기(register_hole). 그린 사진으로만 본다. 진짜 카메라는 쓰지 않는다."""
import cv2
import numpy as np
import pytest
from test_scene_scan import K

from gt_control.measure import register_hole as rh

TOP = 25.0                    # 공구 윗면 높이(mm). 책상은 0
T = np.diag([1., -1., -1., 1.])
T[2, 3] = 500                 # 책상 500mm 위에서 똑바로 내려다본다
MM = (500 - TOP) / 910        # 공구 윗면에서 한 픽셀의 길이(mm)


def bar(holes=(), notch=False):
    """(컬러 사진, 깊이, 윤곽). 가로로 누운 막대. holes: [(가로 픽셀, 지름 mm)]"""
    bgr = np.full((720, 1280, 3), (190, 200, 205), np.uint8)
    dep = np.full((720, 1280), 500, np.uint16)
    tool = np.zeros((720, 1280), np.uint8)
    tool[330:376, 300:700] = 1                               # 폭 24mm
    if notch:                                                # 스패너의 열린 입: 끝에서 파여 책상이 보인다
        tool[343:363, 670:700] = 0
    line = max(cv2.findContours(tool, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0]
    for u, d in holes:
        cv2.circle(tool, (u, 353), int(round(d / 2 / MM)), 0, -1)
    bgr[tool == 1] = (120, 140, 40)                          # 청록색 손잡이
    dep[tool == 1] = 500 - TOP
    return bgr, dep, line


def mm_x(u):
    return float(rh.to_plane([[u, 353]], K, T, TOP)[0, 0])


def test_윤곽_안의_둥근_구멍을_찾아_크기와_자리를_잼():
    bgr, dep, line = bar([(400, 12.0)])
    got = rh.find_holes(bgr, dep, line, K, T, 0.0, TOP)
    assert len(got) == 1 and got[0].by == "color"
    assert abs(got[0].width - 12) < 1.5 and abs(got[0].length - 12) < 1.5
    assert abs(got[0].x - mm_x(400)) < 1


def test_구멍이_둘이면_넓은_것부터():
    bgr, dep, line = bar([(360, 10.0), (620, 18.0)])
    got = rh.find_holes(bgr, dep, line, K, T, 0.0, TOP)
    assert len(got) == 2 and abs(got[0].width - 18) < 1.5 and abs(got[1].width - 10) < 1.5


@pytest.mark.parametrize("notch", [False, True])
def test_구멍이_없거나_열린_입이면_찾지_않음(notch):
    bgr, dep, line = bar(notch=notch)
    if notch:                                                # 윤곽을 막대 전체로 둔다. 입 안의 책상이 윤곽 가장자리에 닿는다
        line = np.array([[300, 330], [699, 330], [699, 375], [300, 375]])
    assert rh.find_holes(bgr, dep, line, K, T, 0.0, TOP) == []


def test_구멍이_너무_작으면_빼고_너무_크면_뺌():
    bgr, dep, line = bar([(400, 2.5)])
    assert rh.find_holes(bgr, dep, line, K, T, 0.0, TOP) == []


@pytest.mark.parametrize("top, found", [(TOP, True), (7.0, False)])
def test_컬러가_없으면_두꺼운_공구만_깊이로_찾음(top, found):
    _, dep, line = bar([(400, 12.0)])
    dep[dep == 500 - TOP] = 500 - top
    got = rh.find_holes(None, dep, line, K, T, 0.0, top)
    assert bool(got) == found
    if found:
        assert got[0].by == "depth" and abs(got[0].width - 12) < 2


def test_걸기_값은_거는_점에서_무게중심까지의_거리():
    hole = rh.Hole(0, 0, 12.0, 15.0, 140.0, "color", np.zeros((6, 2)))
    h = rh.hang_entry("hole", 22.0, hole, -70.0, thick=12.5, confirmed=True)
    assert h == dict(way="hole", thick=12.5, confirmed=True, hole=12.0, hole_length=15.0, hole_at_mm=-70.0, grip=92.0,
                     grip_from="hole_center", found_by="color")
    assert rh.hang_entry("head", 22.0, from_head=73.0)["grip"] == 73.0
    assert rh.hang_entry(None, 22.0)["grip"] is None


def test_깊이로_보아_공구_면이면_컬러로_찾은_구멍에서_뺌():
    """턱 끝의 반짝임처럼 책상 색으로 보여도, 깊이로 보아 그 자리가 공구 윗면이면 구멍이 아니다(2026-12-29 실기)."""
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])                  # 아래를 보는 카메라
    T[2, 3] = 340.0                                          # 책상(0) 위 340mm
    box = np.array([[300, 220], [340, 220], [340, 260], [300, 260]])
    hole = rh.Hole(0.0, 0.0, 10.0, 10.0, 80.0, "color", box)
    for depth, kept in ((340, "color+depth"), (337, "color+depth"), (330, None), (0, "color")):   # 바닥, 둘레 쇠와 섞인 바닥, 공구 윗면(10mm), 깊이 없음
        dep = np.full((480, 640), depth, np.uint16)
        (h, _), = rh.through_depth([hole], dep, K, T, 0.0, 10.0)
        assert (h.by if h else None) == kept
