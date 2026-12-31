"""tool_hole: 책상 위 몽키를 그려 놓고, 비스듬히 봐도 구멍의 자리와 크기를 맞게 재는지 본다."""
import cv2
import numpy as np
import pytest

from gt_control.pick.tool_hole import THICK, NoHole, find_hole

K = np.array([[910.0, 0, 640], [0, 910, 360], [0, 0, 1]])
FLOOR = 12.0
DESK, BODY, WALL, SHADE = (150, 150, 150), (52, 48, 30), (30, 28, 20), (75, 75, 75)      # BGR
HANDLE = np.array([[-120, -28], [-70, -28], [-60, -13], [0, -13], [9, -9], [13, 0], [9, 9], [0, 13], [-60, 13], [-70, 28], [-120, 28]], float)
EDGE = np.concatenate([np.linspace(p, q, 20, endpoint=False) for p, q in zip(HANDLE, np.roll(HANDLE, -1, 0))])   # YOLO 윤곽처럼 촘촘하게
a = np.radians(np.arange(-100, 101, 10))
DROP = np.r_[np.c_[4.4 * np.cos(a), 4.4 * np.sin(a)], [[-8.6, 0]]]      # 8.8 x 13mm 물방울


def camera(x, y, height=400.0):
    T = np.diag([1.0, -1, -1, 1])
    T[:3, 3] = x, y, FLOOR + height
    return T


def pixels(xy, T, z):
    P = (np.c_[xy, np.full(len(xy), z)] - T[:3, 3]) @ T[:3, :3]
    return P[:, :2] / P[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2]


def scene(T, spot=(300.0, 40.0), deg=0.0, hole=True, body=BODY):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    put = lambda p: p @ np.array([[c, s], [-s, c]]) + spot
    draw = lambda img, p, z, color: cv2.fillPoly(img, [np.int32(np.rint(pixels(put(p), T, z) * 16))], color, cv2.LINE_AA, 4)
    img = np.full((720, 1280, 3), DESK, np.uint8)
    draw(img, HANDLE, FLOOR + THICK, body)
    if hole:
        top, low = np.zeros((2, 720, 1280), np.uint8)
        draw(top, DROP, FLOOR + THICK, 255)
        draw(low, DROP, FLOOR, 255)
        img[top > 127] = WALL
        img[(top > 127) & (low > 127)] = SHADE
    return cv2.GaussianBlur(img, (0, 0), 0.7), pixels(put(EDGE), T, FLOOR + THICK), put(np.array([[-2.1, 0]]))[0]


@pytest.mark.parametrize("deg", [0, 70, 200])
@pytest.mark.parametrize("off", [(0, 0), (60, 0), (0, 90), (-90, -60)])
def test_비스듬히_봐도_구멍의_자리와_크기를_잰다(deg, off):
    T = camera(300 + off[0], 40 + off[1])
    img, outline, middle = scene(T, deg=deg)
    h = find_hole(img, outline, K, T, FLOOR)
    assert np.hypot(h.x - middle[0], h.y - middle[1]) < 1.5
    assert abs(h.width - 8.8) < 1.2 and abs(h.length - 13) < 1.5 and abs(h.edge - 8.6) < 1.2


def test_똑바로_보면_책상이_다_비치고_비스듬하면_덜_비친다():
    through = []
    for y in (40, 160):
        T = camera(300, y)
        img, outline, _ = scene(T)
        through.append(find_hole(img, outline, K, T, FLOOR).through)
    assert through[0] > 0.9 and through[1] < 0.8


def test_구멍이_없거나_가릴_수_없으면_재지_않는다():
    T = camera(300, 40)
    for kind in ({"hole": False}, {"body": (110, 110, 110)}):       # 구멍 없음, 책상과 같은 무채색 손잡이
        img, outline, _ = scene(T, **kind)
        with pytest.raises(NoHole):
            find_hole(img, outline, K, T, FLOOR)


def test_손잡이_끝이_화면_밖이면_재지_않는다():
    T = camera(40, 40)
    img, outline, _ = scene(T)
    with pytest.raises(NoHole, match="가장자리"):
        find_hole(img, np.clip(outline, 0, [1279, 719]), K, T, FLOOR)
