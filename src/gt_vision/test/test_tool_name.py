import cv2
import numpy as np
import pytest

from gt_vision.tool_name import KINDS, color_of, suggest

BOX = [(100, 100), (300, 100), (300, 160), (100, 160)]
STEEL, DARK = (140, 140, 145), (25, 25, 25)
PAINT = dict(red=(30, 30, 190), yellow=(30, 200, 220), green=(50, 160, 50), blue=(170, 90, 20), black=DARK, silver=STEEL)


def photo(*parts, light=(1, 1, 1)):
    """밝은 책상 위 공구. parts는 (색 BGR, 비율)을 왼쪽부터"""
    img = np.full((300, 400, 3), 200.0)
    img[100:161, 100:301] = STEEL
    x = 100.0
    for color, part in parts:
        img[100:161, round(x):round(x + 201 * part)] = color
        x += 201 * part
    return np.clip(img * light, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("light", [(1, 1, 1), (0.5, 0.5, 0.5), (0.8, 0.95, 1.1)])
@pytest.mark.parametrize("color", PAINT)
def test_handle_color_ignores_steel_and_light(color, light):
    assert color_of(photo((PAINT[color], 0.5), light=light), BOX) == color


def test_teal_and_blue_are_one_color():
    teal, blue = (np.uint8([[[h, 200, 120]]]) for h in (95, 110))
    assert {color_of(photo((cv2.cvtColor(c, cv2.COLOR_HSV2BGR)[0, 0], 0.5)), BOX) for c in (teal, blue)} == {"blue"}


def test_kind_only_when_mixed():
    got = suggest("monkey_wrench", photo((DARK, 0.45), (PAINT["blue"], 0.35)), BOX)
    assert (got.color, got.ko, got.name) == (None, "몽키", "monkey_wrench")
    assert color_of(photo((PAINT["red"], 0.4), (PAINT["yellow"], 0.4), (DARK, 0.2)), BOX) is None


def test_names():
    img = photo((DARK, 0.6))
    assert suggest("pliers", img, BOX)[2:] == ("검은 플라이어", "pliers_black")
    assert suggest("pliers", img, BOX, ["검은플라이어"])[2:] == ("검은 플라이어 2", "pliers_black_2")
    assert suggest("pliers", img, BOX, ["pliers_black", "검은 플라이어 2"])[2:] == ("검은 플라이어 3", "pliers_black_3")
    assert suggest("new_kind", img, BOX).ko == "검은 new_kind"
    assert len(KINDS) == 12


@pytest.mark.parametrize("img, line", [
    (photo((DARK, 0.6), light=(0.1, 0.1, 0.1)), BOX),              # 너무 어두움
    (photo((DARK, 0.6)), [(1, 1), (5, 5)]),                        # 윤곽이 아님
    (photo((DARK, 0.6)), [(1, 1), (5, 1), (5, 5)]),                # 너무 작음
    (photo((DARK, 0.6)), [(900, 900), (990, 900), (990, 990)]),    # 사진 밖
])
def test_kind_only_when_unmeasurable(img, line):
    assert suggest("pliers", img, line)[1:3] == (None, "플라이어")
