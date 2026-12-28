import cv2
import numpy as np
import pytest

from gt_vision.storage import ASK, FORK, HOLDER, HOOK, decide, measure, outlines

MM = 0.5


def draw(*boxes, deg=0.0):
    """상자들(가운데 x, y, 길이, 폭 mm)을 그리고 돌린 그림"""
    img = np.zeros((900, 900), np.uint8)
    for x, y, w, h in boxes:
        cv2.rectangle(img, tuple(int(450 + v / MM) for v in (x - w / 2, y - h / 2)), tuple(int(450 + v / MM) for v in (x + w / 2, y + h / 2)), 1, -1)
    return cv2.warpAffine(img, cv2.getRotationMatrix2D((450, 450), deg, 1), (900, 900), flags=cv2.INTER_NEAREST)


HAMMER = [(0, 0, 160, 22), (90, 0, 24, 75)]
DRIVER = [(-40, 0, 80, 8), (40, 0, 80, 27)]
SQUARE = [(0, 0, 160, 28), (-66, 40, 28, 80)]
PLIERS = [(50, 0, 60, 24), (-30, 45, 110, 16), (-30, -45, 110, 16), (22, 0, 8, 100)]


@pytest.mark.parametrize("deg", [0, 25, 90, 200])
@pytest.mark.parametrize("boxes, kind", [(HAMMER, FORK), (DRIVER, HOLDER), (SQUARE, ASK), (PLIERS, ASK), ([(0, 0, 330, 26)], ASK)])
def test_모양으로_고름(boxes, kind, deg):
    assert decide(measure(draw(*boxes, deg=deg), MM)).kind == kind


def test_망치_치수():
    s = measure(draw(*HAMMER, deg=30), MM)
    assert abs(s.neck - 22) < 3 and abs(s.shoulder - 26) < 3 and abs(s.length - 182) < 4
    assert abs(decide(s).gap - 28) < 3


def test_구멍이_먼저이고_작은_구멍은_무시():
    s = measure(draw(*DRIVER), MM)
    assert decide(s, 20).kind == HOOK and HOLDER in decide(s, 20).also
    assert decide(s, 5).kind == HOLDER


def test_빈_책상_사진과_비교해_여러_물건을_찾음():
    empty = np.full((900, 900, 3), 170, np.uint8)
    photo = empty.copy()
    photo[draw((0, -100, 160, 30), (0, 100, 160, 30)) > 0] = 60
    photo[:60, :40] = 60                                       # 화면 끝에 잘린 것
    assert len(outlines(empty, photo, MM)) == 2
