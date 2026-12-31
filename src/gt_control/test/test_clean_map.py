import cv2
import numpy as np

from gt_control.common import clean_map as cm


def test_표시가_있어도_구멍_격자를_찾음():
    img = np.full((1040, 1040, 3), 140, np.uint8)
    for r in range(20):
        for c in range(20):
            if (r, c) not in ((3, 4), (10, 10)):              # 가려진 구멍도 격자로 채운다
                cv2.circle(img, (40 + 50 * c, 45 + 50 * r), 6, (70, 70, 70), -1, cv2.LINE_AA)
    cv2.line(img, (495, 500), (535, 540), (40, 40, 40), 5)
    cv2.line(img, (535, 500), (495, 540), (40, 40, 40), 5)
    holes, pitch, error, seen = cm.find_holes(img, np.ones(img.shape[:2], bool))
    assert len(holes) == 400 and abs(pitch - 25) < 0.1 and error < 0.5 and seen > 380
    assert holes[0][:2] == (0, 0) and np.allclose(holes[0][2:], (20, 22.5), atol=0.5)


def test_구멍이_없으면_빈_목록():
    assert cm.find_holes(np.full((400, 400, 3), 140, np.uint8), np.ones((400, 400), bool))[0] == []
