import cv2
import numpy as np
import pytest

from gt_vision.rack import EMPTY, OTHER, PRESENT, UNKNOWN, Seen, Slot, judge, outside
from gt_vision.rack_view import Editor, draw, load, save

BOX = (100, 100, 200, 300)
BOARD = np.full((480, 640, 3), 200, np.uint8)
cv2.circle(BOARD, (150, 120), 8, (60, 60, 60), -1)          # 고리


def slot(empty=True):
    return Slot("S1", "hammer", BOX, BOARD[100:300, 100:200].copy() if empty else None)


def tool(name="hammer", conf=0.9, x=130, y=130):
    mask = np.zeros(BOARD.shape[:2], np.uint8)
    mask[y:y + 140, x:x + 30] = 1
    return Seen.of(name, conf, mask)


def one(frames, s=None):
    return judge([s or slot()], frames)[0]


def test_있음과_다른_공구():
    assert one([(BOARD, [tool()])] * 5).state == PRESENT
    r = one([(BOARD, [tool("saw")])] * 5)
    assert (r.state, r.seen) == (OTHER, "saw")


def test_빈_자리_사진과_같아야_비어_있음():
    assert one([(BOARD, [])] * 5).state == EMPTY
    assert one([(BOARD, [])] * 5, slot(empty=False)).state == UNKNOWN


def test_조금_어두워져도_비어_있음():
    assert one([((BOARD * 0.85).astype(np.uint8), [])] * 5).state == EMPTY


def test_모델이_놓친_물건이나_손은_비어_있음이_아님():
    blocked = BOARD.copy()
    blocked[180:220, 100:200] = (90, 120, 170)
    assert one([(blocked, [])] * 5).state == UNKNOWN
    covered = BOARD.copy()
    covered[:] = 40
    assert one([(covered, [])] * 5).state == UNKNOWN


@pytest.mark.parametrize("seen", [
    [tool(conf=0.3)],                     # 점수가 낮음
    [tool(x=190)],                        # 자리에 걸쳐 있음
    [tool(), tool("saw")],                # 같은 곳에 이름이 둘
])
def test_애매하면_확인_못_함(seen):
    assert one([(BOARD, seen)] * 5).state == UNKNOWN


def test_장마다_엇갈리면_확인_못_함():
    yes, no = (BOARD, [tool()]), (BOARD, [])
    assert one([yes] * 3 + [no] * 2).state == UNKNOWN
    assert one([no] * 3 + [yes] * 2).state == UNKNOWN
    assert one([yes] * 4 + [no]).state == PRESENT


def test_사진이_모자라면_확인_못_함():
    assert one([(BOARD, [])] * 4).state == UNKNOWN and one([]).state == UNKNOWN


def test_자리_밖의_공구():
    away = tool("file", x=400)
    assert outside([slot()], [(BOARD, [tool(), away])] * 5) == [("file", away.box)]
    assert outside([slot()], [(BOARD, [away])] * 2 + [(BOARD, [])] * 3) == []


def test_마우스로_등록하고_저장했다가_읽기(tmp_path):
    slots = []
    e = Editor(slots, ["hammer", "cutter"])
    e.size = (640, 480)
    e.mouse(cv2.EVENT_LBUTTONDOWN, 200, 300)
    e.mouse(cv2.EVENT_LBUTTONUP, 100, 100)
    e.key(ord("1"), BOARD)
    e.key(ord("e"), BOARD)
    e.key(255, BOARD)
    save(tmp_path, slots, (640, 480))
    (got,), size = load(tmp_path)
    assert (got.name, got.tool, got.box, size) == ("S1", "cutter", BOX, (640, 480))
    assert (got.empty == slots[0].empty).all()
    e.mouse(cv2.EVENT_LBUTTONDOWN, 5, 5)
    e.mouse(cv2.EVENT_LBUTTONUP, 6, 6)
    assert e.chosen is None and len(slots) == 1
    e.mouse(cv2.EVENT_LBUTTONDOWN, 150, 150)
    e.mouse(cv2.EVENT_LBUTTONUP, 150, 150)
    e.key(ord("x"), BOARD)
    assert slots == []


def test_그림은_원본을_바꾸지_않음():
    frames = [(BOARD, [tool("file", x=400)])] * 5
    before = BOARD.copy()
    assert (draw(BOARD, judge([slot()], frames), outside([slot()], frames)) != before).any() and (BOARD == before).all()
