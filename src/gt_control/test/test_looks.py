"""색으로 가르는 공구와 건넬 방향을 등록한 공구 파일에서도 읽는지"""
import json

import cv2
import numpy as np

from gt_control.rack.board_give import handle_up
from gt_control.common.photo_eyes import BLACK, BLUE, looks, tell_apart

SQUARE = np.array([[100, 100], [300, 100], [300, 200], [100, 200]], float)


def use(tmp_path, monkeypatch, **items):
    (tmp_path / "tools").mkdir()
    for name, item in items.items():
        (tmp_path / "tools" / f"{name}.json").write_text(json.dumps({"id": name, **item}))
    monkeypatch.setenv("GT_DATA_DIR", str(tmp_path))


def painted(bgr):
    img = np.full((400, 400, 3), 200, np.uint8)
    cv2.fillPoly(img, [np.int32(SQUARE)], bgr)
    return img


def test_등록한_색_공구를_가른다(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, red_saw={"ko": "빨간 톱", "kind": "saw", "hang": {"way": "hole"}, "look": {"color": "red", "vivid": 120}})
    by = looks()
    assert by["red_saw"] == ("saw", "red", 120.0) and BLUE in by
    assert tell_apart(painted((20, 20, 220)), [("saw", 0.9, SQUARE)], by)[0][0] == "red_saw"
    assert tell_apart(painted((90, 90, 90)), [("saw", 0.9, SQUARE)], by)[0][0] == "saw"


def test_파란_몽키는_그대로_가른다(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch)
    assert tell_apart(painted((220, 60, 10)), [(BLACK, 0.9, SQUARE)])[0][0] == BLUE
    assert tell_apart(painted((40, 40, 40)), [(BLACK, 0.9, SQUARE)])[0][0] == BLACK


def test_지운_파란_몽키는_가르지_않는다(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, monkey_wrench_blue={"removed": True})
    assert BLUE not in looks()
    assert tell_apart(painted((220, 60, 10)), [(BLACK, 0.9, SQUARE)])[0][0] == BLACK


def test_건넬_방향은_공구_파일을_먼저_본다(tmp_path, monkeypatch):
    use(tmp_path, monkeypatch, red_saw={"ko": "빨간 톱", "kind": "saw", "hang": {"way": "hole"}, "give": "handle"},
        monkey_wrench={"ko": "검은 몽키", "kind": "monkey_wrench", "hang": {"way": "hole"}, "give": "head"})
    assert handle_up("red_saw") and not handle_up("monkey_wrench")
    assert handle_up("monkey_wrench_blue") and not handle_up("hammer")
