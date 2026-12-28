"""hook_find: 정면으로 편 걸이판 그림에서 후크 반달판 자리를 찾는지. 그림은 docs/scene의 구멍 격자로 만든다"""
import json
from pathlib import Path

import cv2
import numpy as np

from gt_control.clean_map import MM, rack_frame
from gt_control.hook_find import board_pixels, compare, find_hooks

SCENE = Path(__file__).resolve().parents[3] / "docs/scene"


def board(hooks, marks=True, seed=0):
    """흰 판, 구멍, 반달판 그늘, 검은 X 표시. (그림, scene)"""
    scene = json.loads((SCENE / "scene.json").read_text())
    _, _, _, w, h = rack_frame(scene["rack"])
    rng = np.random.default_rng(seed)
    img = np.clip(cv2.GaussianBlur(rng.normal(175, 4, (int(h / MM), int(w / MM))), (0, 0), 3), 0, 255).astype(np.uint8)   # 실제 편 사진처럼 매끈한 판
    px = board_pixels(scene)
    for p in px.values():
        cv2.circle(img, tuple(int(v) for v in p), int(2.5 / MM), 90, -1)
    for r, c in hooks:
        m = (px[r, c] + px[r, c + 1]) / 2 + [0, 7 / MM]
        cv2.ellipse(img, tuple(int(v) for v in m), (int(15 / MM), int(10 / MM)), 0, 0, 180, 150, int(1.5 / MM))
        cv2.line(img, tuple(int(v) for v in m - [15 / MM, 0]), tuple(int(v) for v in m + [15 / MM, 0]), 160, int(1 / MM))
        cv2.circle(img, tuple(int(v) for v in m), int(6 / MM), 165, -1)
    if marks:
        m = ((px[10, 10] + px[10, 11]) / 2).astype(int)
        for s in (1, -1):
            cv2.line(img, tuple(m - [20, 20 * s]), tuple(m + [20, 20 * s]), 30, 4)
        cv2.line(img, tuple(px[1, 10].astype(int)), tuple(px[1, 11].astype(int)), 30, 4)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), scene


def test_finds_hooks_not_marks():
    spots = [(3, 8), (3, 10), (3, 16), (5, 11), (7, 17), (9, 7)]
    img, scene = board(spots)
    found = find_hooks(img, scene)
    assert [(h["row"], h["cols"][0]) for h in found] == sorted(spots)


def test_empty_board_has_no_hooks():
    img, scene = board([], seed=1)
    assert find_hooks(img, scene) == []


def test_kind_comes_from_known_hooks_only():
    img, scene = board([(3, 10), (5, 11)])
    known = [{"row": 3, "cols": [10, 11], "type": "straight"}, {"row": 3, "cols": [16, 17], "type": "bent"}]
    found = find_hooks(img, scene, known)
    assert [h["type"] for h in found] == ["straight", "unknown"]
    assert compare(found, known) == ([(3, (10, 11))], [(5, (11, 12))], [(3, (16, 17))])
