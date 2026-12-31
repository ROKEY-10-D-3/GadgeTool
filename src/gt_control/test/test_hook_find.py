"""hook_find: 정면으로 편 걸이판 그림에서 후크 반달판 자리를 찾는지. 그림은 docs/scene의 구멍 격자로 만든다"""
import json
from pathlib import Path

import cv2
import numpy as np

from gt_control.common.clean_map import MM, rack_frame
from gt_control.rack import hook_find
from gt_control.rack.hook_find import board_pixels, compare, find_hooks, glance, is_one

SCENE = Path(__file__).resolve().parent / "scene"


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


def photo(folder, hooks, tool=None):
    """그린 걸이판을 걸이판 앞 카메라에서 본 사진 한 장으로 바꿔 overview 폴더처럼 남긴다. tool은 판 위의 네모(편 사진의 픽셀)"""
    img, scene = board(hooks)
    if tool is not None:
        cv2.fillPoly(img, [np.int32(tool)], (60, 70, 20))
    corner, right, up, w, h = rack_frame(scene["rack"])
    n = np.cross(right, up)
    C = np.eye(4)
    C[:3, :3] = np.stack([right, -up, -n], 1)                # 판을 마주 본다. 기울기는 아래에서 준다
    C[:3, 3] = corner + right * w / 2 - up * h / 2 + n * 700 + right * 60
    K = np.array([[909.0, 0, 640], [0, 909.0, 360], [0, 0, 1]])
    ends = np.float32([(0, 0), (img.shape[1], 0), (img.shape[1], img.shape[0]), (0, img.shape[0])])
    P = ((corner + (ends[:, :1] * right - ends[:, 1:] * up) * MM) - C[:3, 3]) @ C[:3, :3] @ K.T
    M = cv2.getPerspectiveTransform(ends, (P[:, :2] / P[:, 2:]).astype(np.float32))
    cv2.imwrite(str(folder / "01.png"), cv2.warpPerspective(img, M, (1280, 720), flags=cv2.INTER_AREA))
    (folder / "views.json").write_text(json.dumps({"K": K.tolist(), "views": [{"name": "01", "camera": C.tolist()}]}))
    return None if tool is None else cv2.perspectiveTransform(np.float32(tool)[None], M)[0].tolist()


def rows(spots):
    return [{"row": r, "cols": [c, c + 1], "type": "bent"} for r, c in spots]


def test_한_장에서_빠진_후크와_새_후크를_찾음(tmp_path, monkeypatch):
    monkeypatch.setattr(hook_find, "SCENE", SCENE)
    there = [(5, 8), (5, 13), (11, 7)]
    photo(tmp_path, there)
    assert glance(tmp_path, rows(there)) == ([], [])
    assert glance(tmp_path, rows([*there, (5, 4)])) == ([(5, (4, 5))], [])
    assert glance(tmp_path, rows(there[:2])) == ([], [(11, (7, 8))])
    assert glance(tmp_path, rows([(5, 8), (5, 13), (11, 5)])) == ([(11, (5, 6))], [(11, (7, 8))])      # 옮긴 후크


def test_공구에_가린_후크는_없다고_하지_않음(tmp_path, monkeypatch):
    monkeypatch.setattr(hook_find, "SCENE", SCENE)
    px = board_pixels(json.loads((SCENE / "scene.json").read_text()))
    m = (px[5, 8] + px[5, 9]) / 2
    tool = [m + d for d in ([-40, -40], [40, -40], [40, 300], [-40, 300])]
    line = photo(tmp_path, [(5, 13), (11, 5)], tool)
    assert glance(tmp_path, rows([(5, 8), (5, 13), (11, 5)]), [line]) == ([], [])


def test_사진_한_장_폴더를_구별함(tmp_path):
    for name in ("overview_1231_1", "scene_1231_1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "views.json").write_text("{}")
    assert is_one(tmp_path / "overview_1231_1") and not is_one(tmp_path / "scene_1231_1")


def test_한_칸_옮긴_후크와_오른쪽_끝_후크를_알아봄(monkeypatch):
    """2026-12-31 실제 점수. 전에는 둘 다 말하지 않아 로봇이 옛 자리로 알고 움직일 뻔했다."""
    real = {(2, 8): 7.2, (2, 9): 6.3, (2, 10): 7.1, (2, 12): 6.0, (2, 13): 2.7, (2, 15): 7.0, (2, 18): 9.3}
    monkeypatch.setattr(hook_find, "flatten", lambda *a: (None, None, None))
    monkeypatch.setattr(hook_find, "scores", lambda *a: real)
    assert glance("", rows([(2, 8), (2, 10), (2, 13), (2, 15)])) == ([(2, (13, 14))], [(2, (12, 13)), (2, (18, 19))])
    assert glance("", rows([(2, 8), (2, 10), (2, 12), (2, 15), (2, 18)])) == ([], [])


def test_맨_오른쪽_칸도_본다():
    img, scene = board([(5, 18)])
    assert [(h["row"], h["cols"]) for h in find_hooks(img, scene)] == [(5, [18, 19])]
