import json
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from gt_control.measure import webcam_shoot as w

NAMES = ["받침", "볼트"]


def scene(big=(500, 300), small=(700, 400), light=0, person=None):
    img = np.full((720, 1280, 3), (60, 110, 160), np.uint8)              # 나무 책상 위의 흰 판
    cv2.fillPoly(img, [np.int32([(270, 215), (905, 215), (1130, 630), (10, 640)])], (190, 190, 190))
    if person:
        cv2.rectangle(img, person, (person[0] + 150, person[1] + 200), (70, 60, 120), -1)
    if big:
        cv2.rectangle(img, big, (big[0] + 60, big[1] + 45), (30, 30, 190), -1)
    if small:
        cv2.rectangle(img, small, (small[0] + 45, small[1] + 11), (60, 65, 65), -1)
    return (img.astype(int) + light).clip(0, 255).astype(np.uint8)


EMPTY = scene(None, None)
CORNERS = [(270, 215), (1130, 630), (905, 215), (10, 640)]              # 클릭 순서는 상관없다
INSIDE = w.board(CORNERS, EMPTY.shape)


@pytest.mark.parametrize("light", [0, 15, -15])
def test_큰_것부터_찾고_전체_밝기가_달라져도_됨(light):
    found = w.things(scene(light=light), EMPTY, INSIDE)
    assert len(found) == 2
    assert np.allclose(found[0].mean(0), (530, 322), atol=2) and np.allclose(found[1].mean(0), (722, 405), atol=2)


def test_판_밖에서_사람이_움직여도_무시():
    assert len(w.things(scene(person=(1100, 20)), EMPTY, INSIDE)) == 2


def test_붙어_있거나_그대로면_찍지_않음():
    found = w.things(scene(), EMPTY, INSIDE)
    last = [c.mean(0) for c in found]
    assert w.problem(found, NAMES, []) == ""
    assert "1개" in w.problem(w.things(scene(small=(545, 320)), EMPTY, INSIDE), NAMES, [])
    assert "같습니다" in w.problem(found, NAMES, last)
    assert w.problem(w.things(scene(small=(800, 260)), EMPTY, INSIDE), NAMES, last) == ""


def test_빈_판부터_찍고_옮길_때마다_저장(tmp_path):
    todo = [(EMPTY, 13), (scene(), 13), (scene(), 13), (scene((300, 200), (800, 500)), 13), (EMPTY, ord("q"))]

    class Cam:
        def read(self):
            return todo[0][0].copy()

    Cam.fresh = lambda self: now[0]
    now = [None]

    def key(_):
        now[0], k = todo.pop(0)
        return k

    assert w.shoot(Cam(), NAMES, str(tmp_path), CORNERS, show=lambda *a: None, key=key) == 2      # 옮기지 않은 것은 저장하지 않는다
    assert sorted(p.name for p in tmp_path.iterdir()) == ["001.png", "002.png", "board.png", "empty.png", "shots.json"]
    assert json.loads((tmp_path / "shots.json").read_text())["names"] == NAMES


def test_모서리를_다_클릭하기_전에는_찍지_않음(tmp_path):
    cam, keys = Mock(), [13, 13, ord("q")]
    cam.read.return_value = EMPTY
    assert w.shoot(cam, NAMES, str(tmp_path), CORNERS[:3], show=lambda *a: None, key=lambda _: keys.pop(0)) == 0
    assert not list(tmp_path.iterdir())


def test_r을_누르면_모서리부터_다시(tmp_path):
    cam, keys, corners = Mock(), [13, ord("r"), 13, ord("q")], CORNERS[:]
    cam.read.return_value = cam.fresh.return_value = EMPTY
    assert w.shoot(cam, NAMES, str(tmp_path), corners, show=lambda *a: None, key=lambda _: keys.pop(0)) == 0
    assert corners == []


def put(img, *boxes):
    out = img.copy()
    for x, y, a, b in boxes:
        cv2.rectangle(out, (x, y), (x + a, y + b), (40, 60, 40), -1)
    return out


def play(todo, tmp_path, still, moving):
    """(사진, 누를 키)를 차례로 넣어 mix를 돌린다."""
    now = [None]

    class Cam:
        read = staticmethod(lambda: todo[0][0].copy())
        fresh = staticmethod(lambda: now[0])

    def key(_):
        now[0], k = todo.pop(0)
        return k

    n = w.mix(Cam(), still, moving, str(tmp_path), CORNERS[:], show=lambda *a: None, key=key)
    return n, json.loads((tmp_path / "shots.json").read_text())["shots"]


A, B, BIG, BIG2, BOLT, BOLT2 = (300, 300, 120, 30), (420, 300, 30, 120), (600, 300, 70, 60), (700, 450, 70, 60), (520, 500, 30, 15), (350, 520, 30, 15)


def test_섞어_찍기는_닿아_있어도_놓은_순서로_이름을_붙임(tmp_path):
    a, ab = put(EMPTY, A), put(EMPTY, A, B)
    n, shots = play([(EMPTY, 13), (a, 13), (ab, 13), (put(ab, BIG, BOLT), 13), (put(ab, BIG2, BOLT2), 13), (EMPTY, ord("q"))], tmp_path, ["망치", "줄"], NAMES)
    assert n == 4
    assert [[t["name"] for t in s["things"]] for s in shots] == [["망치"], ["망치", "줄"], ["망치", "줄", *NAMES], ["망치", "줄", *NAMES]]
    line = np.vstack([np.array(p) for p in shots[1]["things"][1]["parts"]])
    assert line[:, 0].min() > 410 and line[:, 1].max() > 410             # 줄의 윤곽에 망치가 섞이지 않는다


def test_섞어_찍기는_두_개를_놓거나_가리면_찍지_않음(tmp_path):
    a = put(EMPTY, A)
    n, _ = play([(EMPTY, 13), (put(EMPTY, A, BIG2), 13), (a, 13), (cv2.rectangle(a.copy(), (310, 290), (350, 340), (30, 30, 190), -1), 13), (a, ord("q"))],
                tmp_path, ["망치", "줄"], NAMES)
    assert n == 1


def test_섞어_찍기에서_u는_이_배치만_버리고_다음_배치는_순서가_바뀜(tmp_path, monkeypatch):
    monkeypatch.setattr(w, "MOVES", 1)
    a, ab = put(EMPTY, A), put(EMPTY, A, B)
    full = put(ab, BIG, BOLT)
    n, shots = play([(EMPTY, 13), (a, 13), (ab, 13), (full, 13), (EMPTY, 13), (a, 13), (a, ord("u")), (EMPTY, 13), (a, 13), (a, ord("q"))], tmp_path, ["망치", "줄"], NAMES)
    assert n == 4 and [s["turn"] for s in shots] == [1, 1, 1, 2]
    assert shots[3]["things"][0]["name"] == "줄"


def test_점이_네_개보다_많으면_움푹한_곳을_뺀다():
    m = w.board([(400, 245), (905, 235), (1120, 625), (15, 630), (200, 345), (400, 345)], EMPTY.shape)
    assert not m[300, 330] and m[300, 450] and m[400, 330]


def test_놓아_둔_공구가_조금_밀리면_따라가고_많이_움직이면_찍지_않음(tmp_path):
    a = put(EMPTY, A)
    near, far = put(EMPTY, (304, 303, 120, 30), BIG), put(EMPTY, (300, 420, 120, 30), BIG)
    n, shots = play([(EMPTY, 13), (a, 13), (far, 13), (near, 13), (a, ord("q"))], tmp_path, ["망치", "줄"], NAMES)
    assert n == 2
    assert abs(np.array(shots[1]["things"][0]["parts"][0])[:, 0].min() - 304) <= 2


def test_한쪽만_밝아져도_물건으로_보지_않음():
    x = np.linspace(0.75, 1.2, 1280)[None, :, None]
    found = w.things((scene() * x).clip(0, 255).astype(np.uint8), EMPTY, INSIDE)
    assert len(found) == 2


def test_선에_걸치면_찍지_않고_끊기면_이어_찍음(tmp_path):
    a = put(EMPTY, A)
    assert play([(EMPTY, 13), (a, 13), (put(a, (880, 200, 40, 60)), 13), (a, ord("q"))], tmp_path, ["망치", "줄"], NAMES)[0] == 1
    todo = [(a, 0), (put(EMPTY, A, B), 13), (a, ord("q"))]
    now = [None]

    class Cam:
        read = staticmethod(lambda: todo[0][0].copy())
        fresh = staticmethod(lambda: now[0])

    def key(_):
        now[0], k = todo.pop(0)
        return k

    assert w.mix(Cam(), ["망치", "줄"], NAMES, str(tmp_path), CORNERS[:], True, show=lambda *a: None, key=key) == 2
    assert [t["name"] for t in json.loads((tmp_path / "shots.json").read_text())["shots"][1]["things"]] == ["망치", "줄"]
