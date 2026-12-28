"""흰 걸이판을 계산으로 그려 넣고 걸린 공구와 빈 후크를 찾는지 본다. 실제 사진은 쓰지 않는다."""
import json
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gt_vision import rack_scan as s

K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
R, U, N = np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([0, 1.0, 0])      # 판은 y=-400, 로봇 쪽이 +y
HOOKS = {"a": np.array([550.0, -400, 450]), "b": np.array([500.0, -400, 450]), "c": np.array([700.0, -400, 450])}


def board():
    holes = [[700 - 25 * i, -400, 500 - 25 * j] for i in range(10) for j in range(14)]
    return SimpleNamespace(rack=SimpleNamespace(r=R, u=U, n=N, hooks=[("a", HOOKS["a"], "bent")]), order=["c", "a", "b"], holes=holes,
                           hooks={k: {"shape": (k, v, "bent")} for k, v in HOOKS.items()})


def scan(folder, tools, views=4, seen=None, save_tools=True):
    """tools: {이름: (걸이판 좌표의 꼭짓점들, 튀어나온 거리)}"""
    os.makedirs(folder)
    rows, found = [], {}
    for n in range(views):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.stack([R, -U, -N], 1), [600 + 20 * n, 150, 400]
        def pixel(P):
            C = (P - T[:3, 3]) @ T[:3, :3]
            return np.round(C[:, :2] / C[:, 2:] * 900 + [640, 360]).astype(np.int32)
        image, depth = np.full((720, 1280, 3), 200, np.uint8), np.full((720, 1280), 550, np.uint16)
        for h in board().holes:
            cv2.circle(image, tuple(int(v) for v in pixel(np.array([h], float))[0]), 7, (60, 60, 60), -1)
        name, found[f"{n:02d}"] = f"{n:02d}", []
        for tool, (corners, out) in tools.items():
            P = pixel(np.array([HOOKS["a"] + R * x + U * y + N * out for x, y in corners]))
            cv2.fillPoly(image, [P], (60, 50, 40))
            cv2.fillPoly(depth, [P], 550 - out)
            if seen is None or n in seen:
                found[name].append({"name": tool, "conf": 0.9, "outline": P.tolist()})
        cv2.imwrite(f"{folder}/{name}.png", image)
        cv2.imwrite(f"{folder}/{name}_depth.png", depth)
        rows.append({"name": name, "camera": T.tolist()})
    with open(f"{folder}/views.json", "w") as f:
        json.dump({"K": K.tolist(), "views": rows}, f)
    if save_tools:
        with open(f"{folder}/tools.json", "w") as f:
            json.dump(found, f)
    return str(folder)


WRENCH = [(-8, 12), (8, 12), (8, -130), (-8, -130)]
HAMMER = [(-12, 25), (62, 25), (62, 3), (33, 3), (33, -140), (17, -140), (17, 3), (-12, 3)]       # 머리가 a와 b에 걸침


def test_빈_판은_모두_비어_있음(tmp_path):
    out = s.judge(scan(tmp_path / "x", {}), board())
    assert out["tools"] == {} and set(out["hooks"].values()) == {"비어 있음"}


@pytest.mark.parametrize("views, unknown", [
    (["aa"], "a"), (["a"], "a"), (["a", "a", "b", "b"], "ab"),
    (["ab", "a"], "ab"), (["ab", "ab", "a", "a"], "ab")])
def test_사진마다_한_표로_자리가_불확실하면_비었다고_하지_않음(tmp_path, monkeypatch, views, unknown):
    folder = scan(tmp_path / "x", {}, save_tools=False)
    found = {f"{n:02d}": [{"name": "wrench", "conf": 0.9, "outline": WRENCH} for i in row] for n, row in enumerate(views)}
    hooks = iter("".join(views))
    monkeypatch.setattr(s, "holding", lambda points, positions: [next(hooks)])
    out = s.judge(folder, board(), found)
    assert out["tools"] == {}
    assert out["hooks"] == {i: "확인 못 함" if i in unknown else "비어 있음" for i in HOOKS}


def test_구멍에_끼운_공구는_후크_하나에(tmp_path):
    out = s.judge(scan(tmp_path / "x", {"wrench": (WRENCH, 14)}), board())
    assert out["tools"] == {"wrench": ["a"]} and out["hooks"] == {"a": "있음", "b": "비어 있음", "c": "비어 있음"}


def test_머리를_얹은_공구는_후크_두_개에(tmp_path):
    out = s.judge(scan(tmp_path / "x", {"hammer": (HAMMER, 25)}), board())
    assert out["tools"] == {"hammer": ["a", "b"]} and out["hooks"]["c"] == "비어 있음"


@pytest.mark.parametrize("seen", [(), (0,)])
def test_모델이_놓쳐도_비었다고_하지_않음(tmp_path, seen):
    out = s.judge(scan(tmp_path / "x", {"wrench": (WRENCH, 14)}, seen=seen), board())
    assert out["tools"] == {} and out["hooks"]["a"] == "확인 못 함"


def test_판에서_먼_공구와_책상_공구는_걸린_것이_아님(tmp_path):
    assert s.judge(scan(tmp_path / "x", {"wrench": (WRENCH, 200)}), board())["tools"] == {}
    low = [(x, y - 180) for x, y in WRENCH]
    assert s.judge(scan(tmp_path / "y", {"wrench": (low, 14)}), board())["tools"] == {}


def test_찍은_시각은_폴더_이름을_먼저_믿음(tmp_path):
    folder = scan(tmp_path / "scene_0102_030405", {}, views=1)
    at = s.taken_at(folder, [folder + "/00.png"])
    import time
    assert time.strftime("%m%d_%H%M%S", time.localtime(at)) == "0102_030405"


def test_찾은_결과가_없으면_알려_줌(tmp_path):
    folder = scan(tmp_path / "x", {}, save_tools=False)
    with pytest.raises(FileNotFoundError):
        s.judge(folder, board())
