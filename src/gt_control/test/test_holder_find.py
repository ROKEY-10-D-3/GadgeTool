"""가상 작업장에 칸 두 개짜리 꽂이를 두고 찍어 찾아 본다. 진짜 스캔으로는 아직 확인하지 않았다."""
import json

import cv2
import numpy as np
import pytest

from gt_control.common import scene_scan as ss
from gt_control.holder import holder_find as hf
from test_scene_scan import BENCH, K, TABLE, X, box, render

RACK = box((592, -424, 295), (494, 12, 480), lean=12)
W, D, H = 150, 80, 100                                       # 바깥 가로, 앞뒤, 높이


def holder(x, y):
    z = TABLE + H / 2
    walls = [((x, y - D / 2 + 2, z), (W, 4, H)), ((x, y + D / 2 - 2, z), (W, 4, H))]
    walls += [((x + s * (W / 2 - 2), y, z), (4, D, H)) for s in (-1, 1)] + [((x, y, z), (4, D, H)), ((x, y, TABLE + 2), (W, D, 4))]
    return [box(c, s) for c, s in walls]


def scan(folder, world):
    todo = {i: q for i, group, q in ss.Planner(X).todo if group == "rack"}
    poses, views = ss.camera_poses(X), []
    off = np.eye(4)
    off[2, 3] = ss.TCP_LENGTH
    for i in sorted(todo):
        C, name = poses[i - 1][1], f"{i:02d}"
        cv2.imwrite(f"{folder}/{name}_depth.png", render(C, world, step=4))
        cv2.imwrite(f"{folder}/{name}.png", np.full((720, 1280, 3), 120, np.uint8))
        views.append(dict(name=name, joints=todo[i].tolist(), camera=C.tolist()))
    (folder / "views.json").write_text(json.dumps(dict(K=K.tolist(), table=TABLE, views=views)))
    ss.calc(str(folder))


@pytest.mark.parametrize("x", [235, 935])                    # 걸이판의 로봇 쪽 옆, 먼 쪽 옆
def test_양옆의_꽂이를_찾음(tmp_path, x):
    scan(tmp_path, [BENCH, RACK, *holder(x, -390)])
    found = hf.find(tmp_path)
    assert len(found) == 1
    h = found[0]
    assert np.abs(h["rim"] - [x, -390, TABLE + H]).max() < 8
    assert np.abs(h["size"] - [W, D]).max() < 12 and h["lean"] < 4
    assert np.abs(h["slots"][0] - [x + W / 4, -390, TABLE + H]).max() < 10       # 마주 봐서 왼쪽(+x)이 1번
    assert np.abs(h["slots"][1] - [x - W / 4, -390, TABLE + H]).max() < 10
    assert hf.picture(tmp_path, found, tmp_path / "holder.png")


def test_걸이판에_바짝_붙은_꽂이(tmp_path):
    """2026-12-31 실제 배치. 걸이판과 15mm 떨어져 책상 위에 서 있어 걸이판 모서리와 한 덩어리로 묶였다."""
    scan(tmp_path, [BENCH, RACK, *holder(257, -330)])
    h, = hf.find(tmp_path)
    assert np.abs(h["rim"] - [257, -330, TABLE + H]).max() < 8 and np.abs(h["size"] - [W, D]).max() < 14


def test_꽂이가_없으면_없다고_함(tmp_path):
    scan(tmp_path, [BENCH, RACK])
    assert hf.find(tmp_path) == []


def test_저장하면_확인_전으로_적고_예전_것을_남김(tmp_path):
    h = dict(rim=np.zeros(3), axis=np.array([0, 0, 1.]), along=np.array([-1., 0, 0]), size=np.array([150., 80]), slots=[np.zeros(3)] * 2)
    file = tmp_path / "holders.json"
    for _ in range(2):
        hf.save(file, hf.record(h, "scene_x", [60, 70], 95))
    entry = json.loads(file.read_text())["holders"][0]
    assert entry["checked"] is False and [s["id"] for s in entry["slots"]] == [1, 2] and entry["slots"][0]["inner"] == [60, 70]
    assert len(list(tmp_path.glob("*.bak"))) == 1
