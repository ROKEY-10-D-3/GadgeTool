"""만든 점으로 스캔 분류를 확인한다."""
import json

import numpy as np

from gt_control.common import cloud_view
from gt_control.rack import scene_parts as sp

RACK = dict(point=[300, -400, 300], normal=[0, 1, 0], low=[50, -400, 50], high=[550, -400, 550])
HOOK = ("2행 3-4열", np.array([200, -400, 450]), "bent", "hooks.json")


def block(x, y, z, step=8):
    return np.stack(np.meshgrid(*(np.arange(a, b + 1, step) for a, b in (x, y, z))), -1).reshape(-1, 3)


TABLE = block((0, 600), (-300, 300), (0, 0))
BOARD = block((50, 550), (-400, -400), (50, 550))


def test_table_box_mat():
    mat = block((100, 400), (-150, 150), (10, 10))
    box = block((460, 520), (0, 60), (8, 80))
    P = np.vstack([TABLE, mat, box])
    parts, ids = sp.classify(P, 0, RACK, [], {})
    assert sorted(o["kind"] for o in parts) == ["mat", "object", "table"]
    assert parts[ids[-1] - 1]["kind"] == "object"
    assert "10.0mm" in parts[ids[len(TABLE)] - 1]["why"]


def test_hung_and_unknown():
    tool = block((188, 212), (-376, -368), (300, 460))
    other = tool + [180, 0, 0]
    rod = block((200, 200), (-384, -360), (450, 450))
    P = np.vstack([BOARD, tool, other, rod, [800, 50, 30]])
    parts, ids = sp.classify(P, 0, RACK, [HOOK], {})
    assert [o["kind"] for o in parts] == ["rack", "hook", "object", "tool", "object"]
    assert parts[ids[len(BOARD)] - 1]["kind"] == "tool"
    assert parts[ids[len(BOARD)] - 1]["name"] == ""
    assert parts[ids[-2] - 1]["kind"] == "hook"
    assert parts[ids[-1] - 1]["points"] == 1
    assert ids.min() == 1


def test_tool_name():
    hammer = dict(way="head", left=37, right=33, thick=25, down=160)
    Q = np.array([[0, 0, 0], [70, 190, 25]])
    assert sp.tool_name(Q, {"hammer": hammer}) == "hammer"
    assert not sp.tool_name(Q, {"hammer": hammer, "other": hammer})


def test_empty_hook_and_files(tmp_path):
    scene = tmp_path / "scene"
    scene.mkdir()
    holes = [dict(row=2, col=c, xyz=[x, -400, 450]) for c, x in [(3, 212), (4, 188)]]
    (scene / "scene.json").write_text(json.dumps(dict(rack=RACK, holes=dict(list=holes))))
    (scene / "hooks.json").write_text(json.dumps(dict(hooks=[dict(row=2, cols=[3, 4], type="bent")], tools={})))
    (tmp_path / "scene.json").write_text(json.dumps(dict(bench=dict(height=0))))
    stand = block((90, 510), (-380, -360), (24, 48))
    P = np.vstack([TABLE, BOARD, stand])
    cloud_view.save_ply(tmp_path / "cloud.ply", P, np.zeros_like(P))
    out = tmp_path / "result"
    result = sp.make(tmp_path, scene, out)
    assert result == json.loads((out / "parts.json").read_text())
    assert (out / "parts.png").stat().st_size
    assert not (tmp_path / "parts.png").exists()
    assert [o["kind"] for o in result["parts"]] == ["table", "rack", "hook", "stand"]
    hook = result["parts"][2]
    assert not hook["points"] and not hook["sure"] and "hooks.json" in hook["why"]
    assert hook["high"][1] > -350
    with np.load(out / "parts.npz") as data:
        assert data["points"].dtype == np.float32 and data["part"].dtype == np.uint16
        np.testing.assert_allclose(data["points"], P, atol=.001)
        for k, o in enumerate(result["parts"], 1):
            assert o["id"] == k and o["points"] == (data["part"] == k).sum()


def test_photo_and_config(tmp_path, monkeypatch):
    holes = [dict(row=2, col=c, xyz=[x, -400, 450]) for c, x in [(3, 212), (4, 188)]]
    scene = dict(rack=RACK, holes=dict(list=holes))
    sp.cv2.imwrite(str(tmp_path / "rack.png"), np.zeros((20, 20, 3), np.uint8))
    found = [dict(row=2, cols=[3, 4], type="unknown")]
    monkeypatch.setattr(sp.hook_find, "find_hooks", lambda *args: found)
    holes.append(dict(row=2, col=5, xyz=[164, -400, 450]))
    known = [dict(row=2, cols=[4, 5], type="bent")]
    sticks = list(sp.hooks(tmp_path, scene, known))
    assert [s[-1] for s in sticks] == ["hook_find", "hooks.json"]
    parts, ids = sp.classify(BOARD, 0, RACK, sticks, {})
    assert parts[1]["points"] == 0 and "종류 미상" in parts[1]["why"]
    assert "hook_find" in parts[1]["why"] and "hooks.json" in parts[2]["why"]
    assert np.all(ids == 1)


def test_low_box_and_surface_noise():
    mat = block((100, 400), (-150, 150), (10, 10))
    box = block((200, 240), (0, 40), (15, 30), step=5)
    P = np.vstack([TABLE, mat, BOARD, [500, 200, 13], [300, 80, 23], [300, -387, 250], box])
    parts, ids = sp.classify(P, 0, RACK, [], {})
    assert [parts[k - 1]["kind"] for k in ids[-len(box)-3:-len(box)]] == ["table", "mat", "rack"]
    assert np.all(ids[-len(box):] == ids[-1])
    obj = parts[ids[-1] - 1]
    assert obj["kind"] == "object" and not obj["name"] and obj["high"][2] == 30


def test_outside_and_small():
    box = block((900, 948), (0, 40), (20, 20))
    P = np.vstack([TABLE, box, [100, 0, -30], [120, 50, 40], [500, 50, 60]])
    parts, ids = sp.classify(P, 0, RACK, [], {})
    objects = {o["name"]: o["points"] for o in parts if o["kind"] == "object"}
    assert objects == {"작업장 밖": 7, "작은 조각": 2, "": 36}
    assert ids[-1] == ids[-2] and ids[-3] == ids[-4]


def test_flat_objects():
    mat = block((100, 400), (-150, 150), (10, 10))
    wrench = np.vstack([block((448, 560), (0, 16), (7, 7)),
                        block((424, 440), (-8, 24), (7, 7)),
                        block((568, 584), (-8, 24), (7, 7))])
    knife = block((160, 320), (0, 24), (17, 17))
    hung = block((192, 208), (-393, -393), (280, 424))
    P = np.vstack([TABLE, mat, BOARD, wrench, knife, hung])
    parts, ids = sp.classify(P, 0, RACK, [HOOK], {})
    assert sum(o["kind"] == "object" for o in parts) == 3
    end = len(P)
    for points, label in [(hung, "걸이판"), (knife, "깔판"), (wrench, "책상")]:
        k = ids[end - 1]
        assert np.all(ids[end - len(points):end] == k)
        obj = parts[k - 1]
        assert obj["kind"] == "object" and not obj["sure"]
        assert label in obj["why"] and "7.0mm" in obj["why"]
        end -= len(points)


def test_bent_surface_and_edges():
    table = TABLE.astype(float)
    table[:, 2] = 4 * np.sin(table[:, 0] / 100) + np.random.default_rng(0).normal(0, .6, len(table))
    mat = block((100, 400), (-150, 150), (10, 10))
    edge = block((100, 400), (154, 170), (17, 17))
    plate = block((184, 216), (-393, -393), (440, 464))
    seam = block((80, 320), (-393, -393), (200, 200))
    P = np.vstack([table, mat, edge, BOARD, plate, seam])
    parts, _ = sp.classify(P, 0, RACK, [HOOK], {})
    assert not any(o["kind"] == "object" for o in parts)


def test_tool_beside_mat():
    mat = block((100, 396), (-150, 150), (10, 10))
    for gap in (8, 16, 24):
        tool = block((396 + gap, 412 + gap), (-64, 64), (7, 7))
        parts, ids = sp.classify(np.vstack([TABLE, mat, tool]), 0, RACK, [], {})
        assert np.all(ids[-len(tool):] == ids[-1])
        assert parts[ids[-1] - 1]["kind"] == "object"
        assert parts[ids[-1] - 1]["points"] == len(tool)


def test_lifted_mat_edge():
    mat = block((100, 400), (-150, 146), (10, 10))
    edge = block((100, 400), (154, 178), (17, 17))
    parts, ids = sp.classify(np.vstack([TABLE, mat, edge]), 0, RACK, [], {})
    assert np.all(ids[-len(edge):] == ids[-1])
    assert parts[ids[-1] - 1]["kind"] == "mat"


def test_rack_seam():
    seam = block((80, 320), (-393, -393), (200, 216))
    parts, ids = sp.classify(np.vstack([BOARD, seam]), 0, RACK, [], {})
    obj = parts[ids[-1] - 1]
    assert obj["kind"] == "object" and not obj["sure"]


def test_short_tool_under_hook():
    plate = block((184, 216), (-393, -393), (440, 464))
    rod = block((200, 200), (-384, -360), (450, 450))
    for bottom in (370, 368):
        tool = block((192, 208), (-393, -393), (bottom, 450))
        parts, ids = sp.classify(np.vstack([BOARD, plate, rod, tool]), 0, RACK, [HOOK], {})
        obj = parts[ids[-len(tool)] - 1]
        assert obj["kind"] == "object" and not obj["sure"]
        assert obj["points"] >= 20
        assert obj["id"] not in ids[:-len(tool)]


def test_3D_화면의_그리기_명령은_그대로(tmp_path):
    """선 자료를 넣을 때 g.LINES까지 바뀌어 화면이 그려지지 않았다."""
    cloud_view.save_ply(tmp_path / "cloud.ply", TABLE[:5].astype(float), np.zeros((5, 3), np.uint8))
    (tmp_path / "scene.json").write_text(json.dumps(dict(bench=dict(height=12.0), objects=[])))
    page = open(cloud_view.convert(tmp_path)).read()
    assert "drawArrays(g.LINES,0," in page and "L=[[" in page
