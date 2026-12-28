import json

import numpy as np

from gt_ui import hooks, shell, space3d


def test_workshop():
    scene = json.loads((hooks.FOLDER / "scene.json").read_text())
    saved = space3d.read_ply(space3d.MAP)
    data = np.frombuffer(space3d.workshop(scene, saved), shell.CORNER)
    assert not data["part"].any()
    p = data["p"] * 1000
    board, dots, table = p[:36], p[36:-6], p[-6:]
    rack = scene["rack"]
    n = np.array(rack["normal"])
    depth = (board - rack["point"]) @ n
    assert np.isclose(depth.max(), 0, atol=.001) and depth.min() < 0
    assert np.isclose(np.ptp(board[:, 0]), rack["high"][0] - rack["low"][0], atol=1)
    assert np.isclose(board[:, 2].max(), rack["high"][2], atol=.001)
    centers = np.array([h["xyz"] for h in scene["holes"]["list"]])
    circles = dots.reshape(400, -1, 3, 3)
    assert np.allclose(circles[:, :, 0], centers[:, None], atol=.11)
    assert np.allclose(np.linalg.norm(circles[:, :, 1] - circles[:, :, 0], axis=2), space3d.HOLE, atol=.001)
    assert np.allclose(table[:, 2], scene["table_setting"])
    points = np.frombuffer(saved, space3d.ROW)["p"] * 1000
    near = points[np.isclose(points[:, 2], scene["bench"]["height"])]
    assert np.allclose(np.ptp(table[:, :2], axis=0), np.ptp(near[:, :2], axis=0))


def test_reload(tmp_path, monkeypatch):
    scene = json.loads((hooks.FOLDER / "scene.json").read_text())
    holes = {(h["row"], h["col"]): np.array(h["xyz"]) for h in scene["holes"]["list"]}
    (tmp_path / "scene.json").write_text(json.dumps(scene))
    monkeypatch.setattr(hooks, "FOLDER", tmp_path)
    space = space3d.Space3D(None)
    for row, kind in [(2, "bent"), (11, "straight")]:
        item = {"type": kind, "row": row, "cols": [3, 4]}
        (tmp_path / "hooks.json").write_text(json.dumps({"hooks": [item]}))
        space.load_hooks()
        p = np.frombuffer(space.hooks, shell.CORNER)["p"] * 1000
        base = (holes[row, 3] + holes[row, 4]) / 2
        assert np.min(np.linalg.norm(p - base, axis=1)) < .001
        assert np.min(np.linalg.norm(p - space.found[0].tip, axis=1)) < .001
        assert np.max(np.abs(p[:, 2] - base[2])) < hooks.REACH


def test_sources():
    text = space3d.sources("remote", True, True, .3, .8)
    assert "깔끔하게" in text["clean"] and "저장해 둔" in text["scan"]
    assert text["live"] == "실시간 · 0.3초 전"
    assert "지도만" in space3d.sources("remote", True, True, None, .7)["live"]
    assert "카메라만" in space3d.sources("remote", True, True, .1, None)["live"]
    assert "cloud_share" in space3d.sources("remote", True, True, None, None)["live"]
    assert "연습용" in space3d.sources("fake", True, True, None, None)["live"]
