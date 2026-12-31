import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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


def test_꽂이를_실제_자리에_그림(tmp_path, monkeypatch):
    folder = Path(__file__).resolve().parents[3] / "docs/scene"
    slots, table = space3d.holder_plan.load(folder)[0], 11.6
    p = np.frombuffer(space3d.cup(slots, table), shell.CORNER)["p"].reshape(-1, 3) * 1000
    for s in slots.values():
        assert (p.min(0)[:2] < s.center[:2] - np.array(s.inner) / 2).all() and (p.max(0)[:2] > s.center[:2] + np.array(s.inner) / 2).all()
        inside = (np.abs(p[:, :2] - s.center[:2]) < np.array(s.inner) / 2 - 1).all(1)
        assert not inside.any()                               # 칸은 비어 있어야 한다
    assert np.isclose(p[:, 2].min(), table, atol=.01) and np.isclose(p[:, 2].max(), max(s.center[2] for s in slots.values()), atol=.01)

    saved = space3d.read_ply(folder / "cloud.ply")            # 꽂이까지 찍힌 맵
    assert space3d.scanned(slots, table, saved)
    points = np.frombuffer(saved, space3d.ROW)
    assert not space3d.scanned(slots, table, points[points["p"][:, 0] > .335].tobytes())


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


def test_read_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(space3d.settings, "DATA_DIR", str(tmp_path))
    assert space3d.latest_parts() is None
    folder = tmp_path / "scene_1228_180607"
    folder.mkdir()
    file = folder / "parts.npz"
    np.savez_compressed(file, points=np.arange(18, dtype=np.float32).reshape(6, 3),
                        part=np.array([2, 1, 0, 1, 1, 1], np.uint16))
    assert space3d.latest_parts() is None
    item = dict(id=1, kind="table", name="", low=[0, 0, 1], high=[10, 20, 31],
                points=4, why="수평면", sure=True)
    parts = [item, dict(item, id=2, kind="unknown", points=1, sure=False),
             dict(item, id=3, kind="hook", name="후크 1", points=0, sure=False)]
    info = dict(source=folder.name, at=1798448767.0, scene="scene.json", parts=parts)
    file.with_suffix(".json").write_text(json.dumps(info))
    old = tmp_path / "scene_1228_183000"
    old.mkdir()
    (old / "parts.json").write_text("{}")
    (old / "parts.npz").touch()
    os.utime(old / "parts.npz", (1, 1))
    (tmp_path / "scene_1228_190000").mkdir()
    assert space3d.latest_parts() == file
    about, data = space3d.read_parts(file)
    assert "2026" in about["at"]
    groups = about["groups"]
    assert len({g["color"] for g in groups.values()}) == 7
    assert groups["hook"]["parts"][0]["count"] == 0
    assert groups["object"]["parts"] == [dict(start=4, count=1, name="", size=[10, 20, 30], why="수평면", sure=False)]
    rows = np.frombuffer(data, space3d.ROW)
    assert np.allclose(rows["p"][:, 0], [.003, .009, .012, .015, 0])
    assert rows["c"][-1, :3][::-1].tobytes().hex() == groups["object"]["color"][1:]
    monkeypatch.setattr(space3d, "MOST", 4)
    about, data = space3d.read_parts(file)
    assert len(data) <= 4 * 16 and about["groups"]["object"]["parts"][0]["count"] == 1


def scan(folder, at):
    folder.mkdir()
    file = folder / "parts.npz"
    item = dict(kind="object", low=[0] * 3, high=[1] * 3, points=1, why="", sure=True)
    parts = [dict(item, id=1, name="작업장 밖"), dict(item, id=2, name="안")]
    file.with_suffix(".json").write_text(json.dumps(dict(source=folder.name, at=at, parts=parts)))
    np.savez(file, points=np.array([[999, 0, 0], [at, 0, 0]], np.float32), part=np.array([1, 2], np.uint16))
    return file


def test_latest_parts(tmp_path, monkeypatch):
    monkeypatch.setattr(space3d.settings, "DATA_DIR", tmp_path)
    latest = scan(tmp_path / "scene_a", 200)
    os.utime(latest, (1, 1))
    scan(tmp_path / "scene_b", 100)
    scan(tmp_path / "scene_c", 300).write_bytes(b"broken")
    scan(tmp_path / "scene_d", 400).with_suffix(".json").write_text("{")
    assert space3d.latest_parts() == latest
    about, data = space3d.read_parts(latest)
    assert np.allclose(np.frombuffer(data, space3d.ROW)["p"], [[.2, 0, 0]])
    assert len(data) == 16
    parts = about["groups"]["object"]["parts"]
    assert len(parts) == 1 and parts[0]["name"] == "안" and parts[0]["start"] == 0


def test_new_scan(tmp_path, monkeypatch):
    from fastapi import WebSocketDisconnect
    from gt_ui import server

    async def directly(work, *args):
        return work(*args)

    monkeypatch.setattr(asyncio, "to_thread", directly)

    monkeypatch.setattr(space3d.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(shell, "skin", Mock())
    load = Mock(wraps=np.load)
    monkeypatch.setattr(np, "load", load)
    desk = Mock(table=0)
    desk.link.lookers = 0
    desk.space.parts.return_value = ([], {"live": False})
    endpoint = next(r.endpoint for r in server.make_app(desk).routes if r.path == "/ws/space")

    async def work():
        messages = asyncio.Queue()
        scans = iter([0, 100, 200])

        async def receive():
            at = next(scans)
            if not at:
                about = json.loads(await messages.get())
                assert not about["classified"] and about["folder"] == str(tmp_path)
                scan(tmp_path / "scene_a", 100)
                assert json.loads(await messages.get())["classified"]
                return "parts"
            assert json.loads(await messages.get())["split"]["groups"]
            data = await messages.get()
            x = np.frombuffer(data, space3d.ROW, offset=4)["p"][0, 0]
            assert np.isclose(x, at / 1000)
            if at == 100:
                scan(tmp_path / "scene_b", 200)
                return "parts"
            raise WebSocketDisconnect()

        await endpoint(SimpleNamespace(headers={}, accept=AsyncMock(), receive_text=receive,
                                       send_text=messages.put, send_bytes=messages.put))

    asyncio.run(asyncio.wait_for(work(), 5))
    assert load.call_count == 2


def test_broken_parts(tmp_path):
    file = tmp_path / "parts.npz"
    meta = file.with_suffix(".json")
    file.write_bytes(b"PK\x03\x04")
    for text in ("{", "{}"):
        meta.write_text(text)
        about, data = space3d.read_parts(file)
        assert about["error"] and not data
    np.savez(file, points=np.zeros((1, 3), np.float32), part=np.array([2], np.uint16))
    meta.write_text(json.dumps(dict(source=tmp_path.name, at="12:00", parts=[{}])))
    assert space3d.read_parts(file)[0]["error"]


def test_hide_parts():
    subprocess.run(["node", "--experimental-default-type=module", "-e", """
        import assert from "node:assert/strict";
        import { visible, pick } from "./view.js";
        const groups = { hook: { parts: [{start: 0, count: 1}] }, object: { parts: [{start: 1, count: 1}] } };
        const points = [0,0,1,0, 0,0,2,0];
        const m = [1,0,0,0, 0,1,0,0, 0,0,0,1, 0,0,0,0];
        const tap = () => pick(visible(groups), points, m, 320, 200, 160, 100);
        assert.equal(tap().start, 0);
        // 뒤쪽 점의 중심을 눌러도 앞쪽 점의 반지름 안이다.
        points[0] = .003;
        assert.equal(pick(visible(groups).reverse(), points, m, 1000, 1000, 500, 500).start, 0);
        groups.hook.off = true;
        assert.equal(tap().start, 1);
        groups.object.off = true;
        assert.equal(tap(), undefined);
        groups.hook.off = false;
        assert.equal(tap().start, 0);
    """], cwd=Path(__file__).resolve().parents[1] / "static", check=True)
def test_물건만_남김(monkeypatch):
    folder = hooks.FOLDER
    space = space3d.Space3D(SimpleNamespace(link=Mock(), mode="remote"))
    space.load()
    spots = {(h.row, *h.cols) for h in space.found}
    saved = space3d.read_ply(space3d.MAP)
    marked, left = space.mark("map", saved, spots)
    assert left < 50 and len(marked) == len(saved)                  # 빈 작업장에는 물건이 없다
    assert space.mark("map", saved, spots)[0] is marked             # 같은 점은 다시 셈하지 않는다

    def dots(center, size=8, n=5):
        grid = np.stack(np.meshgrid(*[np.linspace(-size, size, n)] * 3), -1).reshape(-1, 3)
        row = np.zeros(len(grid), space3d.ROW)
        row["p"] = (grid + center) / 1000
        return row.tobytes()

    def seen(center, spots=spots):
        return space.mark("live", dots(center), spots)[1]

    table = json.loads((folder / "scene.json").read_text())["bench"]["height"]
    hook, slot = space.found[0], space3d.holder_plan.load(folder)[0][1]
    middle = hook.base + hook.out * 25
    assert seen([500, 0, table + 40]) == 125                        # 책상 위 물건
    assert seen([500, 0, table - 2]) == 0 and seen([500, 900, 100]) == 0
    assert seen(middle) < 10 and seen(middle, set()) == 125         # 등록한 후크만 뺀다
    assert seen(slot.center - [0, 0, 30]) == 0 and seen(slot.center + [0, 0, 60]) == 125      # 꽂힌 공구는 보인다

    rows = np.frombuffer(saved, space3d.ROW).copy()                 # 기울어 찍힌 책상도 책상이다
    rows["p"][:, 2] += (rows["p"][:, 0] - .4) * .02
    assert space.mark("map", rows.tobytes(), spots)[1] < 50


