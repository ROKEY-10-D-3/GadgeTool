"""말로 시켜 드라이버와 쇠줄을 꽂이에 꽂고 뽑는 것을 가짜 로봇으로 돌려 본다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import json
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "gt_control/test"))
from test_holder_put import SimPut  # noqa: E402
from test_holder_take import SLOTS, SimTake  # noqa: E402
from test_scene_scan import TABLE, render  # noqa: E402

from gt_control.holder import holder_plan, holder_take  # noqa: E402
from gt_control.pick import tool_give  # noqa: E402
from gt_control.common.robot import Stop  # noqa: E402
from gt_control.common.tool_shoot import HOME  # noqa: E402
from gt_task import give_task, stand, tidy  # noqa: E402


def voiced(move):
    """GiveTask와 Tidying이 연결하는 것들"""
    move.said = []
    move.cancel, move.confirm, move.quiet, move.told = threading.Event(), True, True, True
    move.tell = lambda kind, text: move.said.append((kind, text))
    move.check_cancel = lambda: stand.NoEnter.check_cancel(move) if move.cancel.is_set() else None
    return move


class Putting(stand.VoicePut, SimPut):
    pass


class Pulling(stand.VoicePull, SimTake):
    pass


@pytest.fixture(autouse=True)
def quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(holder_take.settings, "DATA_DIR", str(tmp_path))


def test_말로_꽂을_때는_묻지_않고_꽂음():
    f = voiced(Putting("screwdriver", 0.0, answers=()))
    assert f.run(["screwdriver"]) is True
    assert len(f.drops) == 1 and not f.engaged and np.allclose(f.q, HOME, atol=0.1)


def test_넣다가_걸리면_잠기게_남김():
    f = voiced(Putting("screwdriver", 0.0, answers=()))
    f.push_at = 3
    with pytest.raises(Stop, match="넣다가"):
        f.run(["screwdriver"])
    assert f.engaged and not f.drops


def test_공구가_없으면_잠기지_않음():
    f = voiced(Putting("screwdriver", 0.0, answers=(), seen="hammer"))
    with pytest.raises(Stop, match="찾지 못했습니다"):
        f.run(["screwdriver"])
    assert not f.engaged


def test_말로_뽑아_건넨_뒤에는_사람_앞에서_움직이지_않음(monkeypatch):
    f, at = voiced(Pulling("file", answers=())), []

    def pull(rig, newton):
        rig.check_held()
        assert rig.engaged                                   # 아직 쥐고 있다
        at.append(rig.q.copy())
    monkeypatch.setattr(tool_give, "wait_pull", pull)
    assert f.run("file") is True
    assert f.gave and not f.engaged and np.allclose(f.q, at[0])


def test_못_잡으면_잠기지_않고_돌아옴():
    f = voiced(Pulling("file", answers=()))
    f.pinch = lambda: 99.0
    with pytest.raises(Stop, match="잡지 못했습니다"):
        f.run("file")
    assert not f.engaged and not f.gave and np.abs(f.q - HOME).max() < 0.1


def folder(tmp_path, f):
    """정리를 시작할 때 찍는 책상 사진 두 장(깊이)과 걸이판"""
    views = []
    for k, q in enumerate([*tidy.DESK, HOME]):
        T = f.camera(np.array(q, float))
        cv2.imwrite(str(tmp_path / f"v{k}_depth.png"), render(T, f.world).astype(np.uint16))
        views.append({"name": f"v{k}", "camera": T.tolist()})
    (tmp_path / "views.json").write_text(json.dumps({"K": np.asarray(f.K).tolist(), "table": TABLE, "views": views}))
    return stand.photos(tmp_path)


@pytest.mark.parametrize("name, other, full", [("file", None, {1}), ("screwdriver", None, {2}), ("file", "screwdriver", {1, 2})])
def test_책상_사진으로_찬_칸을_앎(tmp_path, name, other, full):
    shots, _ = folder(tmp_path, SimTake(name, other=other))
    assert stand.filled(shots, SLOTS) == full


def test_꽂이에_선_것은_책상의_공구가_아님(tmp_path):
    f = SimTake("file")
    shots, table = folder(tmp_path, f)
    _, K, T = shots[0]
    low = f.real.top - f.real.up * np.linspace(5, 60, 8)[:, None]
    uv = holder_take.pixels(low, K, T)
    uv = uv[((uv > 5) & (uv < [1275, 715])).all(1)]
    assert len(uv) >= 2 and not stand.lies(np.r_[uv + [8, 0], uv[::-1] - [8, 0]], shots[0], table)
    flat = np.array([[620, 200], [700, 200], [700, 260], [620, 260]])      # 빈 책상
    assert stand.lies(flat, shots[0], table) and stand.lies(flat, None, table)


@pytest.mark.parametrize("names, full, todo, failed", [
    (["file", "screwdriver"], set(), ["screwdriver", "file"], []),
    (["file"], {2}, ["file"], []),
    (["screwdriver"], {1}, [], ["screwdriver"]),
    (["file"], {1}, [], ["file"])])
def test_꽂을_차례(names, full, todo, failed):
    got, why = stand.order(names, full)
    assert got == todo and list(why) == failed


def test_정리가_드라이버를_못_꽂으면_쇠줄도_두고_홈으로(monkeypatch, tmp_path):
    seen, homes = [], []

    class Move:
        eyes, engaged = None, False

        def __init__(self, cfg):
            pass

        def setup(self, scene):
            pass

        def run(self, jobs):
            seen.append(jobs)
            raise Stop("YOLO가 찾지 못했습니다.")

        def close(self):
            pass

    class Using:
        def __init__(self, move):
            pass

        def __enter__(self):
            pass

        def __exit__(self, *_):
            return False
    task = SimpleNamespace(check_start=lambda: None, state=SimpleNamespace(tell=lambda *_: None), using=Using, stuck="", go=True,
                           cancel=threading.Event())
    t = tidy.Tidying(task, {}, str(tmp_path), None)
    t.open_eyes, t.go_home, t.opened = lambda: None, lambda: homes.append(1), lambda kind: Move(None)
    monkeypatch.setattr(stand, "slots", lambda scene: SLOTS)
    monkeypatch.setattr(stand, "photos", lambda folder: ([], 0.0))
    done, failed = t.stand_up(["screwdriver", "file"], tmp_path)
    assert done == [] and set(failed) == {"screwdriver", "file"} and seen == [["screwdriver"]] and homes == [1]



@pytest.mark.parametrize("engaged, stop, wrote", [(False, False, ("lies", "screwdriver", "꽂이", "give_task")), (True, True, ("lost", "screwdriver", []))])
def test_꽂은_것과_꽂다_멈춘_것을_DB에_적음(monkeypatch, tmp_path, engaged, stop, wrote):
    """적지 않으면 건넬 때 적은 '작업자 손'이 꽂은 뒤에도 남는다."""
    rows = []

    def run(jobs):
        if stop:
            raise Stop("멈춤")
        return True
    move = SimpleNamespace(engaged=engaged, setup=lambda scene: None, run=run, close=lambda: None)
    task = SimpleNamespace(check_start=lambda: None, state=SimpleNamespace(tell=lambda *_: None), using=lambda move: nullcontext(), go=True,
                           stuck="잠김" if stop else "", cancel=threading.Event(), note=lambda write, what: write())
    places = SimpleNamespace(lies=lambda *a: rows.append(("lies", *a)), lost=lambda *a: rows.append(("lost", *a)))
    t = tidy.Tidying(task, {}, str(tmp_path), places)
    t.open_eyes, t.go_home, t.opened = lambda: None, lambda: None, lambda kind: move
    monkeypatch.setattr(stand, "slots", lambda scene: SLOTS)
    monkeypatch.setattr(stand, "photos", lambda folder: ([], 0.0))
    with pytest.raises(Stop) if stop else nullcontext():
        t.stand_up(["screwdriver"], tmp_path)
    assert rows == [wrote]


def test_대답():
    said = tidy.report({"hammer": [3, 4]}, {"file": "이유."}, [], ["screwdriver"])
    assert "망치 걸었어요" in said and "드라이버 꽂이에 꽂았어요" in said and "쇠줄은 못 꽂았어요: 이유." in said


@pytest.mark.parametrize("action, tool, went", [("deliver", "screwdriver", "pull"), ("deliver", "hammer", "give"), ("return", "file", "tidy")])
def test_꽂이_공구는_꽂이로_보냄(monkeypatch, action, tool, went):
    calls, told = [], []
    monkeypatch.setattr(give_task.grip, "robot_lock", lambda: threading.Lock())
    monkeypatch.setattr(give_task, "Places", lambda: SimpleNamespace(state=dict, chosen_hooks=lambda: None))
    monkeypatch.setattr(give_task.settings, "load", dict)
    monkeypatch.setattr(give_task.tidy, "Tidying", lambda *_: SimpleNamespace(run=lambda t, at: calls.append("tidy") or ({}, {}, []), stood=["file"]))
    task = give_task.GiveTask.__new__(give_task.GiveTask)
    task.cancel, task.stuck, task.check_start = threading.Event(), "", lambda: None
    task.pull, task.give = lambda *_: calls.append("pull"), lambda *_: calls.append("give")
    task.result = lambda kind, text: told.append(kind)
    task.work(action, tool)
    assert calls == [went] and told == ["완료"]


def test_꽂이가_없는_작업장(tmp_path):
    assert stand.slots(tmp_path) is None and set(stand.slots(give_task.scene_dir())) == {1, 2}
    assert holder_plan.load(give_task.scene_dir())
