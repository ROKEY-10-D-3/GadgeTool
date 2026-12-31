"""화면이 다시 켜지 않고 새 공구를 따라가는지. DB와 로봇은 쓰지 않는다."""
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gt_control.rack import hang
from gt_task.places import SCENE, Board
from gt_ui.shelf import Shelf
from gt_voice import tools
from gt_voice.tools import NAMES

RED = {"id": "red_monkey", "ko": "빨간 몽키", "kind": "monkey_wrench", "store": "hook",
       "hang": {"way": "hole", "shape": "ring", "hole": 24.0, "thick": 8.0, "grip": 90.0, "width": 17.0}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setenv("GT_DATA_DIR", str(tmp_path))
    (tmp_path / "tools").mkdir()
    tools.refresh()
    places = SimpleNamespace(board=Board(SCENE), sync=Mock(), state=Mock())
    desk = SimpleNamespace(space=Mock(), say=Mock())
    yield Shelf(desk, places), places, desk, lambda **more: (tmp_path / "tools/red_monkey.json").write_text(json.dumps({**RED, **more}))
    monkeypatch.undo()
    tools.refresh()


def test_등록한_공구가_이름과_치수에_나온다(world):
    shelf, places, desk, put = world
    before = places.board
    shelf.renew()
    assert places.board is before and not desk.space.load_hooks.called      # 바뀐 것이 없으면 그대로
    put()
    shelf.hanging = {"hammer": ["x"]}
    shelf.renew()
    assert NAMES["red_monkey"] == "빨간 몽키" and places.board.sizes["red_monkey"] == RED["hang"]
    assert places.board.choices("red_monkey") and desk.space.load_hooks.call_count == 1 and shelf.hanging == {}
    assert not places.sync.called                                          # DB의 후크를 다시 맞추지 않는다
    now = places.board
    shelf.renew()
    assert places.board is now and desk.space.load_hooks.call_count == 1


def test_MongoDB를_기다리는_동안_lock을_잡지_않는다(world, monkeypatch):
    shelf, *_ = world
    waiting, go = threading.Event(), threading.Event()
    monkeypatch.setattr(tools, "refresh", lambda: (waiting.set(), go.wait(5)))
    worker = threading.Thread(target=shelf.renew)
    worker.start()
    assert waiting.wait(5) and shelf.lock.acquire(timeout=0.5)
    shelf.lock.release()
    go.set()
    worker.join(5)


def test_후크를_저장하는_중이면_끝난_뒤에_바꾼다(world):
    shelf, places, _, put = world
    before = places.board
    put()
    shelf.pending_edit = [], {}
    shelf.renew()
    assert places.board is before
    shelf.pending_edit = None
    shelf.renew()
    assert "red_monkey" in places.board.sizes


def test_걸기_치수가_없으면_걸_공구로_치지_않는다(world):
    *_, put = world
    put(hang=None)
    assert "red_monkey" not in hang.sizes(SCENE)[0]
