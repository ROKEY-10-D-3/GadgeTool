import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from gt_task import hook_update as update, places


def hook(row, col, kind="bent"):
    return {"row": row, "cols": [col, col + 1], "type": kind}


OLD = hook(2, 3, "straight")
NEW = hook(6, 7, "unknown")
WARNING = "로봇이 이 후크를 몰라 부딪힐 수 있다"


@pytest.fixture
def scene(tmp_path, monkeypatch):
    path = tmp_path / "hooks.json"
    path.write_text('{\n "hooks": [\n  ' + json.dumps(OLD) + '\n ],\n "tools": {"망치":  7.00}\n}\n')
    monkeypatch.setattr(update, "HOOKS", path)
    db = Mock()
    monkeypatch.setattr(places, "Places", db)
    return path, db


def replies(monkeypatch, *words):
    answers = iter(words)

    def read(prompt):
        answer = next(answers)
        if answer is None:
            raise EOFError
        return answer

    monkeypatch.setattr("builtins.input", read)


@pytest.mark.parametrize("row, col", [(2, 2), (2, 4), (1, 3), (3, 3)])
def test_move(row, col):
    same = hook(5, 1)
    known = [OLD, same]
    questions = update.changes([same, hook(row, col, "unknown")], known)
    assert questions == [((2, (3, 4)), (row, (col, col + 1)))]
    assert update.apply(known, [(*questions[0], "move")]) == [hook(row, col, "straight"), same]
    assert update.apply(known, [(*questions[0], "")]) == known
    assert known == [hook(2, 3, "straight"), same]


def test_add_remove():
    add, missing = update.changes([NEW], [OLD])
    assert update.apply([OLD], [(*add, "unknown"), (*missing, "hidden")]) == [OLD]
    assert update.apply([OLD], [(*add, "bent"), (*missing, "remove")]) == [hook(6, 7)]
    with pytest.raises(ValueError, match="겹치는"):
        update.apply([OLD], [(None, (2, (4, 5)), "straight")])


def test_same_scan(scene, monkeypatch):
    path, db = scene
    before = path.read_bytes()
    (path.parent / "scene.json").write_text("{}")
    cv2.imwrite(str(path.parent / "rack.png"), np.zeros((4, 4, 3), np.uint8))
    monkeypatch.setattr(update, "load", lambda scan, known: (None, {}, [dict(OLD, score=8.2)]))
    draw = Mock()
    monkeypatch.setattr(update, "picture", draw)
    replies(monkeypatch)
    assert update.main([str(path.parent), "--picture", str(path.parent / "out.png")]) == 0
    draw.assert_called_once()
    assert path.read_bytes() == before and not list(path.parent.glob("*.bak"))
    db.assert_not_called()


@pytest.mark.parametrize("words", [("",), ("아니요",), ("예", "모름"), ("예", "2", "아니요"),
                                   ("예", "1", ""), ("예", "1", "q"), (None,)])
def test_not_saved(scene, monkeypatch, capsys, words):
    path, db = scene
    before = path.read_bytes()
    replies(monkeypatch, *words)
    try:
        update.review([OLD, NEW], [OLD])
    except (KeyboardInterrupt, EOFError):
        assert words[-1] in ("q", None)
    assert WARNING in capsys.readouterr().out
    assert path.read_bytes() == before and list(path.parent.iterdir()) == [path]
    db.assert_not_called()


@pytest.mark.parametrize("sync", ["예", "아니요"])
def test_save_and_sync(scene, monkeypatch, capsys, sync):
    path, db = scene
    before = path.read_text()
    replies(monkeypatch, "예", "2", "공구에 가림", "예", sync)
    update.review([NEW], [OLD])
    backup, = path.parent.glob("hooks.json.*.bak")
    assert backup.read_text() == before
    assert path.read_text() == before.replace("\n ]", ',\n  ' + json.dumps(hook(6, 7, "straight")) + "\n ]")
    out = capsys.readouterr().out
    assert "바꾸기 전" in out and "바꾼 뒤" in out and "화면 서버" in out and WARNING not in out
    if sync == "예":
        db.return_value.sync.assert_called_once_with()
    else:
        db.assert_not_called()


def test_not_moved(scene, monkeypatch):
    path, db = scene
    replies(monkeypatch, "아니요", "뺌", "예", "1", "예", "아니요")
    update.review([hook(2, 4, "unknown")], [OLD])
    assert json.loads(path.read_text())["hooks"] == [hook(2, 4)]
    db.assert_not_called()


def test_sync_error(scene, monkeypatch, capsys):
    path, db = scene
    db.return_value.sync.side_effect = places.PlaceError("연결 실패")
    replies(monkeypatch, "뺌", "예", "예")
    assert update.review([], [OLD]) == 1
    assert json.loads(path.read_text())["hooks"] == []
    assert "연결 실패" in capsys.readouterr().out


def test_interrupted_save(scene, monkeypatch):
    path, _ = scene
    before = path.read_bytes()

    def fail(tmp, target):
        assert tmp.parent == target.parent
        assert json.loads(tmp.read_bytes())["hooks"] == []
        raise OSError

    monkeypatch.setattr(Path, "replace", fail)
    with pytest.raises(OSError):
        update.save(path, [])
    assert path.read_bytes() == before
    backup, = path.parent.glob("*.bak")
    assert backup.read_bytes() == before and len(list(path.parent.iterdir())) == 2


def test_partial_update(scene, monkeypatch, capsys):
    path, db = scene
    answers = iter(["예", "모름", "뺌", "예", "아니요"])

    def read(prompt):
        if "저장할까요" in prompt:
            assert WARNING in capsys.readouterr().out
        return next(answers)

    monkeypatch.setattr("builtins.input", read)
    update.review([NEW], [OLD])
    assert json.loads(path.read_bytes())["hooks"] == []
    db.assert_not_called()


def test_changed_during_review(scene, monkeypatch):
    path, db = scene
    replies(monkeypatch, "뺌", "예")
    other = json.dumps({"hooks": [OLD, hook(1, 9)]})
    path.write_text(other)
    with pytest.raises(ValueError, match="다시 비교"):
        update.review([], [OLD])
    assert path.read_text() == other
    db.assert_not_called()


def test_move_from_screen():
    pair, = update.changes([hook(3, 3, "unknown")], [OLD])
    answers = json.loads(json.dumps([[*pair, "move"]]))
    assert update.apply([OLD], answers) == [hook(3, 3, "straight")]


@pytest.mark.parametrize("bad", [
    {"row": -1}, {"row": 20}, {"row": True}, {"cols": [0, False]}, {"cols": [1, 3]},
    {"cols": [19, 20]}, {"cols": [1]}, {"kind": "unknown"}, {"kind": None}, {"id": "없는 후크"},
])
def test_wrong_hook(bad):
    item = dict(id=None, row=1, cols=[0, 1], kind="bent")
    with pytest.raises(places.PlaceError):
        update.plan(places.Board(), {"hooks": []}, [{**item, **bad}])


def test_limits():
    board = places.Board()
    item = dict(id=None, row=1, cols=[0, 1], kind="bent")
    with pytest.raises(places.PlaceError, match="겹쳐"):
        update.plan(board, {"hooks": []}, [item, dict(item, cols=[1, 2])])
    with pytest.raises(places.PlaceError, match="99"):
        update.plan(board, {"hooks": []}, [item] * 100)


def test_치수가_따로_있는_파일도_저장(tmp_path):
    path = tmp_path / "hooks.json"
    path.write_text(json.dumps({"hooks": [OLD]}))
    assert update.save(path, [hook(6, 7)]) and json.loads(path.read_text()) == {"hooks": [hook(6, 7)]}


def test_웹에서_저장한_목록을_따라_파일을_맞춤(tmp_path):
    from types import SimpleNamespace
    path = tmp_path / "hooks.json"
    old = [{"row": 2, "cols": [8, 9], "type": "bent", "nudge": [1, 0]}, {"row": 2, "cols": [13, 14], "type": "bent"}]
    path.write_text(json.dumps({"hooks": old}))
    db = SimpleNamespace(chosen_hooks=lambda: None)
    assert not update.follow(db, tmp_path) and json.loads(path.read_text())["hooks"] == old      # 저장한 적이 없으면 그대로
    want = [{"row": 2, "cols": [8, 9], "type": "bent"}, {"row": 2, "cols": [12, 13], "type": "bent"}]
    db.chosen_hooks = lambda: want
    assert update.follow(db, tmp_path)
    assert json.loads(path.read_text())["hooks"] == [old[0], want[1]]                            # 맞춘 값은 남는다
    assert not update.follow(db, tmp_path)
