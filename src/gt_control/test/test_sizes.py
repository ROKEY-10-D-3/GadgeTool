"""공구 치수를 어느 파일에서 읽는지"""
import json
import shutil
from pathlib import Path

import pytest

from gt_control import board_cycle, hang, hook_find

SCENE = Path(__file__).resolve().parents[3] / "docs/scene"


def test_배치가_달라도_치수는_하나():
    tools = json.loads((SCENE / "tools.json").read_text())
    assert hang.load(SCENE)[1] == hang.load(SCENE / "layout1")[1] == tools and tools["hammer"]["width"] == 16
    assert hang.sizes(SCENE / "layout1")[1] == str(SCENE / "tools.json")


def test_읽는_차례(tmp_path):
    folder = tmp_path / "layout"
    folder.mkdir()
    assert hang.sizes(folder) == ({}, None)
    for path, data in [(tmp_path / "tools.json", {"a": 1}), (folder / "hooks.json", {"hooks": [], "tools": {}}), (folder / "tools.json", {"c": 1})]:
        path.write_text(json.dumps(data))
        assert hang.sizes(folder) == (data.get("tools", data), str(path))


def test_치수가_없으면_이유를_알려_줌(tmp_path):
    for name in ("scene.json", "hooks.json"):
        shutil.copy(SCENE / name, tmp_path)
    with pytest.raises(FileNotFoundError, match="tools.json"):
        hang.load(tmp_path)
    shutil.copy(SCENE / "tools.json", tmp_path)
    board = board_cycle.Board(tmp_path)
    (tmp_path / "tools.json").write_text("{}")
    with pytest.raises(board_cycle.Stop):
        board.verify()


@pytest.mark.parametrize("file", [SCENE / "hooks.json", Path(__file__).parent / "scene/hooks.json"])
def test_후크_파일을_모양대로_씀(file):
    assert hook_find.dumps(json.loads(file.read_text())) == file.read_text()
