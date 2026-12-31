"""공구 치수를 어느 파일에서 읽는지"""
import json
import shutil
from pathlib import Path

import pytest

from gt_control.rack import hang, hook_find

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


@pytest.mark.parametrize("file", [SCENE / "hooks.json", Path(__file__).parent / "scene/hooks.json"])
def test_후크_파일을_모양대로_씀(file):
    assert hook_find.dumps(json.loads(file.read_text())) == file.read_text()


def test_등록한_공구는_더하고_지운_공구는_뺀다(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "red_saw.json").write_text(json.dumps({"id": "red_saw", "ko": "빨간 톱", "hang": {"way": "hole", "hole": 10.0}}))
    (tools / "monkey_wrench_blue.json").write_text(json.dumps({"id": "monkey_wrench_blue", "removed": True}))
    monkeypatch.setenv("GT_DATA_DIR", str(tmp_path))
    _, sizes = hang.load(str(SCENE))
    assert sizes["red_saw"]["hole"] == 10.0 and "monkey_wrench_blue" not in sizes and "monkey_wrench" in sizes
