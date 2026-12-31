import json

from gt_voice.tools import BUILT_IN, registered, removed


def put(folder, name, item):
    (folder / f"{name}.json").write_text(json.dumps(item, ensure_ascii=False))


def test_걸기_치수가_있는_공구만_등록된_것으로_본다(tmp_path):
    put(tmp_path, "wrench_02", {"id": "wrench_02", "kind": "wrench", "length_mm": 206})      # 옛 tool_known 파일
    put(tmp_path, "red_saw", {"id": "red_saw", "ko": "빨간 톱", "hang": {"way": "hole"}})
    put(tmp_path, "monkey_wrench_blue", {"id": "monkey_wrench_blue", "removed": True})
    (tmp_path / "broken.json").write_text("{")
    assert list(registered(str(tmp_path))) == ["red_saw"]
    assert removed(str(tmp_path)) == {"monkey_wrench_blue"}


def test_폴더가_없으면_빈_것(tmp_path):
    assert registered(str(tmp_path / "none")) == {} and removed(str(tmp_path / "none")) == set()


def test_원래_공구_목록은_그대로():
    assert BUILT_IN["monkey_wrench_blue"] == "파란 몽키" and len(BUILT_IN) == 12
