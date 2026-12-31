import json
import os
import subprocess
import sys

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


def test_파란_몽키를_지워도_켜짐(tmp_path):
    """지운 공구를 이름으로 바로 읽으면 음성과 화면이 켜지지 않는다. 이름표는 켤 때 읽으므로 새 프로그램으로 본다."""
    (tmp_path / "tools").mkdir()
    put(tmp_path / "tools", "monkey_wrench_blue", {"id": "monkey_wrench_blue", "removed": True})
    code = ("from gt_voice import advice, command, say, talk; say.common()\n"
            "assert 'monkey_wrench_blue' not in command.ALIASES and 'monkey_wrench_blue' not in advice.LABELS\n"
            "assert command.parse('몽키 줘', advice.NAMES).tool == 'monkey_wrench'")
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "GT_DATA_DIR": str(tmp_path)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
