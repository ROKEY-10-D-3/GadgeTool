import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from gt_voice import tool_repo, tools
from gt_voice.tools import BUILT_IN, known, registered, removed


def put(folder, name, item):
    (folder / f"{name}.json").write_text(json.dumps(item, ensure_ascii=False))


def test_한국어_이름이_있는_공구만_등록된_것으로_본다(tmp_path):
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


class Docs:
    """MongoDB 흉내. docs가 None이면 닿지 않는다"""

    def __init__(self, docs=None):
        self.docs, self.asked = docs, 0

    def __getitem__(self, name):
        return self

    def find(self):
        self.asked += 1
        if self.docs is None:
            raise RuntimeError("Mongo 꺼짐")
        return [dict(d) for d in self.docs]


RED = {"id": "red_saw", "ko": "빨간 톱", "hang": {"way": "hole"}}


@pytest.fixture
def mongo(tmp_path, monkeypatch):
    fake = Docs([{"_id": "red_saw", **RED}, {"_id": "monkey_wrench_blue", "id": "monkey_wrench_blue", "removed": True}])
    monkeypatch.setenv("GT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GT_MONGO_URI", "mongodb://fake")
    monkeypatch.setattr(tool_repo, "database", lambda: fake)
    monkeypatch.setattr(tool_repo, "_kept", {})
    yield fake
    monkeypatch.undo()
    tools.refresh()


def test_Mongo_문서를_읽고_사본을_남긴다(mongo, tmp_path):
    assert known() == ({"monkey_wrench_blue"}, {"red_saw": RED})
    assert json.loads((tmp_path / "tools" / "red_saw.json").read_text()) == RED
    assert not list((tmp_path / "tools").glob("*.new"))


def test_여러_번_불러도_Mongo는_한_번만_읽는다(mongo):
    for _ in range(5):
        known()
    assert mongo.asked == 1
    tool_repo.refresh()
    assert mongo.asked == 2


def test_Mongo가_꺼지면_사본을_읽고_잠시_다시_찾지_않는다(mongo, monkeypatch):
    before = tool_repo.snapshot()
    mongo.docs = None
    monkeypatch.setattr(tool_repo, "_kept", {})             # 프로그램을 다시 켠 셈
    now = tool_repo.snapshot()
    assert now.items == before.items and now.source == "copy" and now.version == before.version
    asked = mongo.asked
    tool_repo.refresh()
    assert mongo.asked == asked                              # 꺼져 있는 동안 명령마다 기다리지 않는다
    tool_repo.refresh(force=True)
    assert mongo.asked == asked + 1


def test_없어진_문서는_사본도_지운다(mongo, tmp_path):
    known()
    mongo.docs = mongo.docs[:1]
    put(tmp_path / "tools", "wrench_02", {"id": "wrench_02", "kind": "wrench"})      # tool_balance가 쓴 파일은 건드리지 않는다
    tool_repo.refresh()
    assert sorted(p.name for p in (tmp_path / "tools").iterdir()) == ["red_saw.json", "wrench_02.json"]


def test_빈_Mongo가_사본을_지우지_않는다(mongo, tmp_path):
    known()
    mongo.docs = []
    tool_repo.refresh()
    assert (tmp_path / "tools" / "red_saw.json").exists()


def test_다시_읽으면_이름과_별명표가_함께_바뀐다(mongo):
    from gt_voice import advice, command
    assert "red_saw" not in tools.NAMES and "monkey_wrench_blue" in command.ALIASES
    names = tools.NAMES
    assert tools.refresh() and not tools.refresh()
    assert names["red_saw"] == "빨간 톱" and advice.LABELS["red_saw"] == "빨간 톱" and "빨간톱" in advice.NAMES
    assert "monkey_wrench_blue" not in names and "monkey_wrench_blue" not in command.ALIASES
    assert "monkey_wrench_blue" not in advice.VARIANTS["몽키"]


def test_등록한_색으로도_부른다(mongo):
    from gt_voice import command
    group = {"몽키": {"monkey_wrench", "monkey_red"}, "몽키스패너": {"monkey_wrench", "monkey_red"}, "스패너": {"wrench"}, "빨간몽키": {"monkey_red"}}
    mongo.docs = [{"_id": "monkey_red", "id": "monkey_red", "ko": "빨간 몽키", "kind": "monkey_wrench"}]
    tools.refresh()
    assert command.by_color("빨간 거", ["monkey_wrench", "monkey_red"]) == ""
    mongo.docs[0]["look"] = {"color": "red"}                 # 이름은 그대로이고 색만 고쳤다
    tools.refresh()
    assert command.by_color("빨간 거", ["monkey_wrench", "monkey_red"]) == "monkey_red"
    names = command.with_labels(group)
    for text in ("빨간색 몽키 줘", "빨간 몽키스패너 줘", "빨간 몽키 줘"):
        assert command.parse(text, names)[:2] == ("deliver", "monkey_red"), text
    assert not command.parse("몽키 줘", names).action and "빨간 몽키" in command.parse("몽키 줘", names).ask


def test_로봇이_가리는_색은_모두_말로도_부를_수_있다():
    from gt_voice import command
    text = (Path(__file__).resolve().parents[2] / "gt_control/gt_control/common/photo_eyes.py").read_text()
    hues = re.search(r"^HUES = (\{.*?\})", text, re.M).group(1)
    assert set(re.findall(r'"(\w+)":', hues)) <= set(command.SPOKEN)
    text = (Path(__file__).resolve().parents[2] / "gt_vision/gt_vision/tool_name.py").read_text()      # 추천 이름에 쓰는 색
    assert set(re.findall(r"(\w+)=", re.search(r"^COLORS = dict\((.*)\)", text, re.M).group(1))) == set(command.SPOKEN)


def test_색마다_서로_다른_말이다():
    from gt_voice import command
    for color, (words, _) in command.SPOKEN.items():
        for word in words:
            assert [c for c, (_, heard) in command.SPOKEN.items() if re.match(heard, word)] == [color], word


def test_등록한_공구를_판단_모델과_미리_만든_대답에도_알린다(mongo):
    from gt_voice import agent, say
    mongo.docs = [{"_id": "monkey_red", "id": "monkey_red", "ko": "빨간 몽키", "kind": "monkey_wrench"}]
    tools.refresh()
    assert agent.alike() == "검은 몽키, 파란 몽키, 빨간 몽키 말고는 " and "빨간 몽키를 건넸어요." in say.common()
    mongo.docs = [{"_id": "monkey_wrench_blue", "id": "monkey_wrench_blue", "removed": True}]
    tools.refresh()
    assert agent.alike() == ""


@pytest.mark.parametrize("env, want", [
    ({"GT_MONGO_URI": "mongodb://a:1"}, "mongodb://a:1"),
    ({"GT_MONGO_URI": "", "NEO4J_HTTP_URL": "http://192.168.1.32:7474"}, "mongodb://192.168.1.32:27017"),
    ({"GT_MONGO_URI": "", "NEO4J_HTTP_URL": ""}, "mongodb://localhost:27017")])
def test_주소는_Neo4j와_같은_PC로_정한다(env, want, monkeypatch):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert tool_repo.address() == want


def test_주소의_비밀번호는_보이지_않는다(monkeypatch):
    monkeypatch.setenv("GT_MONGO_URI", "mongodb://me:secret@a:1/x")
    assert tool_repo.shown_address() == "mongodb://a:1/x"
