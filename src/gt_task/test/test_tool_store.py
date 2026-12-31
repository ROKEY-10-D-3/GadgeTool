import json

import pytest

from gt_task.tool_store import NewTool, StoreError, ToolStore, check, fill

BLUE = {"way": "hole", "shape": "ring", "hole": 13.0, "thick": 8.0, "grip": 115.0, "width": 17.4,
        "down": 195.0, "foot": 55.0, "error": 1.2, "nudge": [3, -2], "feel": True}
SCENE = {"monkey_wrench": {"way": "hole", "hole": 12.0, "thick": 12.5, "grip": 76.0, "width": 26.0, "foot": 60.0, "error": 1.2},
         "long_nose": {"way": "fork", "gap": 26.0, "thick": 12.0, "grip": 45.0, "width": 13.0, "down": 80.0}}


class FakeGraph:
    """분류 몽키에 검은 몽키(monkey_wrench)만 있는 DB"""

    def __init__(self, fail=False, tools=()):
        self.sent, self.fail, self.tools = [], fail, set(tools)

    def run(self, *statements):
        self.sent.append(statements)
        text = statements[0][0]
        if "RETURN g.name, collect" in text:
            group = statements[0][1]["group"]
            return [[[group, ["monkey_wrench"]]]] if group in ("monkey_wrench", "pliers") else [[]]
        if text.startswith("MATCH (t:Tool {name: $id}) RETURN"):
            return [[[statements[0][1]["id"]]] if statements[0][1]["id"] in self.tools else []]
        if "properties(t)" in text:
            return [[[{"name": "monkey_wrench_blue", "ko": "파란 몽키"}, "monkey_wrench", ["파란몽키"], [["볼트 조이기", None, None]]]]]
        if self.fail and "MERGE (t:Tool" in text:
            raise RuntimeError("DB 꺼짐")
        return [[] for _ in statements]


def blue(**change):
    hang = {k: BLUE[k] for k in ("way", "hole", "thick", "grip", "width")}
    return NewTool(**{"id": "monkey_wrench_blue", "group": "monkey_wrench", "ko": "파란 몽키", "hang": hang,
                      "item": {"length_mm": 200, "width_mm": 30, "weight_g": 180}, "aliases": ("파란몽키",),
                      "look": {"color": "blue", "vivid": 170}, "give": "handle", **change})


def test_빠진_치수와_틀린_이름을_알려준다():
    assert check(blue()) == []
    bad = check(blue(id="Blue Monkey", hang={"way": "hole", "hole": 13.0}, give="side"))
    assert any("이름" in b for b in bad) and any("thick" in b for b in bad) and any("건넬" in b for b in bad)
    assert any("way" in b for b in check(blue(hang={"way": "hang"})))


def test_사람이_맞춘_값은_같은_방식의_공구에서_빌린다():
    hang, borrowed = fill(blue(), SCENE)
    assert hang["foot"] == 60.0 and borrowed == {"foot": "monkey_wrench", "error": "monkey_wrench"}
    assert hang["hole"] == 13.0                   # 잰 값은 그대로
    assert "down" not in hang                     # fork(롱노즈)의 값은 빌리지 않는다


def test_등록하면_공구_파일과_DB에_다_적는다(tmp_path):
    g = FakeGraph()
    record = ToolStore(g, tmp_path, clock=lambda: 100.0).save(blue(), SCENE)
    on_disk = json.loads((tmp_path / "monkey_wrench_blue.json").read_text())
    assert on_disk == record and on_disk["kind"] == "monkey_wrench" and on_disk["weight_g"] == 180
    assert on_disk["hang"]["foot"] == 60.0
    writes = g.sent[-1]
    assert "IS_A" in writes[0][0] and writes[0][1]["props"] == {"look_color": "blue", "look_vivid": 170, "give": "handle"}
    assert writes[1][1]["aliases"] == ["파란몽키"]
    assert "NEEDS" in writes[2][0]                # 같은 분류의 작업을 물려받는다
    assert not list(tmp_path.glob("*.new"))


def test_DB가_안_되면_아무것도_남기지_않는다(tmp_path):
    with pytest.raises(StoreError, match="DB"):
        ToolStore(FakeGraph(fail=True), tmp_path).save(blue(), SCENE)
    assert list(tmp_path.iterdir()) == []


def test_없는_분류와_이미_있는_이름은_막는다(tmp_path):
    with pytest.raises(StoreError, match="분류"):
        ToolStore(FakeGraph(), tmp_path).save(blue(group="drill"), SCENE)
    with pytest.raises(StoreError, match="이미"):
        ToolStore(FakeGraph(tools={"monkey_wrench_blue"}), tmp_path).save(blue(), SCENE)
    assert list(tmp_path.iterdir()) == []


def test_지우기_전에_백업한다(tmp_path):
    g = FakeGraph()
    store = ToolStore(g, tmp_path / "tools", clock=lambda: 100.0)
    store.save(blue(), SCENE)
    saved = json.loads(open(store.remove("monkey_wrench_blue", tmp_path / "backup")).read())
    assert saved["group"] == "monkey_wrench" and saved["aliases"] == ["파란몽키"] and saved["item"]["weight_g"] == 180
    assert "DETACH DELETE" in g.sent[-1][0][0]
    assert store.get("monkey_wrench_blue") is None


def test_지운_뒤_같은_이름으로_다시_등록한다(tmp_path):
    from gt_voice.tools import registered, removed
    store = ToolStore(FakeGraph(), tmp_path, clock=lambda: 100.0)
    store.save(blue(), SCENE)
    store.remove("monkey_wrench_blue", tmp_path / "backup")
    assert removed(str(tmp_path)) == {"monkey_wrench_blue"} and registered(str(tmp_path)) == {}
    store.save(blue(), SCENE)
    assert removed(str(tmp_path)) == set() and list(registered(str(tmp_path))) == ["monkey_wrench_blue"]
