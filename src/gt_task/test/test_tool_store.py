"""공구 등록, 고치기, 지우기, 되돌리기. 실제 DB 시험은 GT_TEST_NEO4J와 GT_TEST_MONGO(둘 다 버려도 되는 것)가 있을 때만 한다."""
import copy
import json
import os

import pytest

from gt_task.tools.tool_store import BUSY, NewTool, StoreError, ToolStore, check, fill
from gt_voice.tool_repo import CHANGES, DB, TOOLS, RepoError, ToolRepo, set_hang

BLUE = "monkey_wrench_blue"
SCENE = {"monkey_wrench": {"way": "hole", "hole": 12.0, "thick": 12.5, "grip": 76.0, "width": 26.0, "foot": 60.0, "error": 1.2, "nudge": [4, -2], "nudge_hook": "11행 13-14열"},
         "long_nose": {"way": "fork", "gap": 26.0, "thick": 12.0, "grip": 45.0, "width": 13.0, "down": 80.0}}
JOB = {"job": "볼트 조이기", "props": {}}
BLACK = {"props": {"name": "monkey_wrench", "ko": "검은 몽키", "kind": "monkey_wrench"}, "group": "monkey_wrench",
         "aliases": ["검은몽키", "몽키", "몽키렌치"], "needs": [JOB], "homes": ["r2c15-16"]}


class DuplicateKeyError(Exception):
    pass


class Collection:
    """pymongo 컬렉션 흉내. broken에 든 일은 실패한다. "lost"면 쓰고 나서 답만 끊긴다"""

    def __init__(self):
        self.docs, self.broken, self.lost = {}, set(), False

    def _go(self, what):
        if what in self.broken or "all" in self.broken:
            raise RuntimeError("Mongo 꺼짐")

    def find(self, want=None):
        self._go("read")
        return [copy.deepcopy(d) for d in self.docs.values() if all(d.get(k) == v for k, v in (want or {}).items())]

    def find_one(self, want):
        return next(iter(self.find(want)), None)

    def replace_one(self, want, doc, upsert=False):
        self._go("write")
        self.docs[want["_id"]] = copy.deepcopy(doc)
        if self.lost:
            self.lost = False
            raise RuntimeError("답이 끊김")

    def delete_one(self, want):
        self._go("write")
        self.docs.pop(want["_id"], None)

    def create_index(self, *a, **k):
        pass

    def insert_one(self, doc):
        self._go("write")
        if doc["state"] == "started" and self.find({"tool": doc["tool"], "state": "started"}):
            raise DuplicateKeyError("dup")
        self.docs[doc["_id"]] = copy.deepcopy(doc)

    def update_one(self, want, change):
        self._go("write")
        self.docs[want["_id"]].update(change["$set"])


class FakeGraph:
    """tools는 {이름: 상태}. fail에 남은 수만큼 쓰기가 실패한다"""

    def __init__(self):
        self.tools, self.fail = {"monkey_wrench": copy.deepcopy(BLACK)}, 0

    def run(self, *statements):
        text, values = statements[0]
        if "RETURN {props" in text:
            return [[[copy.deepcopy(self.tools[values["id"]])]] if values["id"] in self.tools else []]
        if "RETURN g.ko" in text:
            if values["group"] not in ("monkey_wrench", "saw"):
                return [[]]
            return [[["몽키스패너", [{"name": n, "ko": s["props"]["ko"], "aliases": s["aliases"], "needs": s["needs"]}
                                 for n, s in self.tools.items() if s["group"] == values["group"]]]]]
        if self.fail:
            self.fail -= 1
            raise RuntimeError("DB 꺼짐")
        if "DETACH DELETE" in text:
            self.tools.pop(values["id"], None)
        else:
            self.tools[values["id"]] = copy.deepcopy({k: values[k] for k in ("props", "group", "aliases", "needs", "homes")})
        return [[] for _ in statements]


class World:
    """가짜 DB 두 개와 그 위의 ToolStore"""

    def __init__(self):
        self.now = 1000.0
        self.db, self.graph = {TOOLS: Collection(), CHANGES: Collection()}, FakeGraph()
        self.repo = ToolRepo(self.db, self.clock)
        self.store = ToolStore(self.graph, self.repo, self.clock)

    def clock(self):
        self.now += 1
        return self.now

    @property
    def docs(self):
        return self.db[TOOLS].docs

    def both(self):
        return copy.deepcopy((self.docs, self.graph.tools))

    def states(self):
        return [c["state"] for c in self.db[CHANGES].docs.values()]


@pytest.fixture
def w():
    return World()


def blue(**change):
    return NewTool(**{"id": BLUE, "group": "monkey_wrench", "ko": "파란 몽키", "hang": {"way": "hole", "hole": 13.0, "thick": 8.0, "grip": 115.0, "width": 17.4},
                      "item": {"length_mm": 200, "weight_g": 180, "holes": ({"at_mm": 3},)}, "aliases": ("파란색 몽키",),
                      "look": {"color": "blue", "vivid": 170}, "give": "handle", **change})


# 검사와 빌리기 -----------------------------------------------------------------
def test_빠진_치수와_틀린_이름을_알려준다():
    assert check(blue()) == []
    bad = check(blue(id="Blue Monkey", hang={"way": "hole", "hole": 13.0}, give="side"))
    assert any("이름" in b for b in bad) and any("thick" in b for b in bad) and any("건넬" in b for b in bad)
    assert any("way" in b for b in check(blue(hang={"way": "hang"}))) and any("_small" in b for b in check(blue(id="wrench_small")))
    assert any("hole" in b for b in check(blue(hang={**blue().hang, "hole": float("nan")})))


def test_정리_방식마다_필요한_치수가_다르다():
    assert check(blue(store="desk", hang={})) == [] and check(blue(store="holder", hang={})) == []
    assert any("length_mm" in b for b in check(blue(store="holder", hang={}, item={})))
    assert any("way" in b for b in check(blue(hang={})))


def test_사람이_맞춘_자리는_빌리지_않는다():
    scene = {**SCENE, "monkey_wrench": {**SCENE["monkey_wrench"], "shape": "drop"}}
    hang, borrowed = fill(blue(), scene)
    assert borrowed.pop("shape") == "monkey_wrench" and hang["error"] == 1.2
    assert hang["foot"] == 60.0 and hang["hole"] == 13.0 and borrowed == {"foot": "monkey_wrench", "error": "monkey_wrench"}
    assert "nudge" not in hang and "nudge_hook" not in hang      # 있으면 로봇이 묻지 않고 끼운다
    assert "down" not in hang                                    # fork(롱노즈)의 값은 빌리지 않는다


def test_가장_비슷한_공구_하나에서만_빌린다():
    near = {**blue().hang, "hole": 13.5, "shape": "ring", "feel": True}
    hang, borrowed = fill(blue(), {**SCENE, "near": near})
    assert borrowed == {"shape": "near", "feel": "near"} and "foot" not in hang


def test_맞추지_않고_끼우는_모양이면_허용_오차를_빌리지_않는다():
    assert "error" not in fill(blue(), SCENE)[0]             # SCENE의 몽키에는 shape가 없다


# 등록 ------------------------------------------------------------------------
def test_등록하면_두_DB에_적고_분류의_부르는_말을_물려받는다(w):
    doc = w.store.save(blue(), SCENE)
    assert w.docs[BLUE] == {**doc, "_id": BLUE} and doc["holes"] == [{"at_mm": 3}] and doc["verified"] is False
    tool = w.graph.tools[BLUE]
    assert tool["aliases"] == ["몽키", "몽키렌치", "파란몽키", "파란색몽키"]      # 검은몽키는 검은 몽키만의 이름이다
    assert tool["needs"] == [JOB] and tool["props"]["look_color"] == "blue" and tool["props"]["give"] == "handle"
    assert w.states() == ["done"]


def test_없는_분류와_이미_있는_이름은_막는다(w):
    before = w.both()
    for tool, why in ((blue(group="drill"), "분류"), (blue(id="monkey_wrench"), "이미")):
        with pytest.raises(StoreError, match=why):
            w.store.save(tool, SCENE)
    assert w.both() == before and w.states() == []


# 어디서 끊겨도 -----------------------------------------------------------------
def ready(w):
    w.store.save(blue(), SCENE)
    w.graph.tools[BLUE]["homes"] = ["r11c13-14"]


WORK = {"등록": lambda s: s.save(blue(id="monkey_red", ko="빨간 몽키"), SCENE), "고침": lambda s: s.edit(BLUE, {"weight_g": 1, "ko": "푸른 몽키"}),
        "지움": lambda s: s.remove(BLUE), "되돌림": lambda s: s.undo(BLUE)}


@pytest.mark.parametrize("work", WORK.values(), ids=WORK)
@pytest.mark.parametrize("cut", ["neo4j", "mongo", "lost", "log", "read"])
def test_한쪽이_꺼지면_바꾸기_전_그대로다(w, work, cut):
    ready(w)
    before = w.both()
    tools, changes = w.db[TOOLS], w.db[CHANGES]
    if cut == "neo4j":
        w.graph.fail = 1
    elif cut == "mongo":                                     # 첫 쓰기만 실패하고 되돌릴 때는 켜져 있다
        real = tools.replace_one, tools.delete_one

        def fail(*a, **k):
            tools.replace_one, tools.delete_one = real
            raise RuntimeError("Mongo 꺼짐")
        tools.replace_one = tools.delete_one = fail
    elif cut == "lost":
        tools.lost = True
        if work is WORK["되돌림"]:
            pytest.skip("등록을 되돌리면 replace_one을 쓰지 않는다")
    elif cut == "log":
        changes.broken = {"write"}
    else:
        tools.broken = {"read"}
    with pytest.raises(StoreError):
        work(w.store)
    tools.broken = changes.broken = set()
    assert w.both() == before
    assert "started" not in w.states()


@pytest.mark.parametrize("work", WORK.values(), ids=WORK)
def test_되돌리기도_실패하면_알리고_repair가_고친다(w, work):
    ready(w)
    before = w.both()
    w.graph.fail = 9
    with pytest.raises(StoreError, match="doctor"):
        work(w.store)
    w.graph.fail = 0
    assert w.states()[-1] == "started"
    with pytest.raises(StoreError, match="끝나지 않은"):
        work(w.store)                                        # 고치기 전에는 그 위에 또 바꾸지 않는다
    assert "그대로 둠" in w.store.repair(fix=True)[0][1] and w.states()[-1] == "started"     # 다른 사람이 막 바꾸는 중일 수 있다
    w.now += BUSY
    assert len(w.store.repair()) == 1 and w.states()[-1] == "started"
    w.store.repair(fix=True)
    assert w.both() == before and w.store.repair() == []


def test_다_쓰고_끝_기록만_못_남기면_repair가_마친다(w):
    changes = w.db[CHANGES]
    real, changes.update_one = changes.update_one, lambda *a: (_ for _ in ()).throw(RuntimeError("꺼짐"))
    w.store.save(blue(), SCENE)
    assert "끝났다는 기록" in w.store.notes[0]
    changes.update_one = real
    after = w.both()
    w.graph.tools[BLUE]["props"]["hole"] = 13.0              # 그사이 sync가 치수를 적었다
    w.now += BUSY
    assert "끝난 것" in w.store.repair(fix=True)[0][1]
    assert w.docs == after[0] and w.states() == ["done"]


def test_읽은_뒤에_다른_사람이_바꾸면_덮지_않는다(w):
    ready(w)
    real = w.repo.begin

    def begin(*a):
        w.docs[BLUE]["weight_g"] = 777
        return real(*a)
    w.repo.begin = begin
    with pytest.raises(StoreError, match="그사이"):
        w.store.edit(BLUE, {"weight_g": 5})
    assert w.docs[BLUE]["weight_g"] == 777 and "started" not in w.states()


# 고치기, 지우기, 되돌리기 ---------------------------------------------------------
def test_일부만_고친다(w):
    ready(w)
    w.store.edit(BLUE, {"hang.hole": 14.0, "weight_g": None, "ko": "푸른 몽키"})
    doc, tool = w.docs[BLUE], w.graph.tools[BLUE]
    assert doc["hang"]["hole"] == 14.0 and doc["hang"]["foot"] == 60.0 and "weight_g" not in doc
    assert "푸른몽키" in tool["aliases"] and "파란몽키" not in tool["aliases"] and tool["homes"] == ["r11c13-14"]
    for bad in ({"hang.hole": -1}, {"hang.hole": "큼"}, {"kind": "saw"}, {"id": "x"}, {"ko": " "}, {"give": "옆"}, {"store": "벽"}):
        with pytest.raises(StoreError):
            w.store.edit(BLUE, bad)
    assert w.docs[BLUE] == doc


def test_지우고_되돌리면_자리까지_돌아온다(w):
    ready(w)
    before = w.both()
    w.store.remove(BLUE)
    assert w.docs[BLUE]["removed"] is True and BLUE not in w.graph.tools and w.store.get(BLUE) is None
    assert w.store.undo(BLUE) == "지움"
    assert w.both() == before


def test_여러_번_되돌리면_차례로_거슬러_간다(w):
    ready(w)
    w.store.edit(BLUE, {"weight_g": 1})
    w.store.edit(BLUE, {"weight_g": 2})
    seen = []
    for _ in range(3):
        w.store.undo(BLUE)
        seen.append(w.docs.get(BLUE, {}).get("weight_g"))
    assert seen == [1, 180, None] and BLUE not in w.graph.tools
    with pytest.raises(StoreError, match="되돌릴"):
        w.store.undo(BLUE)


def test_로봇이_맞춘_자리도_기록에_남고_되돌린다(w):
    ready(w)
    tool = copy.deepcopy(w.graph.tools)
    assert set_hang(BLUE, {"nudge": [1, 2]}, w.repo) and not set_hang("saw", {"nudge": [1, 2]}, w.repo)
    assert w.docs[BLUE]["hang"]["nudge"] == [1, 2]
    w.store.undo(BLUE)
    assert "nudge" not in w.docs[BLUE]["hang"] and w.graph.tools == tool


def test_맞춘_자리를_못_적으면_앞의_값이고_다음_변경을_막지_않는다(w):
    ready(w)
    before = w.both()
    w.db[TOOLS].lost = True
    with pytest.raises(RepoError):
        set_hang(BLUE, {"nudge": [1, 2]}, w.repo)
    assert w.both() == before and "started" not in w.states()


def test_지운_이름으로_다시_등록한다(w):
    ready(w)
    w.store.remove(BLUE)
    w.store.save(blue(), SCENE)
    assert w.store.get(BLUE)["ko"] == "파란 몽키" and "removed" not in w.docs[BLUE]


# 실제 DB ---------------------------------------------------------------------
NEO, MONGO = os.environ.get("GT_TEST_NEO4J", ""), os.environ.get("GT_TEST_MONGO", "")


@pytest.fixture
def real():
    if not NEO or not MONGO or ":7474" in NEO or ":27017" in MONGO:
        pytest.skip("GT_TEST_NEO4J, GT_TEST_MONGO 없음")
    from pathlib import Path

    from pymongo import MongoClient

    from gt_task.places import Graph
    graph, client = Graph(NEO, "none"), MongoClient(MONGO, serverSelectionTimeoutMS=2000)
    graph.run(("MATCH (n) DETACH DELETE n", {}))
    client.drop_database(DB)
    text = (Path(__file__).resolve().parents[3] / "db/tools.cypher").read_text()
    for statement in "\n".join(line.split("  //")[0] for line in text.splitlines() if not line.startswith("//")).split(";"):
        if statement.strip():
            graph.run((statement, {}))
    graph.run(("CREATE (:Hook {id: 'r2c15-16', active: true, no: 1})", {}))
    yield graph, client[DB]
    client.drop_database(DB)


def everything(graph, db):
    """기록(tool_changes)을 뺀 두 DB의 내용 전부"""
    rows, links = graph.run(("MATCH (n) RETURN labels(n), properties(n)", {}),
                            ("MATCH (a)-[r]->(b) RETURN properties(a), type(r), properties(r), properties(b)", {}))
    return sorted(map(repr, rows)), sorted(map(repr, links)), sorted(json.dumps(d, sort_keys=True) for d in db[TOOLS].find())


def test_실제_DB에서_등록_고침_지움_되돌림(real):
    graph, db = real
    store = ToolStore(graph, ToolRepo(db))
    red = blue(id="monkey_red", ko="빨간 몽키", aliases=("빨간몽키",), look={"color": "red"})
    empty = everything(graph, db)
    doc = store.save(red, SCENE)
    assert store.get("monkey_red") == doc
    facts = store.facts("monkey_red")
    assert facts["aliases"] == sorted(["몽키", "몽키렌치", "몽키스패너", "멍키", "몽끼", "빨간몽키"])
    assert facts["needs"] == store.facts("monkey_wrench")["needs"] and len(facts["needs"]) == 4
    graph.run(("MATCH (t:Tool {name: 'monkey_red'}), (h:Hook) MERGE (t)-[:HOME]->(h) MERGE (t)-[:HANGS_ON {by: 'a'}]->(h)", {}))
    was = everything(graph, db)
    store.edit("monkey_red", {"hang.hole": 15.0, "ko": "붉은 몽키"})
    store.undo("monkey_red")
    assert everything(graph, db) == was                      # 걸린 곳까지 그대로다
    store.remove("monkey_red")
    assert store.facts("monkey_red") is None
    store.undo("monkey_red")
    assert store.facts("monkey_red") == {**facts, "homes": [{"id": "r2c15-16", "props": {}}]}
    store.undo("monkey_red")
    assert everything(graph, db) == empty


def test_실제_DB에서_원래_공구를_지웠다_되살린다(real):
    graph, db = real
    store = ToolStore(graph, ToolRepo(db))
    before = everything(graph, db)[:2]
    for tool in ("hammer", "monkey_wrench", "long_nose"):    # 이름이 분류와 같은 것과 다른 것
        store.remove(tool)
        store.undo(tool)
    assert everything(graph, db)[:2] == before


def test_실제_Mongo가_두_곳의_동시_변경을_막는다(real):
    from concurrent.futures import ThreadPoolExecutor
    graph, db = real
    ToolStore(graph, ToolRepo(db)).save(blue(id="monkey_red", ko="빨간 몽키"), SCENE)

    def edit(n):
        try:
            ToolStore(graph, ToolRepo(db)).edit("monkey_red", {"weight_g": n})
            return n
        except StoreError:
            return None
    with ThreadPoolExecutor(8) as pool:
        done = [n for n in pool.map(edit, range(1, 25)) if n]
    changes = ToolRepo(db).changes("monkey_red")
    assert done and "started" not in [c["state"] for c in changes]
    assert db[TOOLS].find_one({"_id": "monkey_red"})["weight_g"] == next(c for c in changes if c["state"] == "done")["after"]["weight_g"]


def test_실제_Neo4j가_꺼지면_Mongo도_그대로다(real):
    from gt_task.places import Graph
    graph, db = real
    ToolStore(graph, ToolRepo(db)).save(blue(id="monkey_red", ko="빨간 몽키"), SCENE)
    before = everything(graph, db)

    class Cut(Graph):
        def run(self, *statements):
            if any("DELETE" in s for s, _ in statements):
                self.url = "http://127.0.0.1:1"
            return super().run(*statements)
    broken = ToolStore(Cut(NEO, "none"), ToolRepo(db))
    with pytest.raises(StoreError, match="되돌리지도"):
        broken.edit("monkey_red", {"weight_g": 3})
    ToolStore(graph, ToolRepo(db), lambda: __import__("time").time() + BUSY + 1).repair(fix=True)
    assert everything(graph, db) == before


def test_Mongo가_꺼져_있으면_까닭을_말한다():
    with pytest.raises(RepoError, match="off"):
        ToolRepo().doc("hammer")
