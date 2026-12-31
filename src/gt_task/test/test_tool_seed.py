import copy
import re
from pathlib import Path

import pytest

from gt_control.rack import hang
from gt_task.tools import tool_seed
from gt_vision.grasp_view import HEADED, HEIGHTS, LENGTHS
from gt_voice import tool_repo, tools
from gt_voice.tool_repo import CHANGES, TOOLS, RepoError, ToolRepo


class DuplicateKeyError(Exception):
    """pymongo의 것과 이름이 같다"""


class Collection(dict):
    """pymongo 컬렉션 흉내. left는 앞으로 되는 쓰기 횟수"""
    left = 1000

    def write(self):
        if not self.left:
            raise RuntimeError("꺼짐")
        self.left -= 1

    def find_one(self, query):
        return copy.deepcopy(self.get(query["_id"]))

    def find(self, query=None):
        return [copy.deepcopy(d) for d in self.values() if all(d.get(k) == v for k, v in (query or {}).items())]

    def replace_one(self, query, doc, upsert=False):
        self.write()
        self[query["_id"]] = copy.deepcopy(doc)

    def create_index(self, *args, **kw):
        pass

    def insert_one(self, doc):
        self.write()
        if any(d["tool"] == doc["tool"] and d["state"] == "started" for d in self.values()):
            raise DuplicateKeyError
        self[doc["_id"]] = copy.deepcopy(doc)

    def update_one(self, query, change):
        self[query["_id"]].update(change["$set"])


@pytest.fixture
def repo():
    return ToolRepo({TOOLS: Collection(), CHANGES: Collection()})


def test_옮기기_전과_뒤가_똑같다(repo):
    assert tool_seed.compare(repo) == []                     # 넣기 전에 미리 본 것
    assert tool_seed.seed(repo) == list(tools.BUILT_IN)
    assert repo.docs() == tool_seed.documents() and tool_seed.compare(repo) == []


def test_치수와_길이가_파일과_코드의_값_그대로다():
    docs = tool_seed.documents()
    assert len(docs) == 12
    sizes, path = hang.written(tool_seed.SCENE)
    assert path == hang.SIZES
    assert {t: d["hang"] for t, d in docs.items() if "hang" in d} | {"wrench_small": docs["wrench"]["hang_small"]} == sizes
    assert {t: d["length_mm"] for t, d in docs.items() if "length_mm" in d} == LENGTHS
    assert {t: d["height_mm"] for t, d in docs.items() if "height_mm" in d} == HEIGHTS
    assert {t for t, d in docs.items() if d.get("headed")} == set(HEADED)
    assert "hang" not in docs["pliers"] and "hang" not in docs["saw"]       # 못 잰 값은 지어내지 않는다


def test_분류는_Neo4j에_넣는_것과_같다():
    text = (Path(__file__).resolve().parents[3] / "db/tools.cypher").read_text()
    kinds, group = {}, ""
    for g, t in re.findall(r"\{group: '(\w+)',\s+ko|\{tool: '(\w+)'", text):
        group = g or group
        if t:
            kinds[t] = group
    assert {t: d["kind"] for t, d in tool_seed.documents().items()} == kinds


def test_두_번_실행해도_한_번_넣는다(repo):
    tool_seed.seed(repo)
    before = repo.docs()
    assert tool_seed.missing(repo) == {} and tool_seed.seed(repo) == []
    assert repo.docs() == before and len(repo.changes()) == 12 and len(repo.changes(state="done")) == 12


def test_고친_값과_지움_표시는_그대로_둔다(repo):
    hammer = tool_seed.documents()["hammer"]
    hammer["hang"]["neck"] = 19.0
    mark = {"id": "monkey_wrench_blue", "removed": True}
    repo.put("hammer", hammer)
    repo.put("monkey_wrench_blue", mark)
    done = tool_seed.seed(repo)
    assert len(done) == 10 and repo.doc("hammer") == hammer and repo.doc("monkey_wrench_blue") == mark
    said = tool_seed.compare(repo)                           # 달라진 두 공구만 말한다
    assert {s.split()[0] for s in said} == {"hammer", "monkey_wrench_blue"}
    assert any("걸기 치수" in s and "19.0" in s for s in said)


def test_도중에_꺼지면_다음에_남은_것부터_넣는다(repo):
    repo.db[TOOLS].left = 5
    with pytest.raises(RepoError):
        tool_seed.seed(repo)
    assert len(repo.docs()) == 5 and len(repo.changes(state="started")) == 1
    repo.db[TOOLS].left = 1000
    assert len(tool_seed.seed(repo)) == 7 and repo.docs() == tool_seed.documents()
    assert not repo.changes(state="started") and len(repo.changes(state="cancelled")) == 1


def test_넣고_끝맺지_못한_것은_다_된_것으로_적는다(repo):
    doc = tool_seed.documents()["hammer"]
    repo.begin("hammer", "seed", None, doc)
    repo.put("hammer", doc)
    assert len(tool_seed.seed(repo)) == 11 and not repo.changes(state="started")


def test_비교한_뒤에는_원래대로_읽는다(repo):
    real = tool_repo.snapshot
    tool_seed.compare(repo)
    assert tool_repo.snapshot is real
