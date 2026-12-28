"""말 해석과 자리 규칙. DB 시험은 GT_TEST_NEO4J(버려도 되는 Neo4j 주소)가 있을 때만 한다."""
import os

import pytest

from gt_task import places as p

ALIASES = {"망치": {"hammer"}, "해머": {"hammer"}, "렌치": {"wrench"}, "몽키": {"monkey_wrench"}, "몽키렌치": {"monkey_wrench"},
           "커터 칼": {"cutter"}, "칼": {"cutter"}, "톱": {"saw"}}
BOARD = p.Board()
STRAIGHT, LEFT, RIGHT = "r3c10-11", "r3c16-17", "r3c18-19"


@pytest.mark.parametrize("text, want", [
    ("망치는 23번 사이에 걸어놔", ("home", "hammer", [2, 3])), ("망치는 2, 3번 사이에 걸어 놔", ("home", "hammer", [2, 3])),
    ("망치 2번하고 3번에 걸어줘", ("home", "hammer", [2, 3])), ("망치는 이삼번 사이에 둬", ("home", "hammer", [2, 3])),
    ("렌치 자리는 1번이야", ("home", "wrench", [1])), ("렌치는 일번 후크에 걸어둬", ("home", "wrench", [1])),
    ("렌치는 1번 후크", ("home", "wrench", [1])), ("몽키렌치 2번에 둬", ("home", "monkey_wrench", [2])),
    ("망치 걸어놔", ("return", "hammer", [])), ("망치 보관해", ("return", "hammer", [])), ("망치 보관해줘", ("return", "hammer", [])),
    ("망치 좀 걸어 줘.", ("return", "hammer", [])), ("커터칼 정리해줘", ("return", "cutter", [])), ("망치 갖다 놔", ("return", "hammer", [])),
    ("망치 원래 자리에 걸어놔", ("return", "hammer", [])), ("망치를 제자리에 걸쳐둬", ("return", "hammer", []))])
def test_걸이에_관한_말(text, want):
    assert p.understand(text, ALIASES, {1, 2, 3}) == want


@pytest.mark.parametrize("text", ["망치 줘", "망치 갖다줘", "망치 가져다줘", "망치 가져다주세요", "망치 걸지 마", "망치 걸어놓지 마", "망치는 2번에 걸지 마", "멈춰", "이거 고정해줘", "",
                                  "망치", "오늘 회의 정리해줘", "망치 2번 줘", "2번에 걸어놔"])
def test_다른_말은_건드리지_않음(text):
    assert p.understand(text, ALIASES, {1, 2, 3}) is None


def test_애매하면_되물음():
    assert p.understand("걸어놔", ALIASES, {1})[0] == "ask"
    assert p.understand("망치랑 톱 걸어놔", ALIASES, {1}) is None or p.understand("망치랑 톱 걸어놔", ALIASES, {1})[0] == "ask"
    assert p.understand("망치 7번에 걸어놔", ALIASES, {1, 2, 3})[1].startswith("7번 후크는 없어요")


def test_23번이_진짜_있으면_23번이다():
    assert p.understand("망치 23번에 걸어놔", ALIASES, {2, 3, 23}) == ("home", "hammer", [23])


def test_번호는_마주_봤을_때_왼쪽부터():
    assert BOARD.order == [STRAIGHT, LEFT, RIGHT]


def test_걸_수_있는_자리():
    assert BOARD.fit("hammer", [RIGHT, LEFT])[0] and not BOARD.fit("hammer", [LEFT])[0] and not BOARD.fit("hammer", [STRAIGHT, LEFT])[0]
    assert BOARD.fit("wrench", [LEFT])[0] and not BOARD.fit("wrench", [LEFT, RIGHT])[0] and BOARD.fit("saw", [LEFT])[0] is None
    assert BOARD.choices("wrench")[0][0] == [STRAIGHT] and [c[0] for c in BOARD.choices("hammer")] == [[LEFT, RIGHT]]


URL = os.environ.get("GT_TEST_NEO4J", "")


@pytest.mark.parametrize("tool, hook", [("wrench", None), ("wrench", RIGHT), ("hammer", LEFT)])
def test_스캔이_지울_관계가_더_새로우면_쓰지_않음(tool, hook):
    class Graph:
        def run(self, *statements):
            rows = []
            for query, params in statements:
                assert "RETURN" in query
                if "checked_at" in query:
                    rows.append([[0]])
                else:
                    assert "HANGS_ON" in query and "LIES_ON" in query and "seen_at" in query
                    rows.append([[tool, hook, 200]])
            return rows

    with pytest.raises(p.PlaceError, match="덮지 않았습니다"):
        p.Places(Graph(), BOARD).record({"at": 100, "tools": {"wrench": [STRAIGHT]}, "hooks": {STRAIGHT: p.FULL, LEFT: p.EMPTY}})


@pytest.fixture
def places():
    if not URL or ":7474" in URL:
        pytest.skip("GT_TEST_NEO4J 없음")
    graph = p.Graph(URL, "none")
    graph.run(("MATCH (n) DETACH DELETE n", {}))
    out = p.Places(graph, BOARD)
    out.sync()
    return out


def test_맞추기를_되풀이해도_번호와_자리가_남음(places):
    assert [h["no"] for h in places.state()["hooks"]] == [1, 2, 3]
    places.set_home("hammer", places.ids([2, 3]))
    places.renumber(STRAIGHT, 3)
    after = places.sync()
    assert {h["id"]: h["no"] for h in after["hooks"]} == {STRAIGHT: 3, LEFT: 2, RIGHT: 1}
    assert set(after["homes"]["hammer"]) == {LEFT, RIGHT}


def test_자리를_정하고_걸_준비를_확인함(places):
    with pytest.raises(p.PlaceError, match="아직 없어요"):
        places.ready("hammer")
    places.set_home("hammer", [LEFT, RIGHT])
    assert places.ready("hammer") == [2, 3]
    with pytest.raises(p.PlaceError, match="망치 자리"):
        places.set_home("wrench", [LEFT])
    with pytest.raises(p.PlaceError, match="걸 수 없습니다"):
        places.set_home("hammer", [LEFT])
    assert set(places.state()["homes"]["hammer"]) == {LEFT, RIGHT}      # 실패해도 전의 자리가 남는다
    places.hung("wrench", [LEFT], "사람")
    with pytest.raises(p.PlaceError, match="렌치"):
        places.ready("hammer")
    places.set_home("saw", [STRAIGHT])
    with pytest.raises(p.PlaceError, match="확인되지"):
        places.ready("saw")


def test_스캔을_남김(places):
    places.lies("wrench", "책상", "카메라", at=50)
    places.record({"at": 100, "tools": {"hammer": [LEFT, RIGHT], "wrench": [STRAIGHT]}, "hooks": {STRAIGHT: p.FULL, LEFT: p.FULL, RIGHT: p.FULL}})
    now = places.state()
    assert [[t["tool"] for t in h["tools"]] for h in now["hooks"]] == [["wrench"], ["hammer"], ["hammer"]] and now["lying"] == []
    places.record({"at": 200, "tools": {}, "hooks": {STRAIGHT: p.EMPTY, LEFT: p.UNKNOWN, RIGHT: p.UNKNOWN}})
    assert [[t["tool"] for t in h["tools"]] for h in places.state()["hooks"]] == [[], ["hammer"], ["hammer"]]
    with pytest.raises(p.PlaceError, match="덮지 않았습니다"):
        places.record({"at": 150, "tools": {}, "hooks": {LEFT: p.EMPTY}})


def test_DB가_꺼져_있으면_이유를_알려_줌():
    with pytest.raises(p.PlaceError, match="연결하지"):
        p.Places(p.Graph("http://127.0.0.1:9", "x"), BOARD).state()
