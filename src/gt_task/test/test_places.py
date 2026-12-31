"""말 해석과 자리 규칙. DB 시험은 GT_TEST_NEO4J(버려도 되는 Neo4j 주소)가 있을 때만 한다."""
import os
import shutil
from pathlib import Path
from unittest.mock import Mock

import pytest

from gt_task import places as p

ALIASES = {"망치": {"hammer"}, "해머": {"hammer"}, "렌치": {"wrench"}, "몽키": {"monkey_wrench"}, "몽키렌치": {"monkey_wrench"},
           "커터 칼": {"cutter"}, "칼": {"cutter"}, "톱": {"saw"}}
BOARD = p.Board(Path(__file__).resolve().parents[2] / "gt_control/test/scene")
STRAIGHT, LEFT, RIGHT = "r2c9-10", "r2c15-16", "r2c17-18"


@pytest.mark.parametrize("text, want", [
    ("망치는 23번 사이에 걸어놔", ("return", "hammer", [2, 3])), ("망치는 2, 3번 사이에 걸어 놔", ("return", "hammer", [2, 3])),
    ("망치 2번하고 3번에 걸어줘", ("return", "hammer", [2, 3])), ("망치는 이삼번 사이에 둬", ("return", "hammer", [2, 3])),
    ("렌치 자리는 1번이야", ("home", "wrench", [1])), ("렌치는 일번 후크에 걸어둬", ("return", "wrench", [1])),
    ("렌치는 1번 후크", ("home", "wrench", [1])), ("몽키렌치 2번에 둬", ("return", "monkey_wrench", [2])),
    ("망치 3번 자리에 걸어줘", ("return", "hammer", [3])), ("아니, 망치 2번에 걸어", ("return", "hammer", [2])), ("망치 3번에 꽂아줘", ("return", "hammer", [3])),
    ("앞으로 망치는 3번에 걸어", ("home", "hammer", [3])), ("망치 자리는 3번에 걸어줘", ("home", "hammer", [3])), ("망치 자리 2번으로 정해줘", ("home", "hammer", [2])),
    ("망치 걸이대에 걸어줘", ("return", "hammer", [])), ("망치 작업대에 걸어줘", ("return", "hammer", [])), ("망치 걸이대 3번에 걸어줘", ("return", "hammer", [3])),
    ("작업판에 망치 걸어줘", ("return", "hammer", [])), ("망치 작업대에 갖다 놔", None), ("망치 걸이대에 걸지 마", None),
    ("망치 꽂아줘", ("return", "hammer", [])), ("드라이버 끼워줘", None),
    ("망치 걸어놔", ("return", "hammer", [])), ("망치 보관해", ("return", "hammer", [])), ("망치 보관해줘", ("return", "hammer", [])),
    ("망치 좀 걸어 줘.", ("return", "hammer", [])), ("커터칼 정리해줘", ("return", "cutter", [])), ("망치 갖다 놔", ("return", "hammer", [])),
    ("망치 원래 자리에 걸어놔", ("return", "hammer", [])), ("망치를 제자리에 걸쳐둬", ("return", "hammer", []))])
def test_걸이에_관한_말(text, want):
    assert p.understand(text, ALIASES, {1, 2, 3}) == want


@pytest.mark.parametrize("text", ["망치 줘", "망치 갖다줘", "망치 가져다줘", "망치 가져다주세요", "망치 걸지 마", "망치 걸어놓지 마", "망치는 2번에 걸지 마", "멈춰", "이거 고정해줘", "",
                                  "망치 3번에 걸어?", "앞으로 망치는 3번에 걸어?", "망치 자리는 3번이야?", "아니, 정리해", "망치", "오늘 회의 정리해줘", "망치 2번 줘", "2번에 걸어놔"])
def test_다른_말은_건드리지_않음(text):
    assert p.understand(text, ALIASES, {1, 2, 3}) is None


def test_애매하면_되물음():
    assert p.understand("걸어놔", ALIASES, {1})[0] == "ask"
    assert p.understand("망치랑 톱 걸어놔", ALIASES, {1}) is None or p.understand("망치랑 톱 걸어놔", ALIASES, {1})[0] == "ask"
    assert p.understand("망치 7번에 걸어놔", ALIASES, {1, 2, 3})[1].startswith("7번 후크는 없어요")


def test_몽키_걸기():
    black, blue = "monkey_wrench", "monkey_wrench_blue"
    aliases = {"몽키": {black, blue}, "검은몽키": {black}, "파란몽키": {blue}}
    for text in ("몽키 걸어줘", "몽키 2번에 걸어줘"):
        kind, ask, nos = p.understand(text, aliases, {2})
        assert kind == "ask" and not nos and "검은 몽키" in ask and "파란 몽키" in ask
    assert p.understand("파란 몽키 걸어줘", aliases, {2}) == ("return", blue, [])
    assert p.understand("검은 몽키 2번에 걸어줘", aliases, {2}) == ("return", black, [2])


def test_23번이_진짜_있으면_23번이다():
    assert p.understand("망치 23번에 걸어놔", ALIASES, {2, 3, 23}) == ("return", "hammer", [23])


def test_이름_없이_자리만_고쳐_말함():
    for text in ("아니, 2번에 걸어", "2번에 걸어줘"):
        assert p.understand(text, ALIASES, {1, 2, 3}, "hammer") == ("return", "hammer", [2])


def test_번호는_마주_봤을_때_왼쪽부터():
    assert BOARD.order == [STRAIGHT, LEFT, RIGHT]


def test_걸_수_있는_자리():
    assert BOARD.fit("hammer", [RIGHT, LEFT])[0] and not BOARD.fit("hammer", [LEFT])[0] and not BOARD.fit("hammer", [STRAIGHT, LEFT])[0]
    assert BOARD.fit("wrench", [LEFT])[0] and not BOARD.fit("wrench", [LEFT, RIGHT])[0] and BOARD.fit("saw", [LEFT])[0] is None
    assert BOARD.choices("wrench")[0][0] == [STRAIGHT] and [c[0] for c in BOARD.choices("hammer")] == [[LEFT, RIGHT]]


def test_치수_파일이_바뀌면_알아챔(tmp_path):
    scene = Path(__file__).resolve().parents[3] / "docs/scene"
    for name in ("hooks.json", "scene.json", "tools.json"):
        shutil.copy(scene / name, tmp_path)
    before = p.revision(tmp_path)
    assert before == p.revision(scene)
    (tmp_path / "tools.json").write_text("{}")
    assert p.revision(tmp_path) != before


def test_치수를_DB에_복사():
    graph = Mock()
    graph.run.side_effect = lambda *statements: [[] for _ in statements]
    p.Places(graph, BOARD).sync()
    [rows] = [params["rows"] for call in graph.run.call_args_list for query, params in call.args if "r.size" in query and "t:Tool" in query]
    size = {r["tool"]: r["size"] for r in rows}
    assert set(size) == set(p.NAMES) and size["saw"] == {}           # 재지 않은 공구도 보내야 뺀 치수가 지워진다
    assert size["hammer"] == BOARD.sizes["hammer"]
    assert size["wrench"]["hole"] == 22.6 and size["wrench"]["small_hole"] == 18.8


def test_서로_기다리다_물린_쓰기는_다시_보냄(monkeypatch):
    from io import BytesIO
    stuck = {"results": [], "errors": [{"code": "Neo.TransientError.Transaction.DeadlockDetected", "message": "막힘"}]}
    fine = {"results": [{"data": [{"row": [1]}]}], "errors": []}
    wrong = {"results": [], "errors": [{"code": "Neo.ClientError.Statement.SyntaxError", "message": "틀림"}]}
    monkeypatch.setattr(p.time, "sleep", lambda s: None)

    def answer(*replies):
        replies = list(replies)
        monkeypatch.setattr(p.urllib.request, "urlopen", lambda *a, **k: BytesIO(p.json.dumps(replies.pop(0)).encode()))
        return replies
    answer(stuck, stuck, fine)
    assert p.Graph("http://x", "y").run(("RETURN 1", {})) == [[[1]]]
    left = answer(wrong, fine)
    with pytest.raises(p.PlaceError, match="틀림"):
        p.Graph("http://x", "y").run(("RETURN", {}))
    assert left == [fine]                                    # 틀린 문장은 다시 보내지 않는다
    answer(stuck, stuck, stuck)
    with pytest.raises(p.PlaceError, match="막힘"):
        p.Graph("http://x", "y").run(("RETURN 1", {}))


def sent(graph):
    return [(query, params) for call in graph.run.call_args_list for query, params in call.args]


def test_MongoDB에_닿지_않으면_공구를_되살리거나_치수를_덮지_않음(monkeypatch):
    graph = Mock()
    graph.run.side_effect = lambda *statements: [[] for _ in statements]
    monkeypatch.setattr(p, "snapshot", lambda: Mock(source="copy"))
    p.Places(graph, BOARD).sync()
    [names] = [v["names"] for q, v in sent(graph) if "MERGE (:Tool" in q]
    [rows] = [v["rows"] for q, v in sent(graph) if "r.size" in q and "t:Tool" in q]
    assert names == [] and rows == []


def test_공구_하나만_맞출_때는_후크_목록을_건드리지_않음():
    graph = Mock()
    graph.run.side_effect = lambda *statements: [[] for _ in statements]
    places = p.Places(graph, BOARD)
    places.state = lambda: {"hooks": [{"id": i} for i in BOARD.hooks]}
    assert places.sync_tool("wrench") == ""
    assert not any("active" in q or "MERGE (h:Hook" in q for q, _ in sent(graph))
    [ways] = [v["rows"] for q, v in sent(graph) if "CREATE (t)-[:CAN_HANG_ON" in q]
    assert {w["tool"] for w in ways} == {"wrench"} and {w["id"] for w in ways} == {i for ids, *_ in BOARD.choices("wrench") for i in ids}
    graph.run.reset_mock()
    places.state = lambda: {"hooks": [{"id": "r0c0-1"}]}     # 다른 노트북에서 후크를 옮겼다
    assert "달라" in places.sync_tool("wrench") and not graph.run.called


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


def test_공구에_없는_치수는_지우고_손으로_넣은_값은_남김(places):
    places.graph.run(("MATCH (t:Tool {name: 'hammer'}) SET t.ko = '망치', t.hole = 1, t.memo = '메모'", {}))
    for _ in range(2):
        places.sync()
        [[[row]]] = places.graph.run(("MATCH (t:Tool {name: 'hammer'}) RETURN properties(t)", {}))
        assert row == {"name": "hammer", "ko": "망치", "memo": "메모", **BOARD.sizes["hammer"]}


def test_기준_배치를_한_번에_바꿈(places):
    places.set_home("wrench", [LEFT])
    places.set_home("saw", [STRAIGHT])
    places.set_homes({"hammer": [LEFT, RIGHT]}, ["wrench"])
    homes = places.state()["homes"]
    assert set(homes["hammer"]) == {LEFT, RIGHT} and not homes.get("wrench") and homes["saw"] == [STRAIGHT]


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


def test_DB가_꺼져_있으면_이유를_알려_줌(monkeypatch):
    monkeypatch.setattr(p.urllib.request, "urlopen", Mock(side_effect=OSError))
    with pytest.raises(p.PlaceError, match="연결하지"):
        p.Places(p.Graph("http://127.0.0.1:9", "x"), BOARD).state()


@pytest.fixture
def rack(monkeypatch):
    monkeypatch.setattr(p.time, "time", lambda: 1000)
    out = p.Places(Mock(), BOARD)
    out.state = Mock(return_value={"hooks": [{"id": i, "tools": [], "state": p.EMPTY} for i in BOARD.order],
                                   "homes": {}, "lying": []})
    return out


def test_앞뒤를_넣고_풀기(rack):
    rack.graph.run.return_value = [[["wrench"]]]
    rack.blocks("wrench", "hammer", "front", "사람", at=0)
    query, args = rack.graph.run.call_args.args[0]
    assert "NOT EXISTS" in query and "(b)-[:BLOCKS*1..]->(a)" in query
    assert args == dict(front="wrench", back="hammer", how="front", by="사람", at=0)
    rack.graph.run.return_value = [[]]
    with pytest.raises(p.PlaceError, match="순환"):
        rack.blocks("hammer", "wrench", "front", "사람")
    with pytest.raises(p.PlaceError, match="자기"):
        rack.blocks("hammer", "hammer", "table", "사람")
    with pytest.raises(p.PlaceError, match="방법"):
        rack.blocks("hammer", "saw", "bad", "사람")
    rack.unblock("wrench", "hammer")
    query, args = rack.graph.run.call_args.args[0]
    assert "DELETE r" in query and args == {"front": "wrench", "back": "hammer"}


def test_앞에_건다고_해야_둘까지(rack):
    tools = rack.state()["hooks"][1]["tools"]
    tools.append({"tool": "hammer"})
    with pytest.raises(p.PlaceError, match="망치"):
        rack.hung("wrench", [LEFT], "사람")
    rack.hung("wrench", [LEFT], "사람", front=True)
    work = dict(rack.graph.run.call_args.args)
    assert work[p.HANG_ON]["outer"] == [LEFT]
    assert work[p.BLOCK] == dict(front="wrench", back="hammer", how="hook", by="사람", at=1000)
    assert p.CLEAR_HANGS in work and "|BLOCKS]-()" in p.CLEAR_HANGS
    tools.append({"tool": "wrench"})
    with pytest.raises(p.PlaceError, match="두 개"):
        rack.hung("saw", [LEFT], "사람", front=True)
    rack.lies("wrench", "책상", "사람")
    assert p.CLEAR_HANGS in dict(rack.graph.run.call_args.args)


def test_스캔에서_바뀐_가림_지우기(rack):
    rack.graph.run.return_value = [[[0]], []]
    seen = {"at": 100, "tools": {"hammer": [LEFT, RIGHT]}, "hooks": {STRAIGHT: p.EMPTY, LEFT: p.FULL, RIGHT: p.FULL}}
    rack.record(seen)
    work = rack.graph.run.call_args.args
    assert any("BLOCKS" in q and args.get("id") == STRAIGHT for q, args in work)
    assert dict(work)[p.CLEAR_HANGS] == {"tool": "hammer"}
    seen["tools"]["wrench"] = [LEFT]
    with pytest.raises(p.PlaceError, match="앞뒤"):
        rack.record(seen)


def test_가려진_망치와_빈_후크(rack):
    rack.graph.run.return_value = [[["wrench", "hammer"]]]
    now = rack.state()
    a, b, c = now["hooks"]
    for hook in (b, c):
        hook["tools"].append({"tool": "hammer", "seen_at": 400})
    b["tools"].append({"tool": "wrench", "seen_at": 999})
    assert rack.take_plan("hammer") == [{"tool": "wrench", "from": [LEFT], "to": [STRAIGHT]},
                                        {"tool": "hammer", "from": [LEFT, RIGHT], "to": "table", "recheck": True}]
    assert "BLOCKS*1.." in rack.graph.run.call_args.args[0][0]
    a["state"] = p.UNKNOWN
    assert rack.take_plan("hammer")[0]["to"] == "table"
    a["state"] = p.EMPTY
    now["homes"]["saw"] = [STRAIGHT]
    assert rack.take_plan("hammer")[0]["to"] == "table"


def test_책상에서_겹치고_경로가_갈림(rack):
    rack.graph.run.return_value = [[["wrench", "hammer"], ["square", "hammer"], ["saw", "square"], ["saw", "wrench"]]]
    rack.state()["lying"] = [{"tool": t, "place": "책상", "seen_at": 999} for t in ("hammer", "wrench", "square", "saw")]
    plan = rack.take_plan("hammer")
    names = [s["tool"] for s in plan]
    assert names[0] == "saw" and names[-1] == "hammer" and set(names[1:3]) == {"wrench", "square"}
    assert plan[names.index("square")] == {"tool": "square", "from": [], "to": "table"}
    assert p.NAMES["square"] == "직각자" and BOARD.fit("square", [LEFT])[0] is None


@pytest.mark.parametrize("pairs, why", [
    ([], "망치 위치"), ([["wrench", "hammer"]], "렌치 위치"),
    ([["wrench", "hammer"], ["saw", "wrench"], ["wrench", "saw"]], "순환"),
    ([[t, "hammer"] for t in ("saw", "wrench", "cutter", "file")], "4개")])
def test_순서를_정하지_못한_이유(rack, pairs, why):
    rack.graph.run.return_value = [pairs]
    with pytest.raises(p.PlaceError, match=why):
        rack.take_plan("hammer")


def test_깊이와_가림을_함께_읽음():
    graph = Mock()
    graph.run.return_value = [[[LEFT, 2, "bent", 3, [16, 17], [], p.FULL, 10]], [],
                              [["hammer", LEFT, 9, "사람", 0], ["wrench", LEFT, 10, "사람", 1]], [],
                              [["wrench", "hammer", "hook", 10, "사람"]]]
    now = p.Places(graph, BOARD).state()
    assert [(t["tool"], t["depth"]) for t in now["hooks"][0]["tools"]] == [("hammer", 0), ("wrench", 1)]
    assert now["blocks"] == [dict(front="wrench", back="hammer", how="hook", seen_at=10, by="사람")]


def test_한번_고른_후크를_또_쓰지_않음(rack):
    rack.graph.run.return_value = [[["hammer", "wrench"], ["wrench", "saw"]]]
    rack.state()["lying"] = [{"tool": t, "place": "table", "seen_at": 999} for t in ("hammer", "wrench", "saw")]
    rack.state()["hooks"][0]["state"] = p.UNKNOWN
    assert [s["to"] for s in rack.take_plan("saw")] == [[LEFT, RIGHT], "table", "table"]


def test_잃어버린_공구(places):
    places.hung("hammer", [LEFT, RIGHT], "사람")
    places.lost("hammer", [STRAIGHT])
    now = places.state()
    assert not any(h["tools"] for h in now["hooks"]) and {h["state"] for h in now["hooks"]} == {p.UNKNOWN}


def test_걸었지만_못_본_공구(places):
    places.lies("hammer", "책상", "tool_task")
    places.hung_unseen("hammer", [LEFT, RIGHT], "tool_task")
    now = places.state()
    assert {h["id"]: h["state"] for h in now["hooks"] if h["tools"]} == {LEFT: p.UNKNOWN, RIGHT: p.UNKNOWN} and not now["lying"]
    assert places.take_plan("hammer")[-1]["from"]                # 다음에 뺄 수 있다


def test_1부터_센_DB는_0부터로_한_번만_바꿈(places):
    """새 id가 다른 후크의 옛 id와 겹쳐도 정한 자리와 걸린 공구를 잃지 않는다."""
    places.set_home("hammer", [LEFT, RIGHT])
    places.hung("wrench", [STRAIGHT], "시험")
    before = places.state()
    places.graph.run(
        ("MATCH (h:Hook) SET h.id = 'x' + h.id", {}),
        ("MATCH (h:Hook) SET h.row = h.row + 1, h.cols = [c IN h.cols | c + 1]", {}),
        ("MATCH (h:Hook) SET h.id = 'r' + toString(h.row) + 'c' + toString(h.cols[0]) + '-' + toString(h.cols[1])", {}),
        ("CREATE (:Hook {id: $id, row: 2, cols: [15, 16], active: false})", {"id": LEFT}),
        ("MATCH (k:Rack) REMOVE k.first_hole", {}))
    assert places.state()["homes"]["hammer"] != before["homes"]["hammer"]
    with pytest.raises(p.PlaceError, match="gt_task.places sync"):
        places.ready("hammer")
    for _ in range(2):
        assert places.sync() == before


def test_판과_구멍을_넣고_상태를_저장함(places):
    [[facts], plugs, [[holes]]] = places.graph.run(
        ("MATCH (k:Rack {name: 'main'}) RETURN k.rows, k.cols, k.pitch, k.lean", {}),
        ("MATCH (h:Hook {id: $id})-[:PLUGGED_IN]->(o:Hole)-[:OF]->(:Rack) RETURN o.row, o.col, h.reach ORDER BY o.col", {"id": LEFT}),
        ("MATCH (o:Hole) RETURN count(o)", {}))
    assert facts == [20, 20, 25.15, 12.0] and [x[:2] for x in plugs] == [[2, 15], [2, 16]] and plugs[0][2] > 40 and holes == 400
    assert places.saved() is None
    with pytest.raises(p.PlaceError, match="저장할 것이 없어요"):
        places.save("사람")
    places.hung("hammer", [LEFT, RIGHT], "사람")
    places.save("사람")
    places.hung("hammer", [], "사람")
    places.sync()                                                    # 다시 맞춰도 저장한 것은 남는다
    assert places.saved()["hooks"][LEFT] == {"state": p.FULL, "tools": ["hammer"]}
    places.hung("wrench", [STRAIGHT], "사람")
    places.save("사람")
    kept = places.saved()["hooks"]
    assert kept[STRAIGHT]["tools"] == ["wrench"] and kept[LEFT] == {"state": p.EMPTY, "tools": []}


def test_빈_후크와_걸쳤던_공구를_한번에_고침(rack):
    rack.empty(LEFT)
    (query, args), = rack.graph.run.call_args.args
    assert args == dict(id=LEFT, empty=p.EMPTY, unknown=p.UNKNOWN, full=p.FULL, at=1000)
    assert "HANGS_ON|LIES_ON|BLOCKS" in query and "HOME" not in query
    assert "k <> h" in query and "NOT other IN gone" in query and "r.depth = 0" in query


def test_없는_후크나_공구는_고치지_않음(rack):
    with pytest.raises(p.PlaceError):
        rack.empty("없는 후크")
    with pytest.raises(p.PlaceError):
        rack.lies("없는 공구", "책상", "사람")
    with pytest.raises(p.PlaceError):
        rack.lost("없는 공구", [])
    rack.graph.run.assert_not_called()


def test_후크_자리를_맞바꿀_때_번호와_노드가_따라감():
    from gt_task.hook_update import plan

    graph = Mock()
    graph.run.return_value = [[]]
    db = p.Places(graph, BOARD)
    state = {"hooks": [dict(id=i, no=n, tools=[], state=p.EMPTY) for n, i in enumerate(BOARD.order, 1)]}
    db.state = Mock(return_value=state)
    rows = [dict(id=src, row=2, cols=BOARD.hooks[dest]["cols"], kind=BOARD.hooks[src]["kind"])
            for src, dest in [(STRAIGHT, STRAIGHT), (LEFT, RIGHT), (RIGHT, LEFT)]]
    _, edit = plan(BOARD, state, rows)
    db.sync(dict(edit, token="test:"))
    queries = graph.run.call_args.args
    clear, move = [args for query, args in queries if "SET h.id =" in query]
    assert clear["clear"] == [LEFT, RIGHT]
    assert move["moves"] == [{"src": LEFT, "dest": RIGHT}, {"src": RIGHT, "dest": LEFT}]
    hooks, = [args["rows"] for query, args in queries if "SET h.no = r.no" in query]
    assert {h["id"]: h["no"] for h in hooks} == {STRAIGHT: 1, LEFT: 3, RIGHT: 2}


def test_후크_하나에_거는_공구를_두_곳에_적지_않음():
    from unittest.mock import Mock
    from gt_task.places import Board, PlaceError, Places
    graph, board = Mock(), Board()
    rack = object.__new__(Places)
    rack.graph, rack.board, rack.state = graph, board, lambda: {"hooks": []}
    with pytest.raises(PlaceError, match="검은 몽키는 후크 하나"):
        rack.hung("monkey_wrench", board.order[2:4], "사람")
    assert not graph.run.called
    rack.hung("hammer", board.order[2:4], "사람")
    rack.hung("monkey_wrench", board.order[2:3], "사람")
    assert graph.run.call_count == 2


def test_본_후크와_저장한_목록을_DB에서_읽음(places):
    assert places.looked() is None and places.chosen_hooks() is None
    places.saw_hooks(100.0, [LEFT], [(11, (9, 10))], ["wrench"])
    assert places.looked() == {"at": 100.0, "gone": [LEFT], "new": ["r11c9-10"], "hidden": ["wrench"]}
    ids = places.board.order
    places.sync({"token": "t:", "numbers": {i: n for n, i in enumerate(ids, 1)}, "moves": [], "clear": []})
    assert [(h["row"], h["cols"], h["type"]) for h in places.chosen_hooks()] == [(places.board.hooks[i]["row"], places.board.hooks[i]["cols"], places.board.hooks[i]["kind"]) for i in ids]
    places.graph.run(("MATCH (h:Hook {id: $id}) SET h.active = false", {"id": LEFT}))      # 옛 목록을 가진 컴퓨터가 DB를 바꿨다
    assert places.chosen_hooks() is None
