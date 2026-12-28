"""서버를 띄우지 않고 가짜 DB로 두 경로를 확인한다."""
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException, Request

from gt_ui import graph


class FakeGraph:
    def run(self, *statements):
        assert [q for q, _ in statements] == [
            graph.NODES, graph.LINKS, graph.KINDS, graph.RELATIONS, graph.RULES, graph.KNOWLEDGE, graph.EDGES]
        for query, params in statements:
            assert query.startswith("MATCH ") and "RETURN " in query
            assert not params and "DELETE ME" not in query
            assert not re.search(r"\b(CREATE|SET|REMOVE|DELETE|MERGE|CALL|DROP)\b", query, re.I)
        return [
            [["Tool", "hammer", {"name": "hammer"}], ["Tool", "wrench", {"name": "wrench"}],
             ["Hook", "h", {"no": 2, "checked_at": 10}], ["Place", "table", {"name": "table"}]],
            [["hammer", "HANGS_ON", "Hook", "h", {"by": "스캔", "seen_at": 10, "how": None}],
             ["hammer", "HOME", "Hook", "h", {"set_at": 1}],
             ["wrench", "BLOCKS", "Tool", "hammer", {"how": "front"}],
             ["wrench", "LIES_ON", "Place", "table", {}]],
            [["Hole", 400, [["id", "row"], ["row", "xyz"]]], ["Job", 2, [["name"]]], ["Tool", 3, [["name"]]]],
            [["Job", "NEEDS", "Tool", 2, [["present"], ["absent"]]]],
            [["자르기", "종이", "cutter", "ruler", None], ["자르기", "종이", "scissors", None, "ruler"]],
            [["Tool", "cutter"], ["Alias", "종이"], ["Material", "종이"], ["Action", "자르기"],
             ["Job", "종이 자르기"]],
            [["Alias", "종이", "REFERS_TO", "Material", "종이", {}],
             ["Job", "종이 자르기", "ACTION", "Action", "자르기", {}],
             ["Job", "종이 자르기", "MATERIAL", "Material", "종이", {}],
             ["Job", "종이 자르기", "NEEDS", "Tool", "cutter", {"present": "ruler", "absent": None}]],
        ]


def get(path, db=None, origin="here"):
    app = FastAPI()
    places = SimpleNamespace(graph=db) if db else None
    desk = SimpleNamespace(shelf=SimpleNamespace(places=places))
    graph.mount(app, desk, lambda headers: headers["origin"] == "here")

    route = next(r for r in app.routes if r.path == path and "GET" in r.methods)
    request = Request({"type": "http", "headers": [(b"origin", origin.encode())], "query_string": b"query=DELETE%20ME"})
    return route.endpoint(request)


@pytest.mark.parametrize("path", ["/db", "/db/data"])
def test_denied(path):
    with pytest.raises(HTTPException) as error:
        get(path, origin="away")
    assert error.value.status_code == 403


def test_page():
    page = Path(get("/db").path).read_text()
    assert "지식" in page and "지금 상태" in page and "전체 구조" in page and "/static/db.js" in page
    assert "DB를 쓰지" in get("/db/data")["error"]


def test_read():
    result = get("/db/data", FakeGraph())
    now, structure = result["now"], result["structure"]
    assert now["nodes"]["Tool/hammer"]["title"] == "망치"
    assert now["nodes"]["Place/table"]["title"] == "책상"
    assert now["nodes"]["Hook/h"]["props"]["checked_at"] == 10
    assert now["links"][0]["props"] == {"by": "스캔", "seen_at": 10}
    assert now["links"][2]["dst"] == "Tool/hammer"
    assert all(link[k] in now["nodes"] for link in now["links"] for k in ("src", "dst"))
    assert structure["nodes"]["Hole"] == {"kind": "Hole", "count": 400, "keys": ["id", "row", "xyz"]}
    assert structure["links"][0]["keys"] == ["absent", "present"]
    assert structure["rules"] == [["자르기", "종이", "커터칼", "쇠자", None], ["자르기", "종이", "가위", None, "쇠자"]]


def test_offline():
    class Offline:
        def run(self, *statements):
            raise graph.PlaceError("http://private:secret@db") from ConnectionRefusedError()

    error = get("/db/data", Offline())["error"]
    assert "Neo4j" in error and "private" not in error and "secret" not in error


def test_knowledge():
    facts = get("/db/data", FakeGraph())["knowledge"]
    nodes = facts["nodes"]
    assert nodes["Alias/종이"]["props"] == {"text": "종이"}
    assert nodes["Tool/cutter"]["title"] == "커터칼"
    assert {n["kind"] for n in nodes.values()} == {"Alias", "Tool", "Job", "Action", "Material"}
    assert all(e[k] in nodes for e in facts["links"] for k in ("src", "dst"))
    assert facts["links"][-1] == dict(src="Job/종이 자르기", rel="NEEDS", dst="Tool/cutter", props={"present": "ruler"})
    assert "Hole" not in graph.KNOWLEDGE + graph.EDGES
    assert "r{.present, .absent}" in graph.EDGES


def test_layout():
    script = Path(get("/db").path).with_name("db.js")
    subprocess.run(["node", "--check", script], check=True)
    subprocess.run(["node", "-e", """
        const assert = require("node:assert/strict");
        const {layout, route} = require(process.argv[1]);
        const nodes = Array.from({length: 72}, (_, i) => ({r: i % 6 ? 43 : 75}));
        const edges = nodes.slice(1).map((b, i) => ({a: nodes[Math.floor(i / 4)], b}));
        layout(nodes, edges);
        const before = nodes.map(n => [n.x, n.y]);
        nodes.push({r: 43});
        layout(nodes, edges);
        assert.deepEqual(nodes.slice(0, -1).map(n => [n.x, n.y]), before);
        for (const a of nodes) for (const b of nodes)
          if (a !== b) assert(Math.hypot(a.x - b.x, a.y - b.y) >= a.r + b.r);
        const boxes = nodes.map(n => ({x: n.x, y: n.y, r: n.r}));
        const paths = [-54, 54].map(bend => route({...edges[0], bend, width: 80}, boxes).path);
        assert.notEqual(paths[0], paths[1]);
        route({a: nodes[0], b: nodes[0], bend: 0, width: 60}, boxes);
        for (const a of boxes.slice(nodes.length)) for (const b of boxes)
          if (a !== b) {
            const x = Math.abs(a.x-b.x) - a.w, y = Math.abs(a.y-b.y) - a.h;
            if (b.r) assert(Math.hypot(Math.max(0, x), Math.max(0, y)) >= b.r);
            else assert(x >= b.w || y >= b.h);
          }
    """, script], check=True, timeout=10)
