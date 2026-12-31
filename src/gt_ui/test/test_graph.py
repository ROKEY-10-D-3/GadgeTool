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
             ["Tool", "scissors", {"name": "scissors"}], ["Hook", "h", {"no": 2, "checked_at": 10}], ["Place", "table", {"name": "table"}]],
            [["hammer", "HANGS_ON", "Hook", "h", {"by": "스캔", "seen_at": 10, "how": None}],
             ["hammer", "HOME", "Hook", "h", {"set_at": 1}],
             ["wrench", "BLOCKS", "Tool", "hammer", {"how": "front"}],
             ["wrench", "LIES_ON", "Place", "table", {}],
             ["hammer", "CAN_HANG_ON", "Hook", "h", {"pair": "h+k", "margin": 2.5}]],
            [["Hole", 400, [["id", "row"], ["row", "xyz"]]], ["Job", 2, [["name"]]], ["Tool", 3, [["name"]]]],
            [["Job", "NEEDS", "Tool", 2, [["present"], ["absent"]]]],
            [["자르기", "종이", "cutter", "ruler", None], ["자르기", "종이", "square", None, "ruler"]],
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
    assert '<button id="tools" aria-pressed="true">공구 위치' in page
    assert page.index('id="tools"') < page.index('id="now"')
    assert "/talk#board" in page
    assert "지식" in page and "지금 상태" in page and "전체 구조" in page and "/static/db.js" in page
    assert "DB를 쓰지" in get("/db/data")["error"]


def test_read():
    result = get("/db/data", FakeGraph())
    now, structure = result["now"], result["structure"]
    assert now["nodes"]["Tool/hammer"]["title"] == "망치"
    assert now["nodes"]["Place/table"]["title"] == "책상" and "Tool/scissors" not in now["nodes"]
    assert now["nodes"]["Hook/h"]["props"]["checked_at"] == 10
    assert now["links"][0]["props"] == {"by": "스캔", "seen_at": 10}
    assert now["links"][2]["dst"] == "Tool/hammer"
    assert "CAN_HANG_ON" in graph.LINKS and ".pair" in graph.LINKS and ".margin" in graph.LINKS
    assert now["links"][-1]["props"] == {"pair": "h+k", "margin": 2.5}
    assert all(link[k] in now["nodes"] for link in now["links"] for k in ("src", "dst"))
    assert structure["nodes"]["Hole"] == {"kind": "Hole", "count": 400, "keys": ["id", "row", "xyz"]}
    assert structure["links"][0]["keys"] == ["absent", "present"]
    assert structure["rules"] == [["자르기", "종이", "커터칼", "쇠자", None], ["자르기", "종이", "직각자", None, "쇠자"]]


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


SCRIPT = Path(graph.__file__).parents[1] / "static" / "db.js"


def test_script():
    subprocess.run(["node", "--check", SCRIPT], check=True)


def test_표():
    """관계 이름을 몰라도 읽을 수 있는 줄로 바꾼다. 비거나 모르는 값에도 멈추지 않는다."""
    subprocess.run(["node", "-e", """
        const assert = require("node:assert/strict");
        const {rows} = require(process.argv[1]);
        const hook = (no, state, checked_at) => ({kind: "Hook", props: {no, state, checked_at, kind: "bent"}});
        const tool = title => ({kind: "Tool", title, props: {}});
        const link = (src, rel, dst, props = {}) => ({src, rel, dst, props});
        const nodes = {"Tool/hammer": tool("망치"), "Tool/wrench": tool("렌치"), "Tool/cutter": tool("커터칼"), "Tool/driver": tool("드라이버"),
          "Hook/a": hook(4, "있음", 50), "Hook/b": hook(2, "있음", 60), "Hook/c": hook(3, "확인 못 함"), "Place/table": {kind: "Place", title: "책상", props: {}}};
        const links = [link("Tool/hammer", "HANGS_ON", "Hook/a", {seen_at: 70, by: "사람"}), link("Tool/hammer", "HANGS_ON", "Hook/b", {seen_at: 40, by: "사람"}),
          link("Tool/hammer", "HOME", "Hook/b"), link("Tool/hammer", "HOME", "Hook/a"), link("Tool/wrench", "LIES_ON", "Place/table", {}),
          link("Tool/wrench", "HOME", "Hook/c"), link("Tool/cutter", "HANGS_ON", "Hook/b", {seen_at: 90, depth: 1}),
          link("Tool/cutter", "BLOCKS", "Tool/hammer"), link("Tool/driver", "HANGS_ON", "Hook/없음", {})];
        const {tools, hooks, oldest} = rows({nodes, links}), by = Object.fromEntries(tools.map(t => [t.name, t]));
        assert.equal(oldest, 40);
        assert.deepEqual([by.망치.where, by.망치.home, by.망치.state, by.망치.at, by.망치.front], ["2, 4번 후크", "2, 4번 후크", "제자리", 40, ["커터칼"]]);
        assert.deepEqual([by.렌치.where, by.렌치.state, by.렌치.at], ["책상", "자리에 없음", null]);
        assert.deepEqual([by.커터칼.home, by.커터칼.state], ["없음", "자리 안 정함"]);
        assert.deepEqual([by.드라이버.where, by.드라이버.state], ["모름", "위치 모름"]);
        assert.deepEqual(hooks.map(h => [h.no, h.on, h.unknown]), [[2, "망치 → 커터칼", false], [3, "확인 못 함", true], [4, "망치", false]]);
        assert.deepEqual(rows({nodes: {}, links: []}), {tools: [], hooks: [], oldest: null});
    """, SCRIPT], check=True)


def check_layout(case):
    subprocess.run(["node", "-e", """
        const assert = require("node:assert/strict");
        const {overview, layout, route, pathData, labelPosition, along} = require(process.argv[1]);
        const nodes = {}, links = [];
        const add = (id,kind,props={},count) => nodes[id] = {kind,title:id,props,count};
        const link = (src,rel,dst,props={}) => links.push({src,rel,dst,props});
        function check(mode="now",off,pins,narrow) {
          const all = {nodes,links};
          const before = JSON.stringify(all);
          const result = layout(mode,all,off,pins,narrow);
          assert.equal(JSON.stringify(all),before);
          const list = result.nodes;
          for (const a of list) for (const b of list) {
            if (a === b) continue;
            assert(Math.hypot(a.x-b.x,a.y-b.y) >= a.r+b.r, a.id+" / "+b.id);
            if (mode === "now" && a.kind === "Hook" && b.kind === "Hook") {
              assert.equal(a.x,b.x);
              assert.equal(Math.sign(a.y-b.y), Math.sign(a.props.no-b.props.no));
            }
          }
          const boxes = list.map(n => ({x:n.x,y:n.y,w:n.r,h:n.r}));
          const labels = [];
          for (const e of result.edges) {
            e.points = route(e,list,mode);
            const path = pathData(e,list,mode);
            if (mode==="now" && !pins && e.rel==="ON") assert(path.includes("C"));
            if (mode==="structure" && e.points.length>2) assert(path.includes("Q"));
            const line = [];
            // SVG에 그린 베지에 곡선을 따라 원과의 거리를 잰다.
            for (const part of path.match(/[MLQC][^MLQC]+/g)) {
              const coords = part.slice(1).trim().split(" ").map(Number);
              const points = [line.at(-1)];
              for (let i=0; i<coords.length; i+=2) points.push({x:coords[i],y:coords[i+1]});
              if (points.length === 2) line.push(points[1]);
              else for (let j=1; j<=100; j++) {
                const t = j/100;
                let q = points;
                while (q.length>1) q = q.slice(1).map((p,i)=>({
                  x:q[i].x*(1-t)+p.x*t, y:q[i].y*(1-t)+p.y*t
                }));
                line.push(q[0]);
              }
            }
            assert(line.length >= 2);
            if (mode==="overview") {
              const label = along(e.points,e.text,labels);
              assert([label.x,label.y,label.angle,label.size].every(Number.isFinite));
            } else if (e.text) {
              labelPosition(e.points, e.text.length*14, boxes);
              const a = boxes.at(-1);
              for (const b of boxes.slice(0,-1))
                assert(Math.abs(a.x-b.x)>=a.w+b.w || Math.abs(a.y-b.y)>=a.h+b.h);
            }
            for (const p of list) if (p !== e.a && p !== e.b) {
              for (let i=1; i<line.length; i++) {
                const a=line[i-1], b=line[i], x=b.x-a.x, y=b.y-a.y;
                const t=Math.min(1,Math.max(0,((p.x-a.x)*x+(p.y-a.y)*y)/(x*x+y*y || 1)));
                assert(Math.hypot(a.x+t*x-p.x,a.y+t*y-p.y) >= p.r+2.99, e.rel+" / "+p.id);
              }
            }
          }
          return {...result, get:id=>list.find(n=>n.id===id)};
        }
    """ + case, SCRIPT], check=True, timeout=20)


def test_current_layout():
    check_layout("""
        for (const i of [10,2,1,4]) add("h"+i,"Hook",{no:i});
        const empty = check();
        assert.equal(empty.edges.filter(e=>e.rel==="ON").length,4);
        assert(empty.nodes.filter(n=>n.kind==="Hook").every(n=>n.empty && n.r===40));
        assert.equal(empty.nodes.find(n=>n.kind==="Rack").hooks,4);
        for (let i=0; i<11; i++) add("t"+i,"Tool");
        link("t0","CAN_HANG_ON","h1");
        const unknown = check();
        const zone = unknown.zones.find(z=>z.text==="위치 모름");
        assert(unknown.nodes.filter(n=>n.kind==="Tool").every(t=>t.y>zone.y && t.r<40));
        for (const h of ["h1","h2"]) {
          link("t0","HANGS_ON",h);
          link("t0","HOME",h);
        }
        link("t1","HANGS_ON","h4",{depth:0});
        link("t2","HANGS_ON","h4",{depth:1});
        link("t2","BLOCKS","t1");
        link("t3","HOME","h10");
        link("t8","BLOCKS","t9");
        for (const desk of ["책상1","책상2"]) add(desk,"Place");
        for (let i=4; i<8; i++) link("t"+i,"LIES_ON",i<6?"책상1":"책상2");
        for (const mobile of [false,true]) {
          const {get,edges,nodes:list}=check("now",undefined,undefined,mobile);
          assert.equal(get("t0").y,(get("h1").y+get("h2").y)/2);
          assert(get("t0").home && !get("h1").empty && get("h10").empty);
          assert(get("t1").order==="안쪽" && get("t2").order==="앞쪽");
          assert(get("t3").missing && get("t3").x===get("t0").x);
          assert.equal(get("t8").x,get("t9").x);
          assert.equal(get("t8").x,get("t0").x);
          assert.equal(edges.filter(e=>e.rel==="HOME").length,1);
          assert(!edges.some(e=>e.rel==="CAN_HANG_ON"));
          assert(get("책상1").y>get("h10").y && get("책상2").x===get("h1").x);
          assert(get("t0").x<get("h1").x && get("h1").x<list.find(n=>n.kind==="Rack").x);
        }
        link("t8","HOME","h1");
        const mixed = check();
        assert.equal(mixed.get("t0").y,(mixed.get("h1").y+mixed.get("h2").y)/2);
        const moved = new Map([["t10",{x:517,y:mixed.get("h4").y,location:""}]]);
        assert.equal(check("now",undefined,moved).get("t10").x,517);
        add("rack","Rack");
        link("h1","ON","rack");
        assert.equal(check().edges.filter(e=>e.rel==="ON").length,4);
        assert(!check("now",new Set(["Hook"])).get("h1"));
        const pins = new Map([["t10",{x:10,y:-100,location:""}]]);
        assert.equal(check("now",undefined,pins).get("t10").y,-100);
        link("t10","HANGS_ON","h10");
        assert(check("now",undefined,pins).get("t10").y>0);
    """)


def test_many_hooks():
    check_layout("""
        for(let i=10;i>=0;i--) {
          add("h"+i,"Hook",{no:i+1});
          add("t"+i,"Tool");
          link("t"+i,"HANGS_ON","h"+i);
        }
        const {get}=check();
        for(let i=0;i<11;i++) assert.equal(get("t"+i).y,get("h"+i).y);
        for(let i=11;i<30;i++) add("h"+i,"Hook",{no:i+1});
        for(let i=0;i<11;i++) link("t"+i,"HOME","h"+(29-i));
        for(const mobile of [false,true]) check("now",undefined,undefined,mobile);
    """)


def test_knowledge_layout():
    check_layout("""
        add("자르기","Action");
        for (const t of ["커터칼","가위","쇠자"]) add(t,"Tool");
        for (const m of ["종이","필름","폼보드"]) {
          const j=m+" 자르기";
          add(m,"Material");
          add(j,"Job");
          link(j,"ACTION","자르기");
          link(j,"MATERIAL",m);
          link(j,"NEEDS","커터칼",{present:"ruler"});
          link(j,"NEEDS","가위",{absent:"ruler"});
          for(let i=0;i<5;i++) {
            add(m+i,"Alias");
            link(m+i,"REFERS_TO",m);
          }
        }
        for (const mobile of [true,false]) {
          const {get,edges,zones}=check("knowledge",undefined,undefined,mobile);
          assert(!get("종이0") && !get("자르기"));
          assert(get("종이").x < get("종이 자르기").x && get("종이 자르기").x < get("가위").x);
          assert(edges.some(e=>e.text==="쇠자 있음") && edges.some(e=>e.text==="쇠자 없음"));
          assert(zones.some(z=>z.text==="자르기") && get("쇠자").y>get("가위").y);
          assert(check("knowledge",new Set(),undefined,mobile).get("종이0"));
        }
    """)


def test_structure_layout():
    check_layout("""
        for(const k of ["Alias","Material","Job","Action","Tool","Hook","Place","Hole","Rack","Extra"])
          add(k,k,{},k==="Hole"?400:5);
        link("Tool","BLOCKS","Tool");
        link("Hook","ON","Rack");
        for(const r of ["HOME","HANGS_ON","CAN_HANG_ON"]) link("Tool",r,"Hook");
        const {get,edges,nodes:list}=check("structure");
        assert(get("Extra") && get("Job").y<get("Tool").y && get("Tool").y<get("Rack").y);
        assert(get("Hole").r>get("Hook").r);
        assert.equal(new Set(edges.map(e=>JSON.stringify(route(e,list)))).size,5);
    """)


def test_overview():
    check_layout("""
        const now = {nodes,links};
        const facts = {}, rules = [];
        const fact = (kind,title) => {
          const id = kind+"/"+title;
          facts[id] = {kind,title,props:{}};
          return id;
        };
        const tools = "망치 커터칼 쇠자 드라이버 몽키 렌치 쇠줄 직각자 톱 플라이어 가위".split(" ");
        add("Place/table","Place").title="책상";
        add("Hole/1","Hole");
        for (const [i,t] of tools.entries()) {
          const tool = fact("Tool",t), hook = "Hook/"+i;
          add(tool,"Tool",{name:t}).title=t;
          if (i<8) {
            add(hook,"Hook",{no:i+1}).title=(i+1)+"번 후크";
            link(tool,"HOME",hook);
            if (i<4) link(tool,"HANGS_ON",hook);
          }
          link(tool,"CAN_HANG_ON","Hook/0");
        }
        for (const [action,materials,needed] of [
          ["박기","못","망치"], ["자르기","종이 필름","커터칼 가위"], ["자르기","골판지 폼보드","커터칼"],
          ["자르기","나무","톱"], ["구부리기","철사","플라이어"], ["다듬기","금속","쇠줄"],
          ["선 긋기","종이 폼보드 나무","쇠자"], ["직각 재기","나무","직각자"],
          ...["풀기","조이기"].flatMap(a=>[[a,"볼트 너트","렌치 몽키"],[a,"나사","드라이버"]])
        ]) for (const m of materials.split(" ")) {
          const src = fact("Job",m+" "+action);
          const edge = (rel,dst) => rules.push({src,rel,dst,props:{}});
          edge("MATERIAL",fact("Material",m));
          edge("ACTION",fact("Action",action));
          for (const t of needed.split(" ")) edge("NEEDS","Tool/"+t);
        }
        for (const [dst,n] of Object.entries(facts)) if (["Tool","Material"].includes(n.kind))
          for (let i=0;i<2;i++) rules.push({src:fact("Alias",n.title+i),rel:"REFERS_TO",dst,props:{}});
        rules.push({...rules[0]});
        const all = overview({now,knowledge:{nodes:facts,links:rules}});
        assert.equal(all.links.length,links.length+rules.length-1+8);
        assert.equal(all.nodes["Tool/망치"].props.name,"망치");
        assert(!all.nodes["Hole/1"] && !now.nodes["Rack/view"]);
        for (const id of Object.keys(nodes)) delete nodes[id];
        Object.assign(nodes,all.nodes);
        links.splice(0,links.length,...all.links);
        const first = check("overview");
        assert.equal(first.nodes.filter(n=>n.kind==="Tool").length,11);
        assert.equal(first.nodes.filter(n=>n.kind==="Rack").length,1);
        assert.equal(first.edges.filter(e=>e.rel==="ON").length,8);
        assert(!first.nodes.some(n=>n.kind==="Alias"));
        assert(!first.edges.some(e=>e.rel==="CAN_HANG_ON"));
        const coords = result => result.nodes.map(n=>[n.id,n.x,n.y]);
        assert.deepEqual(coords(first),coords(layout("overview",all)));
        const desk = first.get("Place/table");
        assert(first.nodes.every(n=>n.x<=desk.x));
        const pins = new Map(first.nodes.map(n=>[n.id,{x:n.x,y:n.y}]));
        pins.get(desk.id).x+=50;
        const updated = layout("overview",{nodes,links:links.slice(1)},undefined,pins);
        for (const n of updated.nodes) assert.deepEqual({x:n.x,y:n.y},pins.get(n.id));
        const start = performance.now();
        const full = check("overview",new Set(["CAN_HANG_ON"]));
        const elapsed = performance.now()-start;
        assert(elapsed < 1000, elapsed+" ms");
        assert(full.nodes.length>=100);
        assert.equal(new Set(full.nodes.map(n=>n.id)).size,full.nodes.length);
        assert.equal(new Set(full.edges.map(e=>[e.src,e.rel,e.dst].join())).size,full.edges.length);
        assert(check("overview",new Set(["Alias","Hook"]),undefined,true).edges.every(e=>e.rel!=="ON"));
        assert(check("overview",new Set(["Alias"])).edges.some(e=>e.rel==="CAN_HANG_ON"));
    """)


class GroupGraph(FakeGraph):
    def run(self, *statements):
        result = super().run(*statements)
        result[5] = [*result[5], ["Group", "cutter", "커터칼 분류"]]
        result[6] = [*result[6], ["Tool", "cutter", "IS_A", "Group", "cutter", {}]]
        return result


def test_공구_분류도_지식_화면에_나옴():
    facts = get("/db/data", GroupGraph())["knowledge"]
    assert facts["nodes"]["Group/cutter"] == dict(kind="Group", title="커터칼 분류", props={"name": "cutter"})
    assert dict(src="Tool/cutter", rel="IS_A", dst="Group/cutter", props={}) in facts["links"]
    assert "n:Group" in graph.KNOWLEDGE and "IS_A" in graph.EDGES and "b:Group" in graph.EDGES
