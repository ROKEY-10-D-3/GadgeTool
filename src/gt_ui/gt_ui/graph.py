"""걸이판의 지금 상태, 공구 지식과 DB 전체 구조를 읽기만 한다."""
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse

from gt_task.places import NAMES, PlaceError

# 값은 화면에 쓸 것만 읽는다. 전체 구조는 같은 종류끼리 묶어 속성 이름만 가져온다.
NODES = """MATCH (n) WHERE n:Tool OR n:Place OR (n:Hook AND n.active)
RETURN labels(n)[0] AS kind, coalesce(n.id, n.name) AS key,
       n{.name, .id, .no, .kind, .row, .cols, .xyz, .state, .checked_at, .rod, .reach, .rise} AS props
ORDER BY kind, n.no, key"""
LINKS = """MATCH (t:Tool)-[r:HANGS_ON|HOME|BLOCKS|LIES_ON|CAN_HANG_ON]->(n)
WHERE n:Tool OR n:Place OR (n:Hook AND n.active)
RETURN t.name, type(r), labels(n)[0], coalesce(n.id, n.name),
       r{.seen_at, .by, .set_at, .depth, .how, .pair, .margin}
ORDER BY t.name, type(r), n.no, n.name, r.pair"""
KNOWLEDGE = """MATCH (n) WHERE n:Job OR n:Material OR n:Action OR n:Alias OR n:Tool OR n:Group
RETURN labels(n)[0] AS kind, coalesce(n.text, n.name) AS key, n.ko AS ko ORDER BY kind, key"""
EDGES = """MATCH (a)-[r:ACTION|MATERIAL|NEEDS|REFERS_TO|IS_A]->(b)
WHERE (a:Job OR a:Alias OR a:Tool) AND (b:Material OR b:Action OR b:Tool OR b:Group)
RETURN labels(a)[0], coalesce(a.text, a.name), type(r), labels(b)[0], b.name, r{.present, .absent}
ORDER BY labels(a)[0], coalesce(a.text, a.name), type(r), labels(b)[0], b.name"""
KINDS = """MATCH (n) UNWIND labels(n) AS kind
RETURN kind, count(*), collect(DISTINCT keys(n)) ORDER BY kind"""
RELATIONS = """MATCH (a)-[r]->(b)
RETURN labels(a)[0] AS src, type(r) AS rel, labels(b)[0] AS dst, count(*), collect(DISTINCT keys(r))
ORDER BY src, rel, dst"""
RULES = """MATCH (a:Action)<-[:ACTION]-(j:Job)-[:MATERIAL]->(m:Material), (j)-[r:NEEDS]->(t:Tool)
RETURN a.name, m.name, t.name, r.present, r.absent ORDER BY a.name, m.name, t.name"""


def keys(groups):
    return sorted({key for group in groups for key in group})


def present(props):
    return {k: v for k, v in props.items() if v is not None}


def read(graph):
    queries = NODES, LINKS, KINDS, RELATIONS, RULES, KNOWLEDGE, EDGES
    nodes, links, kinds, relations, rules, facts, edges = graph.run(*((q, {}) for q in queries))
    knowledge = {}
    for kind, key, *ko in facts:
        title = NAMES.get(key, key) if kind == "Tool" else (ko[0] if kind == "Group" and ko and ko[0] else key)
        props = {"text": key} if kind == "Alias" else {"name": key}
        knowledge[f"{kind}/{key}"] = dict(kind=kind, title=title, props=props)
    now, structure = {}, {}
    known = lambda kind, key: kind != "Tool" or key in NAMES      # 뺀 공구의 노드가 DB에 남아 있을 수 있다
    for kind, key, props in nodes:
        if not known(kind, key):
            continue
        title = NAMES.get(key, key) if kind == "Tool" else key
        if kind == "Hook":
            title = f"{props['no']}번 후크"
        if kind == "Place" and key == "table":
            title = "책상"
        now[f"{kind}/{key}"] = dict(kind=kind, title=title, props=present(props))
    for kind, count, groups in kinds:
        structure[kind] = dict(kind=kind, count=count, keys=keys(groups))
    return {
        "now": {"nodes": now, "links": [
            dict(src=f"Tool/{tool}", rel=rel, dst=f"{kind}/{key}", props=present(props))
            for tool, rel, kind, key, props in links if known("Tool", tool) and known(kind, key)]},
        "knowledge": {"nodes": knowledge, "links": [
            dict(src=f"{a}/{src}", rel=rel, dst=f"{b}/{dst}", props=present(props))
            for a, src, rel, b, dst, props in edges]},
        "structure": {"nodes": structure, "links": [
            dict(src=a, rel=r, dst=b, count=count, keys=keys(groups)) for a, r, b, count, groups in relations],
            "rules": [[action, material, NAMES.get(tool, tool), NAMES.get(p, p), NAMES.get(a, a)]
                      for action, material, tool, p, a in rules]},
    }


def mount(app, desk, allowed):
    def check(request: Request):
        if not allowed(request.headers):
            raise HTTPException(403)

    @app.get("/db")
    def page(request: Request):
        check(request)
        pages = Path(__file__).resolve().parent.parent / "static"
        if not pages.is_dir():
            from ament_index_python.packages import get_package_share_directory
            pages = Path(get_package_share_directory("gt_ui")) / "static"
        return FileResponse(pages / "db.html")

    @app.get("/db/data")
    def data(request: Request):
        check(request)
        places = desk.shelf.places
        if places is None:
            return {"error": "지금은 DB를 쓰지 않습니다."}
        try:
            return {**read(places.graph), "stand": (getattr(desk.shelf, "now", None) or {}).get("stand", [])}
        except PlaceError as error:
            # DB가 보낸 오류 원문에는 접속 정보가 들어갈 수 있다.
            if getattr(error.__cause__, "code", None) == 401:
                return {"error": "DB 비밀번호가 맞지 않습니다."}
            if isinstance(error.__cause__, OSError):
                return {"error": "DB에 연결하지 못했습니다. Neo4j가 켜져 있는지 확인하세요."}
            return {"error": "DB에서 자료를 읽지 못했습니다. Neo4j 상태와 조회 문장을 확인하세요."}
