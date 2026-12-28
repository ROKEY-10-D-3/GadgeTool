"""Neo4j에서 공구와 작업, 위치를 읽는다. 별도 드라이버 없이 HTTP API를 쓴다."""

import base64
import json
import os
import urllib.request


class ToolDBError(Exception):
    pass


class ToolDB:
    def __init__(self, url=None, password=None):
        url = url or os.environ.get('NEO4J_HTTP_URL', 'http://localhost:7474')
        password = password or os.environ.get('NEO4J_PASSWORD', '')
        token = base64.b64encode(f'neo4j:{password}'.encode()).decode()
        self._url = url + '/db/neo4j/tx/commit'
        self._headers = {'Authorization': f'Basic {token}', 'Content-Type': 'application/json'}

    def _query(self, statement, **parameters):
        body = json.dumps({'statements': [{'statement': statement, 'parameters': parameters}]}).encode()
        request = urllib.request.Request(self._url, body, self._headers)
        try:
            with urllib.request.urlopen(request, timeout=3.0) as response:
                reply = json.load(response)
        except (OSError, ValueError) as error:
            raise ToolDBError(str(error)) from error
        if reply['errors']:
            raise ToolDBError(reply['errors'][0]['message'])
        return [item['row'] for item in reply['results'][0]['data']]

    def tool_aliases(self):
        """{별명: 공구 이름 집합}을 돌려준다."""
        rows = self._query(
            'MATCH (a:Alias)-[:REFERS_TO]->(t:Tool) RETURN a.text, collect(t.name)')
        return {text: set(tools) for text, tools in rows}

    def materials(self):
        """{별명: 소재 이름}을 돌려준다."""
        return dict(self._query('MATCH (a:Alias)-[:REFERS_TO]->(m:Material) RETURN a.text, m.name'))

    def needs(self, action, material=None):
        """{소재: [(공구, 있어야 하는 공구, 없어야 하는 공구)]}를 돌려준다. 조건이 없으면 None이다."""
        rows = self._query(
            'MATCH (j:Job)-[:ACTION]->(:Action {name: $action}), (j)-[:MATERIAL]->(m:Material), '
            '(j)-[n:NEEDS]->(t:Tool) WHERE $material IS NULL OR m.name = $material '
            'RETURN m.name, t.name, n.present, n.absent ORDER BY t.name',
            action=action, material=material)
        out = {}
        for material, *need in rows:
            out.setdefault(material, []).append(tuple(need))
        return out

    def tools_for(self, action, material):
        """작업에 맞는 공구마다 조건과 걸린 번호, 놓인 곳, 앞을 가린 공구를 함께 읽는다."""
        rows = self._query("""
            MATCH (j:Job)-[:ACTION]->(:Action {name: $action}),
                  (j)-[:MATERIAL]->(:Material {name: $material}), (j)-[n:NEEDS]->(t:Tool)
            OPTIONAL MATCH (t)-[r:HANGS_ON]->(h:Hook {active: true})
            OPTIONAL MATCH (t)-[l:LIES_ON]->(p:Place)
            OPTIONAL MATCH (f:Tool)-[:BLOCKS*1..]->(t)
            RETURN t.name, n.present, n.absent, collect(DISTINCT h {no: h.no, state: h.state}), p.name,
                   collect(DISTINCT f.name), min(r.seen_at), l.seen_at
            ORDER BY t.name
            """, action=action, material=material)
        out = []
        for tool, present, absent, hooks, place, front, hung, laid in rows:
            nos = sorted(h['no'] for h in hooks)
            sure = all(h['state'] == '있음' for h in hooks)
            out.append(dict(tool=tool, present=present, absent=absent, hooks=nos if sure else [],
                            uncertain=[] if sure else nos, place=place, blockers=front, hung_at=hung, laid_at=laid))
        return out

    def list_known(self):
        tools, materials, actions = self._query(
            'MATCH (t:Tool) WITH collect(t.name) AS tools '
            'OPTIONAL MATCH (m:Material) WITH tools, collect(m.name) AS materials '
            'OPTIONAL MATCH (a:Action) RETURN tools, materials, collect(a.name)')[0]
        return dict(tools=tools, materials=materials, actions=actions)

    def rack_state(self):
        """걸이판의 후크마다 번호, 상태, 걸린 공구, 확인한 시각"""
        rows = self._query('MATCH (h:Hook) WHERE h.active RETURN h {.no, .kind, .state, .checked_at, '
                           'tools: [(t:Tool)-[:HANGS_ON]->(h) | t.name], home_of: [(t:Tool)-[:HOME]->(h) | t.name]} ORDER BY h.no')
        return [row[0] for row in rows]

    def tool_info(self, tool):
        rows = self._query("""
            MATCH (t:Tool {name: $tool})
            OPTIONAL MATCH path=(front:Tool)-[:BLOCKS*1..]->(t)
            WITH t, front, max(length(path)) AS depth, max(head(relationships(path)).seen_at) AS seen
            ORDER BY depth DESC, front.name
            WITH t, collect(front { .name, seen_at: seen }) AS blockers
            RETURN {aliases: [(a:Alias)-[:REFERS_TO]->(t) | a.text],
                    hangs_on: [(t)-[r:HANGS_ON]->(h:Hook {active: true}) | {hook: h.id, no: h.no, seen_at: r.seen_at}],
                    lies_on: [(t)-[r:LIES_ON]->(p:Place) | {place: p.name, seen_at: r.seen_at}],
                    home: [(t)-[:HOME]->(h:Hook {active: true}) | {hook: h.id, no: h.no}], blockers: blockers}
            """, tool=tool)
        return rows[0][0] if rows else None
