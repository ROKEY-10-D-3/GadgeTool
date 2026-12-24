"""Neo4j에서 공구 별명을 읽는다. 별도 드라이버 없이 HTTP API를 쓴다."""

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

    def _query(self, statement):
        body = json.dumps({'statements': [{'statement': statement}]}).encode()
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
