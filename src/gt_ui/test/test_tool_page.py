"""공구함 화면의 서버 쪽. 가짜 DB로 본다. 저장 규칙은 gt_task/test/test_tool_store.py가 본다."""
import asyncio
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import FastAPI

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gt_task/test"))
from test_tool_store import World  # noqa: E402

from gt_task.tools import tool_form  # noqa: E402
from gt_ui import tool_page  # noqa: E402
from gt_ui.server import is_local, same_site  # noqa: E402
from gt_voice import tool_repo, tools  # noqa: E402

RED = {"id": "monkey_red", "kind": "monkey_wrench", "ko": "빨간 몽키", "look": {"color": "red"}, "give": "handle",
       "hang": {"way": "hole", "hole": 16.3, "thick": 8, "width": 17.4, "grip": 114.8}}


@pytest.fixture
def page(monkeypatch, tmp_path):
    w = World()
    monkeypatch.setenv("GT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GT_MONGO_URI", "mongodb://fake")
    monkeypatch.setattr(tool_repo, "_kept", {})
    monkeypatch.setattr(tool_repo, "database", lambda: w.db)
    monkeypatch.setattr(tool_form, "Places", lambda graph, board: SimpleNamespace(sync_tool=lambda tool: ""))
    monkeypatch.setattr(tool_page, "ToolStore", lambda graph: w.store)
    real = w.graph.run
    w.store.graph.run = lambda *s: [[]] if "a.text IN $texts" in s[0][0] else real(*s)
    desk = SimpleNamespace(shelf=SimpleNamespace(places=SimpleNamespace(graph=w.graph), now={"hooks": []}, renew=Mock()), say=Mock())
    app = FastAPI()
    tool_page.mount(app, desk, same_site, is_local, Path(__file__).resolve().parents[1] / "static")

    def at(host="127.0.0.1"):                                # 그 주소에서 연 것처럼
        def ask(method, path, **more):
            async def one():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app, client=(host, 1)), base_url="http://localhost:8080") as web:
                    return await web.request(method, path, **more)
            return asyncio.run(one())
        return SimpleNamespace(get=partial(ask, "GET"), post=partial(ask, "POST"))
    w.desk, w.at = desk, at
    yield w
    monkeypatch.undo()
    tools.refresh()


def test_등록하고_고치고_지우고_되돌린다(page):
    web = page.at()
    seen = web.post("/tools/preview", json=RED).json()
    assert seen["doc"]["hang"]["hole"] == 16.3 and "monkey_red" not in page.docs          # 미리보기는 저장하지 않는다
    assert web.post("/tools/add", json=RED).json() == {"notes": []}
    assert page.docs["monkey_red"]["verified"] is False and page.desk.shelf.renew.called
    row = next(t for t in web.get("/tools/list").json()["tools"] if t["id"] == "monkey_red")
    assert row["ko"] == "빨간 몽키" and row["note"] == "실기 확인 전" and row["color"] == "red"
    assert web.post("/tools/one/monkey_red/edit", json={"changes": {"hang.hole": 17.0, "length_mm": 250}}).status_code == 200
    assert (page.docs["monkey_red"]["hang"]["hole"], page.docs["monkey_red"]["length_mm"]) == (17.0, 250)
    assert web.get("/tools/one/monkey_red").json()["last"]["action"] == "고침"
    assert web.post("/tools/one/monkey_red/undo").status_code == 200 and page.docs["monkey_red"]["hang"]["hole"] == 16.3
    assert web.post("/tools/one/monkey_red/verify").status_code == 200 and page.docs["monkey_red"]["verified"] is True
    assert web.post("/tools/one/monkey_red/remove").status_code == 200
    assert next(t for t in web.get("/tools/list").json()["tools"] if t["id"] == "monkey_red")["removed"]


def test_다른_노트북에서는_보기만_한다(page):
    web = page.at("192.168.1.50")
    assert web.get("/tools/list").json()["local"] is False
    assert web.post("/tools/add", json=RED).status_code == 403 and "monkey_red" not in page.docs
    for what in ("edit", "remove", "undo", "verify"):
        assert web.post(f"/tools/one/hammer/{what}", json={}).status_code == 403


def test_다른_웹사이트가_보낸_요청은_막는다(page):
    bad = {"Origin": "http://evil.example"}
    assert page.at().post("/tools/add", json=RED, headers=bad).status_code == 403
    assert page.at().get("/tools/list", headers=bad).status_code == 403 and "monkey_red" not in page.docs


def test_안_되는_까닭을_그대로_보여_준다(page):
    web = page.at()
    got = web.post("/tools/add", json={**RED, "hang": {"way": "hole"}})
    assert got.status_code == 409 and "두께" in got.json()["detail"]
    web.post("/tools/add", json=RED)
    assert web.post("/tools/one/monkey_red/edit", json={"changes": {"removed": True}}).status_code == 409      # 정해 둔 항목만 고친다
    assert web.post("/tools/one/monkey_red/fly").status_code == 404
    assert web.get("/tools/record/..%2f..%2fsecret").status_code == 404 and web.get("/tools/record/secret").status_code == 404


def test_DB_없이_켜면_목록만_보인다(page, monkeypatch):
    page.desk.shelf.places = None
    monkeypatch.setattr(tool_repo, "database", lambda: None)
    web = page.at()
    got = web.get("/tools/list").json()
    assert got["live"] is False and len(got["tools"]) >= 12
    assert web.get("/tools/one/hammer").status_code == 503
