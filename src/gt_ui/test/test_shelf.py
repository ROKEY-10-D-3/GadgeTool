"""걸이판 화면의 말과 버튼. DB 대신 기억만 하는 것을 넣는다. 규칙과 진짜 DB는 gt_task의 test_places.py가 본다."""
from types import SimpleNamespace

import pytest
from gt_task.places import EMPTY, FULL, Board, PlaceError, Places
from gt_ui import hooks, shelf
from gt_ui.links import FakeLink
from gt_ui.voice import TOOLS, Voice

NAMES = {label: {tool} for tool, label in TOOLS.items()}
A, B, C = "r3c10-11", "r3c16-17", "r3c18-19"


class Memory(Places):
    """state와 set_home, renumber, hung이 쓰는 만큼만 흉내 낸다."""

    def __init__(self):
        self.board, self.on = Board(), True
        self.no, self.homes, self.hangs = {i: n + 1 for n, i in enumerate(self.board.order)}, {}, {}

    def sync(self):
        return self.state()

    def state(self):
        if not self.on:
            raise PlaceError("DB에 연결하지 못했습니다.")
        return {"hooks": [{"id": i, "no": n, "row": self.board.hooks[i]["row"], "cols": self.board.hooks[i]["cols"], "state": FULL if any(i in h for h in self.hangs.values()) else EMPTY,
                           "tools": [{"tool": t} for t, h in self.hangs.items() if i in h]} for i, n in self.no.items()],
                "homes": {t: list(h) for t, h in self.homes.items() if h}, "lost": [], "lying": []}

    def set_home(self, tool, ids):
        if self.board.fit(tool, ids)[0] is False:
            raise PlaceError("걸 수 없습니다.")
        self.homes[tool] = ids

    def hung(self, tool, ids, by, at=None, *, front=False):
        self.hangs[tool] = ids


@pytest.fixture
def desk():
    out = SimpleNamespace(turns=[], sent=[], mode="fake", say=lambda *a: None)
    out.turn = lambda *a: out.turns.append(a)
    out.link = SimpleNamespace(send=lambda *a: out.sent.append(a) or 1)
    out.shelf = shelf.Shelf(out, Memory())
    out.shelf.look()
    return out


def hear(desk, text):
    done = desk.shelf.hear("말", text, lambda: NAMES)
    return done, desk.turns[-1][2:4] if done else None


def test_DB에_별명이_없으면_기본_이름을_씀(desk, monkeypatch):
    monkeypatch.setattr("gt_ui.voice.ToolDB.tool_aliases", lambda self: {})
    assert Voice(desk).names() == NAMES


def test_자리를_정한_뒤에_걸어_달라고_함(desk):
    assert hear(desk, "망치 걸어놔")[1][0] == "error" and desk.sent == []
    assert hear(desk, "망치는 23번 사이에 걸어놔")[1] == ("command", "2, 3번을 자리로 정했어요.")
    assert desk.sent == [] and desk.shelf.now["homes"]["hammer"] == [B, C]           # 정할 때는 명령을 보내지 않는다
    assert hear(desk, "망치 보관해")[1][1].startswith("2, 3번에 걸어 달라는")
    assert desk.sent == [("return", "hammer")]


def test_이미_다른_공구가_있으면_보내지_않음(desk):
    desk.shelf.home("hammer", [B, C])
    desk.shelf.hung("wrench", [B])
    kind, why = hear(desk, "망치 걸어놔")[1]
    assert kind == "error" and "렌치" in why and desk.sent == []


def test_실제_모드에서는_동작을_알림(desk):
    desk.mode = "real"
    desk.shelf.home("wrench", [A])
    assert "tool_task가 켜져 있으면 확인 후 로봇이 움직입니다." in hear(desk, "렌치 걸어놔")[1][1]


def test_다른_말은_넘김(desk):
    assert hear(desk, "망치 줘") == (False, None) and desk.turns == []


def test_DB가_꺼지면_이유를_보이고_살아나면_다시_됨(desk):
    desk.shelf.places.on = False
    desk.shelf.look()
    assert desk.shelf.now == {"ok": False, "note": "DB에 연결하지 못했습니다."}
    for text in ("망치 걸어놔", "렌치는 2번에 걸어놔"):
        assert hear(desk, text) == (True, ("error", "DB에 연결하지 못했습니다."))
    assert hear(desk, "망치 줘") == (False, None)
    assert desk.sent == []
    with pytest.raises(PlaceError):
        desk.shelf.home("hammer", [B, C])
    desk.shelf.places.on = True
    desk.shelf.look()
    assert desk.shelf.now["ok"]


def test_DB_없이_켜도_됨(desk):
    empty = shelf.Shelf(desk)
    empty.look()
    assert not empty.now["ok"] and not empty.hear("글", "망치 걸어놔", lambda: NAMES)
    with pytest.raises(PlaceError):
        empty.home("hammer", [B])


def test_연습용은_거는_시늉만_함():
    link = FakeLink()
    assert link.send("return", "hammer") == 1 and "망치" in link.task


def test_3D_이름표에_번호와_자리가_나옴(desk):
    desk.shelf.home("hammer", [B, C])
    found, _ = hooks.read()
    assert sorted(t["text"] for t in hooks.numbered(found, desk.shelf.now)) == ["1번", "2, 3번 망치 자리"]


def test_가려진_공구는_순서만_알려_줌(desk):
    desk.shelf.now["blocks"] = [{"front": "wrench", "back": "hammer"}]
    desk.shelf.places.take_plan = lambda tool: [{"tool": "wrench"}, {"tool": tool}]
    assert hear(desk, "망치 줘") == (True, ("ask", "렌치를 먼저 치우고 망치를 꺼내야 해요."))
    assert hear(desk, "가위 줘") == (False, None)
    assert desk.sent == []


def test_오래된_기록과_가위():
    assert TOOLS["scissors"] == "가위"
    plan = [{"tool": "scissors"}, {"tool": "cutter", "recheck": True}, {"tool": "hammer"}]
    assert shelf.take_words(plan) == "위치를 다시 확인한 뒤 가위와 커터칼을 차례로 치우고 망치를 꺼내야 해요."
