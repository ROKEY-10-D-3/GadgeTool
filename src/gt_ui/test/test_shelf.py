"""걸이판 화면의 말과 버튼. DB 대신 기억만 하는 것을 넣는다. 규칙과 진짜 DB는 gt_task의 test_places.py가 본다."""
from types import SimpleNamespace

import pytest
from gt_task.places import EMPTY, FULL, Board, PlaceError, Places
from gt_ui import hooks, shelf
from gt_ui.links import FakeLink
from gt_ui.voice import TOOLS, Voice

NAMES = {label: {tool} for tool, label in TOOLS.items()}
A, B, C = "r2c9-10", "r2c15-16", "r2c17-18"


class Memory(Places):
    """state와 set_home, renumber, hung이 쓰는 만큼만 흉내 낸다."""

    def __init__(self):
        self.board, self.on = Board(), True
        self.kept = None
        self.no, self.homes, self.hangs = {i: n + 1 for n, i in enumerate(self.board.order)}, {}, {}

    def sync(self):
        return self.state()

    def state(self):
        if not self.on:
            raise PlaceError("DB에 연결하지 못했습니다.")
        return {"hooks": [{"id": i, "no": n, "row": self.board.hooks[i]["row"], "cols": self.board.hooks[i]["cols"], "state": FULL if any(i in h for h in self.hangs.values()) else EMPTY,
                           "tools": [{"tool": t} for t, h in self.hangs.items() if i in h]} for i, n in self.no.items()],
                "homes": {t: list(h) for t, h in self.homes.items() if h}, "lost": [], "lying": []}

    def save(self, by):
        self.kept = {"at": 0, "hooks": {h["id"]: {"state": h["state"], "tools": [t["tool"] for t in h["tools"]]} for h in self.state()["hooks"]}}

    def saved(self):
        return self.kept

    def take_plan(self, tool):
        return [{"tool": tool, "from": self.hangs.get(tool, [A]), "to": "table"}]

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
    desk.shelf.places.take_plan = lambda tool: [{"tool": "wrench"}, {"tool": tool}]
    assert hear(desk, "망치 줘") == (True, ("ask", "렌치를 먼저 치우고 망치를 꺼내야 해요."))
    desk.shelf.places.take_plan = lambda tool: [{"tool": tool, "from": []}]
    assert "이미 책상에" in hear(desk, "망치 왼쪽에 줘")[1][1]
    assert desk.sent == []


def test_오래된_기록과_가위():
    assert TOOLS["scissors"] == "가위"
    plan = [{"tool": "scissors"}, {"tool": "cutter", "recheck": True}, {"tool": "hammer"}]
    assert shelf.take_words(plan) == "위치를 다시 확인한 뒤 가위와 커터칼을 차례로 치우고 망치를 꺼내야 해요."


def test_후크를_보고_저장하고_비교함(desk):
    desk.shelf.hung("hammer", [B, C])
    assert "망치가 걸려" in hear(desk, "2번 후크 봐봐")[1][1] and desk.turns[-1][4:] == ("look", "", [B])
    assert hear(desk, "저장한 거랑 비교해줘")[1][0] == "error"
    assert hear(desk, "지금 거치대 상태 저장해놔")[1][1].startswith("지금 상태를 저장했어요.")
    assert "걸린 공구가 같아요" in hear(desk, "저장한 거랑 비교해줘")[1][1] and desk.shelf.now["saved"]["changes"] == []
    desk.shelf.hung("hammer", [])
    assert "망치가 2, 3번에서 없어졌어요" in hear(desk, "저장한 거랑 비교해줘")[1][1]
    assert desk.sent == []


def test_정리는_물어보고_응일_때만_보냄(desk, monkeypatch):
    desk.shelf.home("hammer", [B, C])
    for answer in ("아니", "가위 줘"):                            # 다른 말을 하면 물은 것은 잊는다
        assert hear(desk, "정리해줘")[1][0] == "ask"
        hear(desk, answer)
        assert hear(desk, "응") == (False, None) and desk.sent == []
    hear(desk, "정리해줘")
    monkeypatch.setattr(shelf.time, "monotonic", lambda: 1e12)     # 늦은 대답
    assert hear(desk, "응") == (False, None) and desk.sent == []
    monkeypatch.undo()
    hear(desk, "정리해줘")
    assert hear(desk, "응")[1][0] == "command" and desk.sent == [("return", "hammer")]
    assert hear(desk, "응") == (False, None) and len(desk.sent) == 1


def test_물은_사이에_다른_공구가_걸리면_보내지_않음(desk):
    desk.shelf.home("hammer", [B, C])
    hear(desk, "정리해줘")
    desk.shelf.hung("wrench", [B])
    assert hear(desk, "응")[1][0] == "error" and desk.sent == []


def test_취소한_뒤의_응은_무시함(desk):
    desk.shelf.home("hammer", [B, C])
    desk.say_command = lambda *a: None
    voice = Voice(desk)
    hear(desk, "정리해줘")
    assert voice.special("말", "취소") and hear(desk, "응") == (False, None) and desk.sent == []


@pytest.mark.parametrize("text", ["망치 걸어 놔", "망치 줘"])
def test_DB를_확인하는_사이에_멈추면_보내지_않음(desk, text):
    desk.shelf.look()
    desk.shelf.places.ready = lambda tool: desk.shelf.forget() or [2, 3]
    desk.shelf.places.take_plan = lambda tool: desk.shelf.forget() or [{"tool": tool, "from": [A]}]
    handled, turn = hear(desk, text)
    assert handled and "취소해서" in turn[1] and desk.sent == []
