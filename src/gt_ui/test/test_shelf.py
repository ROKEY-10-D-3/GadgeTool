"""걸이판 화면의 말과 버튼. DB 대신 기억만 하는 것을 넣는다. 규칙과 진짜 DB는 gt_task의 test_places.py가 본다."""
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gt_task.places import EMPTY, FULL, Board, PlaceError, Places
from gt_ui import hooks, shelf
from gt_ui.links import FakeLink
from gt_ui.voice import TOOLS, Voice
from gt_voice.advice import tool_names

NAMES = tool_names(TOOLS)
SCENE = Path(__file__).resolve().parents[2] / "gt_control/test/scene"
A, B, C = "r2c9-10", "r2c15-16", "r2c17-18"


class Memory(Places):
    """state와 set_home, renumber, hung이 쓰는 만큼만 흉내 낸다."""

    def __init__(self):
        self.board, self.on = Board(SCENE), True
        self.kept, self.lying, self.pairs = None, set(), []
        self.no, self.homes, self.hangs = {i: n + 1 for n, i in enumerate(self.board.order)}, {}, {}

    def sync(self):
        return self.state()

    def state(self):
        if not self.on:
            raise PlaceError("DB에 연결하지 못했습니다.")
        return {"hooks": [{"id": i, "no": n, "row": self.board.hooks[i]["row"], "cols": self.board.hooks[i]["cols"], "state": FULL if any(i in h for h in self.hangs.values()) else EMPTY,
                           "tools": [{"tool": t} for t, h in self.hangs.items() if i in h]} for i, n in self.no.items()],
                "homes": {t: list(h) for t, h in self.homes.items() if h}, "lost": [], "lying": [{"tool": t, "place": getattr(self, "spot", {}).get(t, "책상"), "seen_at": 0} for t in self.lying],
                "blocks": list(self.pairs)}

    def renumber(self, hook, no):
        for i, n in self.no.items():
            if n == no:
                self.no[i] = self.no[hook]
        self.no[hook] = no

    def looked(self):
        return getattr(self, "look", None)

    def chosen_hooks(self):
        return None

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

    def set_homes(self, homes, dropped=()):
        for t in dropped:
            self.homes.pop(t, None)
        self.homes.update(homes)

    def hung(self, tool, ids, by, at=None, *, front=False):
        self.lost(tool, [])
        self.hangs[tool] = ids

    def lost(self, tool, ids):
        self.hangs.pop(tool, None)
        self.lying.discard(tool)
        self.pairs = [p for p in self.pairs if tool not in (p["front"], p["back"])]

    def lies(self, tool, place, by):
        assert place in ("책상", "꽂이") and by == "사람"
        self.lost(tool, [])
        self.lying.add(tool)
        self.spot = {**getattr(self, "spot", {}), tool: place}

    def empty(self, hook):
        for t in list(self.hangs):
            if hook in self.hangs[t]:
                self.lost(t, [])

    def blocks(self, front, back, how, by):
        self.pairs.append(dict(front=front, back=back, how=how, by=by))


@pytest.fixture
def desk(monkeypatch):
    monkeypatch.setattr(shelf, "SCENE", SCENE)
    monkeypatch.setattr(shelf, "blocking", lambda tool, hung: [])
    out = SimpleNamespace(turns=[], sent=[], mode="fake", say=lambda *a: None)
    out.turn = lambda *a: out.turns.append(a)
    out.link = SimpleNamespace(send=lambda *a: out.sent.append(a) or 1)
    def send(how, text, action, tool):
        out.link.send(action, tool)
        out.turn(how, text, "command", action, tool)
    out.say_command = send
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
    assert hear(desk, "앞으로 망치는 3번에 걸어놔")[1] == ("command", "앞으로 망치는 2, 3번에 걸게요.")      # 걸칠 옆 후크는 스스로 찾는다
    assert desk.sent == [] and desk.shelf.now["homes"]["hammer"] == [B, C]           # 정할 때는 명령을 보내지 않는다
    assert hear(desk, "망치 보관해")[1][1].startswith("망치는 2, 3번에 걸칠게요.")
    assert desk.sent == [("return", "hammer")]


def test_말한_번호에는_이번에만_걺(desk):
    assert hear(desk, "망치 3번에 걸어줘")[1][1].startswith("망치는 2, 3번에 걸칠게요.")
    assert desk.sent == [("return", "hammer", [B, C])] and "hammer" not in desk.shelf.now["homes"]
    kind, why = hear(desk, "망치 1번에 걸어줘")[1]
    assert kind == "error" and why == "1번은 옆에 망치를 걸칠 후크가 없어요. 2, 3번은 비어 있어요." and len(desk.sent) == 1


def test_말한_방식이_달라도_묻지_않고_정한_방식으로_함(desk):
    desk.shelf.home("hammer", [B, C])
    assert hear(desk, "망치 꽂아줘")[1][1].startswith("망치는 거는 공구라 2, 3번에 걸칠게요.") and desk.sent == [("return", "hammer")]
    kind, why = hear(desk, "드라이버 꽂아줘")[1]
    assert kind == "error" and why == "드라이버는 꽂이에 꽂아 두는 공구인데 제가 아직 못 해요. 직접 꽂아 주세요." and len(desk.sent) == 1


def test_꽂이에_있는_것을_적고_말함(desk, monkeypatch):
    from gt_task import stand
    monkeypatch.setattr(stand, "slots", lambda folder: {1: None, 2: None})
    desk.shelf.look()
    assert desk.shelf.now["stand"] == [{"no": 1, "tool": "file"}, {"no": 2, "tool": "screwdriver"}]
    assert hear(desk, "꽂이에 뭐 있어?")[1][1] == "꽂이에 꽂혀 있다고 기록된 공구가 없어요."
    assert hear(desk, "드라이버 꽂이에 꽂혀 있어")[1] == ("ask", "드라이버가 꽂이에 꽂혀 있다고 기록할까요?")
    assert hear(desk, "응")[1] == ("command", "드라이버가 꽂이에 꽂혀 있다고 기록했어요.")
    assert hear(desk, "드라이버 어디 있어?")[1][1].startswith("드라이버는 꽂이에 꽂혀 있어요.")
    assert hear(desk, "꽂이에 뭐 있어?")[1][1].startswith("꽂이에 드라이버 있어요.")
    assert "드라이버" not in hear(desk, "정리해 줘")[1][1]                      # 제자리에 있다
    assert hear(desk, "망치 꽂이에 있어")[1] == ("error", "망치는 꽂이에 정해진 칸이 없어요.")
    with pytest.raises(PlaceError):
        desk.shelf.stands("hammer")
    assert desk.sent == [] and {"hammer", "screwdriver", "file"} <= set(desk.shelf.able()) and not {"pliers", "ruler", "cutter"} & set(desk.shelf.able())


def test_꽂이가_있으면_드라이버를_꽂고_뽑음(desk, monkeypatch):
    """꽂이 공구는 후크 기록이 없어도, 책상에 있다고 적혀 있어도 보낸다."""
    from gt_task import stand
    monkeypatch.setattr(stand, "slots", lambda folder: {1: None, 2: None})
    desk.shelf.lies("screwdriver")
    assert hear(desk, "드라이버 꽂아줘")[1][1].startswith("드라이버는 꽂이에 꽂아둘게요.")
    assert hear(desk, "드라이버 3번에 걸어줘")[1][1].startswith("드라이버는 꽂는 공구라 꽂이에 꽂아둘게요.")
    assert hear(desk, "드라이버 줘")[1][1].startswith("꽂이에서 드라이버를 뽑아 올게요.")
    assert desk.sent == [("return", "screwdriver"), ("return", "screwdriver"), ("deliver", "screwdriver")]
    assert hear(desk, "커터칼 꽂아줘")[1][0] == "error" and len(desk.sent) == 3


def test_자리가_없으면_빈_후크를_알리고_이번에만_걺(desk):
    kind, said = hear(desk, "렌치 걸어줘")[1]
    assert kind == "command" and said.startswith("렌치는 정한 자리가 없어서 비어 있는 ")
    assert len(desk.sent[0][2]) == 1 and not desk.shelf.now["homes"]


def test_아니라고_하면_멈추거나_자리를_바꿈(desk):
    hear(desk, "렌치 1번에 걸어줘")
    assert hear(desk, "아니, 2번에 걸어")[1][1].startswith("렌치는 2번에 걸어둘게요.") and desk.sent[-1] == ("return", "wrench", [B])
    hear(desk, "아니")
    assert desk.sent[-1] == ("cancel", "")
    assert hear(desk, "아니") == (False, None)                    # 한 번만 멈춘다


def test_이미_다른_공구가_있으면_보내지_않음(desk):
    desk.shelf.home("hammer", [B, C])
    desk.shelf.hung("wrench", [B])
    kind, why = hear(desk, "망치 걸어놔")[1]
    assert kind == "error" and "렌치" in why and desk.sent == []


def test_실제_모드에서는_동작을_알림(desk):
    desk.mode = "real"
    desk.shelf.home("wrench", [A])
    assert "로봇이 움직이니 떨어져 주세요." in hear(desk, "렌치 걸어놔")[1][1]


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
    found, _ = hooks.read(SCENE)
    assert sorted(t["text"] for t in hooks.numbered(found, desk.shelf.now)) == ["1번", "2, 3번 망치 자리"]


def test_책상에_있으면_보내지_않음(desk):
    desk.shelf.places.take_plan = lambda tool: [{"tool": tool, "from": []}]
    assert "이미 책상에" in hear(desk, "망치 왼쪽에 줘")[1][1]
    assert desk.sent == []


def test_오래된_기록과_직각자():
    assert TOOLS["square"] == "직각자"
    plan = [{"tool": "square"}, {"tool": "cutter", "recheck": True}, {"tool": "hammer"}]
    assert shelf.take_words(plan) == "위치를 다시 확인한 뒤 직각자와 커터칼을 차례로 치우고 망치를 꺼내야 해요."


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
    desk.shelf.places.homes["hammer"] = [B, C]
    desk.shelf.look()
    desk.shelf.places.ready = lambda tool: desk.shelf.forget() or [2, 3]
    desk.shelf.places.take_plan = lambda tool: desk.shelf.forget() or [{"tool": tool, "from": [A]}]
    handled, turn = hear(desk, text)
    assert handled and "취소해서" in turn[1] and desk.sent == []


def test_기록은_묻고_한번만_씀(desk):
    s = desk.shelf
    for text in ("망치 2, 3번에 걸려 있어", "렌치가 망치 앞에 있어", "3번 비었어", "망치는 책상에 있어", "망치 치웠어"):
        before = s.places.state()
        kind, question = hear(desk, text)[1]
        assert kind == "ask" and s.places.state() == before
        if text.startswith("망치 2"):
            assert question == "망치가 2, 3번에 걸려 있다고 기록할까요?"
        if text == "3번 비었어":
            assert "망치" in question
        assert hear(desk, "응")[1][0] == "command"
        assert hear(desk, "응") == (False, None)
        assert "이미" in hear(desk, text)[1][1] and s.asked is None
    assert desk.sent == [] and not s.now["lying"] and not s.now["blocks"]


def test_기록과_정리_질문을_섞지_않음(desk):
    s = desk.shelf
    s.home("hammer", [B, C])
    hear(desk, "정리해줘")
    hear(desk, "망치는 책상에 있어")
    hear(desk, "응")
    assert s.places.lying == {"hammer"} and not desk.sent
    for other in ("3번에 뭐 있어", "아니", "모르는 말", "멈춰", "취소"):
        hear(desk, "망치 치웠어")
        hear(desk, other)
        assert not hear(desk, "응")[0] and s.places.lying
    hear(desk, "망치 2, 3번에 걸려 있어")
    s.number(A, 2)
    assert hear(desk, "응")[1][0] == "error" and not s.places.hangs


def prepared(s):
    until = time.monotonic() + 2
    while s.busy and time.monotonic() < until:
        time.sleep(.005)
    assert not s.busy


@pytest.mark.parametrize("text, action, side, target", [
    ("망치 줘", "deliver", "오른쪽", "가운데"), ("망치 왼쪽에 줘", "deliver_left", "오른쪽", "왼쪽"),
    ("망치 오른쪽에 줘", "deliver_right", "왼쪽", "오른쪽")])
def test_가림은_먼저_묻고_원래_명령만_한번(desk, monkeypatch, text, action, side, target):
    s = desk.shelf
    monkeypatch.setattr(shelf, "blocking", lambda tool, hung: ["wrench"] if tool == "hammer" else [])
    s.hung("hammer", [B, C])
    s.hung("wrench", [A])
    prepared(s)
    assert hear(desk, text)[1] == ("ask", f"렌치가 망치를 가리고 있어요. 렌치를 책상 {side}에 먼저 놓고 망치를 {target}에 드릴까요?")
    assert not desk.sent
    hear(desk, "응")
    hear(desk, "응")
    assert desk.sent == [(action, "hammer")]


def test_사람이_알린_앞_공구가_바뀌거나_겹치면_거절(desk):
    s = desk.shelf
    s.hung("hammer", [B, C])
    s.hung("wrench", [A])
    prepared(s)
    plan = [{"tool": "hammer", "from": [B, C]}]
    s.places.take_plan = lambda tool: plan
    plan.insert(0, {"tool": "wrench", "from": [A]})
    assert hear(desk, "망치 줘")[1][0] == "ask"
    plan.pop(0)
    assert hear(desk, "응")[1][0] == "error"
    s.hung("wrench", [B], front=True)
    assert "겹쳐" in hear(desk, "망치 줘")[1][1] and not desk.sent
    prepared(s)


def test_계산하는_동안_다른_말과_멈춤_배치_변경(desk, monkeypatch):
    s = desk.shelf
    started, finish = threading.Event(), threading.Event()

    def slow(tool, hung):
        started.set()
        finish.wait(2)
        return ["wrench"]

    monkeypatch.setattr(shelf, "blocking", slow)
    s.hung("hammer", [B, C])
    s.hung("wrench", [A])
    assert started.wait(1)
    try:
        assert "확인 중" in hear(desk, "망치 줘")[1][1]
        assert "렌치" in hear(desk, "1번에 뭐 있어")[1][1]
        assert Voice(desk).special("말", "멈춰")
        s.gone("wrench")
        assert not finish.is_set() and s.busy
    finally:
        finish.set()
    prepared(s)
    assert not s.paths and not hear(desk, "망치 줘")[0] and desk.sent == [("stop", "")]


def test_설정이_없으면_기존_명령으로_넘김(desk, monkeypatch):
    def missing(tool, hung):
        raise FileNotFoundError()

    monkeypatch.setattr(shelf, "blocking", missing)
    s = desk.shelf
    s.hung("hammer", [B, C])
    s.hung("wrench", [A])
    prepared(s)
    assert hear(desk, "망치 줘") == (False, None)


def test_두_가림을_합치고_같은_공구는_한번만_셈(desk, monkeypatch):
    s = desk.shelf
    monkeypatch.setattr(shelf, "blocking", lambda tool, hung: ["wrench"] if tool == "hammer" else [])
    s.hung("hammer", [B])
    s.hung("wrench", [A])
    s.hung("saw", [C])
    prepared(s)
    plan = [{"tool": "saw", "from": [C]}, {"tool": "hammer", "from": [B]}]
    s.places.take_plan = lambda tool: plan
    assert "둘 이상" in hear(desk, "망치 줘")[1][1] and s.asked is None
    plan[0] = {"tool": "wrench", "from": [A]}
    assert hear(desk, "망치 줘")[1][0] == "ask"
    s.places.take_plan = lambda tool: s.forget() or plan
    assert "취소해서" in hear(desk, "응")[1][1] and not desk.sent


def test_대답_전_배치가_바뀌면_다시_계산(desk, monkeypatch):
    s = desk.shelf
    calls = []

    def blocking(tool, hung):
        calls.append(tool)
        return ["wrench"] if tool == "hammer" and hung["wrench"] == [A] else []

    monkeypatch.setattr(shelf, "blocking", blocking)
    s.hung("hammer", [B])
    s.hung("wrench", [A])
    prepared(s)
    s.look()
    assert hear(desk, "망치 줘")[1][0] == "ask"
    s.hung("wrench", [C])
    prepared(s)
    assert hear(desk, "응")[1][0] == "error" and not desk.sent
    assert calls.count("hammer") == 2 and not hear(desk, "망치 줘")[0]


def test_계산에서_길이_없으면_거절(desk, monkeypatch):
    def blocked(tool, hung):
        raise PlaceError("길이 없어요.")

    monkeypatch.setattr(shelf, "blocking", blocked)
    desk.shelf.hung("hammer", [B, C])
    desk.shelf.hung("wrench", [A])
    prepared(desk.shelf)
    assert hear(desk, "망치 줘")[1] == ("error", "길이 없어요.") and not desk.sent


def test_기록은_20초가_되거나_도중에_취소하면_쓰지_않음(desk, monkeypatch):
    s = desk.shelf
    now = 100
    monkeypatch.setattr(shelf.time, "monotonic", lambda: now)
    for answer in ("걸어줘", "아니", "응"):              # 걸어줘는 걸까요?의 대답이다
        hear(desk, "망치는 책상에 있어")
        if answer == "응":
            now += 20
        hear(desk, answer)
        assert not s.places.lying and not s.asked
    hear(desk, "렌치는 책상에 있어")
    hear(desk, "네")
    assert "wrench" in s.places.lying
    hear(desk, "망치는 책상에 있어")
    read = s.places.state
    s.places.state = lambda: s.forget() or read()
    assert "취소해서" in hear(desk, "응")[1][1] and "hammer" not in s.places.lying


def test_전달_확인_중에_두번째_응이_와도_한번만_처리(desk):
    s = desk.shelf
    s.hung("hammer", [B, C])
    s.hung("wrench", [A])
    prepared(s)
    plan = [{"tool": "wrench", "from": [A]}, {"tool": "hammer", "from": [B, C]}]
    s.places.take_plan = lambda tool: plan
    assert hear(desk, "망치 줘")[1][0] == "ask"

    def check(tool):
        assert not hear(desk, "응")[0]
        return plan

    s.places.take_plan = check
    assert "취소해서" in hear(desk, "응")[1][1] and not desk.sent and not s.asked


@pytest.fixture
def editor(desk, tmp_path, monkeypatch):
    import shutil
    from gt_ui.space3d import Space3D

    for name in ("hooks.json", "scene.json"):
        shutil.copy(SCENE / name, tmp_path)
    monkeypatch.setattr(hooks, "FOLDER", tmp_path)
    desk.space = Space3D(desk)
    s = desk.shelf
    db = s.places
    db.board = Board(tmp_path)
    db.homes["wrench"] = [A]
    db.no[A] = 8
    s.look()
    return s, tmp_path / "hooks.json"


def items(s):
    return [dict(id=i, row=h["row"], cols=h["cols"], kind=h["kind"]) for i, h in s.places.board.hooks.items()]


@pytest.mark.parametrize("remove", [True, False])
def test_걸린_후크는_옮기거나_빼지_않음(editor, remove):
    s, path = editor
    before = path.read_bytes()
    s.places.hangs["wrench"] = [A]       # 화면을 연 뒤에 바뀐 기록
    rows = [h for h in items(s) if h["id"] != A]
    if not remove:
        rows.append(dict(id=A, row=1, cols=[1, 2], kind="straight"))
    with pytest.raises(PlaceError, match="치우고"):
        s.edit_hooks(s.now["version"], rows)
    assert path.read_bytes() == before


def test_확인하는_동안_파일이_바뀜(editor):
    s, path = editor
    changed = path.read_bytes() + b" "
    path.write_bytes(changed)
    with pytest.raises(PlaceError, match="바뀌"):
        s.edit_hooks(s.now["version"], [])
    assert path.read_bytes() == changed and not list(path.parent.glob("*.bak"))


@pytest.mark.parametrize("fail", [True, False])
def test_후크를_한번에_저장하고_DB를_다시_맞춤(editor, fail):
    s, path = editor
    db = s.places
    before, old = path.read_bytes(), db.board
    s.paths = {"hammer": ["wrench"]}
    rows = [dict(id=A, row=1, cols=[1, 2], kind="straight"), dict(id=B, row=2, cols=[15, 16], kind="straight"),
            dict(id=None, row=19, cols=[18, 19], kind="bent")]
    moved, added = "r1c1-2", "r19c18-19"

    def sync(edit):
        if fail:
            raise PlaceError("DB 연결 끊김")
        assert edit["moves"] == [{"src": A, "dest": moved}]
        assert edit["numbers"] == {moved: 8, B: 2}
        db.no = {**edit["numbers"], added: 1}
        db.homes["wrench"] = [edit["moves"][0]["dest"]]
        return db.state()

    db.sync = sync
    note = s.edit_hooks(old.version, rows)
    if fail:
        assert "파일은 저장" in note and "DB" in note and s.now["retry"]
        fail = False
        s.look()
    else:
        assert not note
    assert db.board is not old and db.board.order == [moved, B, added]
    assert db.board.hooks[B]["shape"][2] == "straight"
    assert s.now["homes"]["wrench"] == [moved] and s.now["version"] != old.version
    assert not s.paths and s.desk.space.found[0].row == 1
    backup, = path.parent.glob("*.bak")
    assert backup.read_bytes() == before
    with pytest.raises(PlaceError, match="바뀌"):
        s.edit_hooks(old.version, [])


def test_걸린_곳이_같아도_가림을_다시_계산함(editor, monkeypatch):
    s, _ = editor
    s.places.hangs = {"wrench": [A], "hammer": [B]}
    s.look()
    prepared(s)
    assert s.paths["hammer"] == []
    monkeypatch.setattr(shelf, "blocking", lambda tool, hung: ["wrench"] if tool == "hammer" else [])
    s.places.sync = lambda edit: s.places.state()
    rows = items(s)
    next(h for h in rows if h["id"] == C)["kind"] = "straight"
    assert not s.edit_hooks(s.now["version"], rows)
    prepared(s)
    assert s.paths["hammer"] == ["wrench"]


def test_저장하면_기준으로_삼을지_묻고_응일_때만_바꿈(desk):
    s = desk.shelf
    s.home("wrench", [B])
    s.hung("hammer", [B, C])
    kind, text = hear(desk, "지금 배치를 기준으로 저장해")[1]
    assert kind == "ask" and "렌치 자리는 지워져요" in text and s.places.kept and s.places.homes == {"wrench": [B]}
    hear(desk, "아니")
    assert not hear(desk, "응")[0] and s.places.homes == {"wrench": [B]}
    hear(desk, "지금 배치를 기준으로 저장해")
    s.hung("hammer", [])                                             # 묻는 사이에 바뀌면 쓰지 않는다
    assert hear(desk, "응")[1][0] == "error" and s.places.homes == {"wrench": [B]}
    s.hung("hammer", [B, C])
    hear(desk, "지금 배치를 기준으로 저장해")
    assert hear(desk, "응")[1][0] == "command" and s.places.homes == {"hammer": [B, C]}
    assert "기준 배치와 같아요" in hear(desk, "지금 배치를 기준으로 저장해")[1][1] and desk.sent == []


def test_자리_없는_공구는_물은_빈_후크에_검(desk):
    s = desk.shelf
    s.lies("wrench")
    assert "자리로 정하고" in hear(desk, "정리해")[1][1] and not s.places.homes
    spot = s.asked[2][1]
    s.hung("saw", spot)                                              # 그 사이 찼으면 자리도 정하지 않는다
    assert hear(desk, "응")[1][0] == "error" and not s.places.homes and desk.sent == []
    s.hung("saw", [])
    hear(desk, "정리해")
    s.places.ready = lambda tool: [1]
    assert hear(desk, "응")[1][0] == "command" and s.places.homes == {"wrench": spot} and desk.sent == [("return", "wrench")]


def test_그사이_기록이_바뀌었으면_고치지_않음(desk):
    from gt_ui.server import edit
    desk.shelf.look()
    seen = desk.shelf.now["mark"]
    desk.shelf.places.hangs["wrench"] = [B]              # 다른 노트북이 고쳤다
    with pytest.raises(PlaceError, match="다시 골라"):
        edit(desk.shelf, {"type": "home", "tool": "hammer", "hooks": [A], "mark": seen})
    assert desk.shelf.now["mark"] != seen                # 바로 새 기록을 보인다
    edit(desk.shelf, {"type": "home", "tool": "wrench", "hooks": [B], "mark": desk.shelf.now["mark"]})
    assert desk.shelf.places.homes["wrench"] == [B]


def test_되묻는_말은_대답이_아님(monkeypatch):
    """"걸어줘?"를 "응"으로 들으면 자리를 저장하고 로봇이 움직인다."""
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock
    from gt_ui import shelf as s
    for text, hung in (("걸어줘?", 0), ("그래?", 0), ("걸어줘", 1)):
        desk = SimpleNamespace(places=Mock(), now={"ok": True, "hooks": []}, last=(0.0, ""), hang=Mock(), desk=Mock(),
                               next_turn=lambda: ((time.monotonic() + 9, "return", "hammer"), 0))
        s.Shelf.hear(desk, "글", text, lambda: {"망치": {"hammer"}})
        assert desk.hang.call_count == hung


def test_걸이판을_보라는_말만_로봇에_보냄(desk):
    hear(desk, "걸이대 상태 알려줘")
    assert not desk.sent
    hear(desk, "작업판 확인해 봐")
    hear(desk, "하이 가제툴, 걸이대 확인해 봐")
    assert [tuple(s[:2]) for s in desk.sent] == [("check", "")] * 2


def test_위치_기록이_없으면_거절하지_않고_찾아보게_함(desk):
    from gt_task.places import NoRecord
    s = desk.shelf

    def unknown(tool):
        raise NoRecord("위치를 모릅니다.")
    s.places.take_plan = unknown
    kind, answer = hear(desk, "망치 줘")[1]
    assert kind == "command" and "걸이판에서 망치를 찾아볼게요" in answer and desk.sent == [("deliver", "hammer")]
    kind, answer = hear(desk, "롱노즈 줘")[1]
    assert kind == "error" and "아직 걸이판에서 빼지 못해요" in answer and len(desk.sent) == 1


@pytest.mark.parametrize("old", [True, False])
def test_책상에_있다는_기록이_오래됐으면_찾아봄(desk, old):
    desk.shelf.places.take_plan = lambda tool: [{"tool": tool, "from": [], "to": "table", **({"recheck": True} if old else {})}]
    kind, answer = hear(desk, "망치 줘")[1]
    assert (kind, bool(desk.sent)) == (("command", True) if old else ("error", False)) and ("찾아볼게요" in answer) is old


def test_받을_노드가_없으면_찾아본다고만_하지_않음(desk):
    from gt_task.places import NoRecord
    desk.shelf.places.take_plan = Mock(side_effect=NoRecord("위치를 모릅니다."))
    desk.mode, desk.link.listeners = "real", lambda: 0
    assert "꺼져 있으면 로봇은 움직이지 않아요" in hear(desk, "망치 줘")[1][1]


@pytest.mark.parametrize("text", ["책상 정리해 줘", "공구 전부 정리해줘", "책상 공구 전부 정리해 줘"])
def test_책상_정리는_로봇에_맡긴다(desk, text):
    kind, words = hear(desk, text)[1][:2]
    assert kind == "command" and "하나씩 정리할게요" in words and desk.sent == [("return", "")]
    assert hear(desk, "응") == (False, None) and len(desk.sent) == 1


def rack_copy(desk, monkeypatch, tmp_path, look):
    """실제 파일 대신 복사본을 고치게 한다."""
    import shutil
    for f in Path(SCENE).glob("*.json"):
        shutil.copy(f, tmp_path / f.name)
    db = desk.shelf.places
    db.board = Board(tmp_path)
    desk.space = SimpleNamespace(load_hooks=lambda: None)
    def sync(edit=None):
        if edit:
            db.no = dict(edit["numbers"])
        return db.state()
    monkeypatch.setattr(db, "sync", sync)
    db.look = dict(dict(at=time.time(), gone=[], new=[], hidden=[]), **look)
    return lambda: [(h["row"], h["cols"][0], h["type"]) for h in json.loads((tmp_path / "hooks.json").read_text())["hooks"]]


def test_본_후크를_물어보고_저장함(desk, monkeypatch, tmp_path):
    rows = rack_copy(desk, monkeypatch, tmp_path, {})
    before, db = rows(), desk.shelf.places
    r, c, kind = before[0]
    db.look["gone"], db.look["new"] = [f"r{r}c{c}-{c + 1}"], [f"r{r}c{c + 1}-{c + 2}", "r15c2-3"]
    how, words = hear(desk, "이대로 저장해")[1]
    assert how == "ask" and "이대로 바꿀까요?" in words and rows() == before          # 답하기 전에는 그대로다
    how, words = hear(desk, "응")[1]
    assert how == "command" and "저장했어요" in words
    assert sorted(rows()) == sorted([(r, c + 1, kind), *before[1:], (15, 2, "bent")])
    assert [h["no"] for h in sorted(desk.shelf.now["hooks"], key=lambda h: (h["row"], h["cols"][0]))] == [*range(1, len(before) + 2)]


@pytest.mark.parametrize("look, says", [({"hidden": ["wrench"], "new": ["r15c2-3"]}, "가려"), ({"at": 0, "new": ["r15c2-3"]}, "지금 상태를 저장"), ({}, "지금 상태를 저장")])
def test_모르거나_오래됐거나_같으면_후크를_바꾸지_않음(desk, monkeypatch, tmp_path, look, says):
    rows = rack_copy(desk, monkeypatch, tmp_path, look)
    before = rows()
    assert says in hear(desk, "이대로 저장해")[1][1]
    hear(desk, "응")
    assert rows() == before


def test_후크를_바꿀지_물었을_때_아니라고_하면_그대로(desk, monkeypatch, tmp_path):
    rows = rack_copy(desk, monkeypatch, tmp_path, {"new": ["r15c2-3"]})
    before = rows()
    assert hear(desk, "이대로 저장해")[1][0] == "ask"
    hear(desk, "아니")
    assert rows() == before
