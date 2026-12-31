"""걸이판 전체에 관한 말과 대답. DB는 쓰지 않는다."""
import time
from pathlib import Path

import pytest
from gt_task import places, rack_words as r
from gt_task.places import EMPTY, FULL, UNKNOWN, Board

BOARD = Board(Path(__file__).resolve().parents[2] / "gt_control/test/scene")
A, B, C = BOARD.order
ALIASES = {"망치": {"hammer"}, "커터칼": {"cutter"}, "칼": {"cutter"}}


def rack(*hooks, homes=None, lying=()):
    """hooks는 1번부터 (상태, 걸린 공구들)"""
    return {"hooks": [{"id": i, "no": n + 1, "state": s, "tools": [{"tool": t} for t in tools], "checked_at": time.time() if s != UNKNOWN else None}
                      for n, (i, (s, tools)) in enumerate(zip(BOARD.order, hooks))],
            "homes": homes or {}, "lying": [{"tool": t, "place": "책상", "seen_at": time.time()} for t in lying]}


@pytest.mark.parametrize("text, want", [
    ("2번 후크 봐봐", ("look", [2])), ("23번 후크 확인해줘", ("look", [2, 3])), ("이번 후크 봐줘", ("look", [2])), ("1번 비었어?", ("look", [1])),
    ("지금 후크에 뭐 걸려있는지 확인해봐", ("list", [])), ("거치대 상태 알려줘", ("list", [])), ("뭐 걸려 있어?", ("list", [])),
    ("지금 거치대 상태를 저장해놔", ("save", [])), ("이대로 기억해 놔", ("save", [])),
    ("저장한 거랑 비교해줘", ("diff", [])), ("거치대 뭐 바뀌었어?", ("diff", [])),
    ("정리해줘", ("tidy", "home")), ("공구 전부 제자리에 정리해줘", ("tidy", "home")), ("아까 상태대로 정리해줘", ("tidy", "saved")),
    ("다 끝났어 정리해줘", ("tidy", "home")), ("작업 끝났어, 정리해 줘", ("tidy", "home")),
    ("작업은 다 끝났어, 정리해줘", ("tidy", "home")), ("일 다 끝났어 정리해줘", ("tidy", "home")), ("작업 끝났으니 정리해줘", ("tidy", "home")),
    ("이제 정리해", ("tidy", "home")), ("공구 정리해줘", ("tidy", "home")),
    *((f"{name} {ask}", ("check", [])) for name in ("걸이대", "걸이판", "거치대", "타공판", "작업대", "작업판", "공구 걸이", "공구대") for ask in ("확인해 봐", "스캔해", "점검해 줘", "한번 보고 와")),
    ("가서 걸이대 확인해 줄래?", ("check", [])), ("작업판에 뭐 걸려 있어?", ("list", [])), ("걸이대 상태 알려줘", ("list", [])), ("작업대 정리해줘", ("tidy", "home")),
    ("걸이대 상태 저장해", ("save", [])), ("걸이대 확인해?", ("list", [])), ("망치 어디 있어?", ("where", "hammer")), ("커터칼 어디 있는지 알려줘", ("where", "cutter"))])
def test_알아듣는_말(text, want):
    assert r.understand(text, ALIASES, {1, 2, 3}) == want


@pytest.mark.parametrize("text", ["망치 줘", "망치 걸어놔", "커터칼 정리해줘", "망치 2번에 걸어놔", "봐봐", "오늘 회의 정리해줘", "멈춰", "이거 자를 거야",
                                  "다 끝났어 가위 정리해줘", "정리하지 마", "정리 안 해도 돼", "정리해야 하나?", "이제 정리해?", "다 끝났어, 이제 정리해?!",
                                  "2번 후크 보지 마", "확인해 봐", "걸이대 확인했어?", "걸이대 확인하지 마", "작업대 위에 놔줘", "망치 확인해 봐", "뭐 있어", "", "뭐가" * 100])
def test_다른_말은_넘김(text):
    assert r.understand(text, ALIASES, {1, 2, 3}) is None


def test_공구를_말하면_그것만_반납():
    text = "망치 정리해줘"
    assert r.understand(text, ALIASES, {1, 2, 3}) is None
    assert places.understand(text, ALIASES, {1, 2, 3}) == ("return", "hammer", [])


def test_몽키가_둘이면_어디_있는지도_되물음():
    black, blue = "monkey_wrench", "monkey_wrench_blue"
    aliases = {"몽키": {black, blue}, "검은몽키": {black}, "파란몽키": {blue}}
    kind, ask = r.understand("몽키 어디 있어?", aliases, {1})
    assert kind == "ask" and "검은 몽키" in ask and "파란 몽키" in ask
    assert r.understand("파란 몽키 어디 있어?", aliases, {1}) == ("where", blue)


def test_없는_번호():
    assert r.understand("7번 후크 봐봐", ALIASES, {1, 2, 3})[0] == "ask"


def test_모르는_것은_모른다고_함():
    state = rack((EMPTY, []), (FULL, ["hammer"]), (UNKNOWN, []))
    assert r.look(state, [1]).startswith("1번은 비어 있어요. ") and "다를 수" not in r.look(state, [1])
    assert r.look(state, [2]).startswith("2번에는 망치가 걸려 있어요.")
    assert "아직 몰라요" in r.look(state, [3]) and "확인했어요" not in r.look(state, [3])
    text = r.everything(state)
    assert all(w in text for w in ("망치는 2번에 걸려", "1번은 비어", "3번은 아직"))
    state["hooks"][0]["checked_at"] -= 3600
    assert "다를 수 있어요" in r.look(state, [1])
    assert "2번에 걸려" in r.where(state, "hammer") and "몰라요" in r.where(state, "saw")


def test_확인하지_못한_후크의_공구는_단정하지_않음():
    text = r.everything(rack((UNKNOWN, ["wrench"]), (FULL, ["hammer"]), (EMPTY, [])))
    assert "렌치는 전에 1번에 있었는데" in text and "망치는 2번에 걸려" in text and "렌치는 1번" not in text
    assert "전에 1번에 있었는데" in r.where(rack((UNKNOWN, ["wrench"])), "wrench")
    assert "망치는 전에 1, 2번" in r.everything(rack((FULL, ["hammer"]), (UNKNOWN, ["hammer"])))


def test_달라진_것():
    saved = {"at": 1, "hooks": {A: {"state": FULL, "tools": ["wrench"]}, B: {"state": FULL, "tools": ["hammer"]}, C: {"state": FULL, "tools": ["hammer"]}}}
    assert r.changes(saved, rack((FULL, ["wrench"]), (FULL, ["hammer"]), (FULL, ["hammer"]))) == []
    assert r.changes(saved, rack((EMPTY, []), (UNKNOWN, []), (UNKNOWN, []))) == ["망치가 2, 3번에 아직 있는지 몰라요.", "렌치가 1번에서 없어졌어요."]
    assert r.changes(saved, rack((FULL, ["saw"]), (FULL, ["wrench"]), (EMPTY, []))) == [
        "망치가 2, 3번에서 없어졌어요.", "톱이 1번에 새로 걸렸어요.", "렌치가 1번에서 2번으로 옮겨졌어요."]
    saved["hooks"]["r9c1-2"] = {"state": FULL, "tools": ["saw"]}                    # 그 뒤에 뺀 후크
    assert r.changes(saved, rack((FULL, ["wrench"]), (FULL, ["hammer"]), (FULL, ["hammer"]))) == ["톱이 뺀 후크에서 없어졌어요."]


def test_정리할_것():
    homes = {"hammer": [B, C], "wrench": [A]}
    state = rack((UNKNOWN, []), (EMPTY, []), (EMPTY, []), homes=homes, lying=["wrench", "cutter"])
    steps = r.tidy(state, BOARD, homes)
    assert [(s["tool"], bool(s["why"])) for s in steps] == [("hammer", False), ("wrench", False), ("cutter", True)]
    text, tool = r.tidy_words(state, steps)
    assert tool == "hammer" and "2, 3번에 걸까요?" in text and "다음은 렌치" in text and "커터칼은 직접" in text
    for hook in (EMPTY, ["wrench"]), (FULL, []):                                    # 자리가 비지 않았으면 묻지 않는다
        now = rack((EMPTY, []), (FULL, hook[1]), (EMPTY, []), homes=homes)
        assert r.tidy_words(now, r.tidy(now, BOARD, {"hammer": [B, C]}))[1] == ""
    now = rack((EMPTY, []), (EMPTY, []), (EMPTY, []), homes={"hammer": []})          # 저장한 곳이 지금 자리와 다르다
    assert "달라요" in r.tidy(now, BOARD, {"hammer": [B, C]})[0]["why"]
    done = rack((FULL, ["wrench"]), (FULL, ["hammer"]), (FULL, ["hammer"]), homes=homes)
    assert r.tidy_words(done, r.tidy(done, BOARD, homes)) == ("모두 제자리에 있어요.", "")
    assert "정해 둔 자리가 아직" in r.tidy_words(rack(), [])[0]


def test_치수가_없으면_직접_정리():
    state = rack((EMPTY, []), homes={"saw": [A]})
    text, tool = r.tidy_words(state, r.tidy(state, BOARD, state["homes"]))
    assert not tool and "톱은 직접 정리해 주세요" in text


def test_확인하지_못한_후크는_공구를_본_때로_말함():
    state = rack((UNKNOWN, ["hammer"]), (EMPTY, []), (FULL, []))
    state["hooks"][0].update(checked_at=time.time(), tools=[{"tool": "hammer", "seen_at": time.time() - 7200}])
    assert "확인하지 못했어요" in r.look(state, [1]) and "다를 수 있어요" in r.look(state, [1])
    assert "다를 수 있어요" in r.where(state, "hammer") and "다를 수 있어요" in r.everything(state)


def test_저장한_뒤_생긴_것도_알림():
    saved = {"at": 1, "hooks": {i: {"state": EMPTY, "tools": []} for i in (A, B, C)}}
    state = rack((FULL, []), (EMPTY, []), (EMPTY, []))
    assert r.changes(saved, state) == ["1번에 모르는 물건이 있어요."]
    assert "모르는 물건" in r.tidy_words(state, r.tidy(state, BOARD, {}))[0]
    state = rack((FULL, ["wrench"]), (EMPTY, []), (EMPTY, []), homes={"hammer": [B, C]})
    assert [s["tool"] for s in r.tidy(state, BOARD, {})] == ["wrench"]


@pytest.mark.parametrize("text, want", [
    ("망치 2, 3번에 걸려 있어", ("hung", ("hammer", [2, 3]))),
    ("망치는 2번하고 3번에 걸려 있어요", ("hung", ("hammer", [2, 3]))),
    ("망치는 책상에 있어", ("lies", "hammer")), ("3번 비었어", ("empty", 3)),
    ("커터칼이 망치 앞에 있어", ("front", ("cutter", "hammer"))), ("칼 치웠어", ("gone", "cutter")),
    ("3번에 뭐 있어", ("look", [3])), ("망치 2번에 걸려 있어?", ("where", "hammer")),
    ("망치 3번에 걸려 있을걸", None), ("망치 치워 줘", None), ("망치 2번에 걸어 놔", None),
    ("칼이 다른 망치 앞에 있어", None), ("망치 치웠어 아니야", None)])
def test_알려_주는_말(text, want):
    assert r.understand(text, ALIASES, {1, 2, 3}) == want


def test_모르는_공구나_번호를_추측하지_않음():
    assert r.understand("칼 치웠어", {"칼": {"saw", "cutter"}}, {1}) is None
    for text in ("7번 비었어", "망치 7번에 걸려 있어", "망치가 망치 앞에 있어"):
        assert r.understand(text, ALIASES, {1})[0] == "ask"


@pytest.mark.parametrize("text, want", [
    ("지금 배치를 기준으로 저장해", ("save", [])), ("기준 배치로 저장해 줘", ("save", [])), ("지금 걸이판 상태로 저장해", ("save", [])),
    ("기준 배치대로 정리해", ("tidy", "home")), ("지금 걸이판 상태로 저장해?", ("save", [])), ("기준으로 저장하지 마", None)])
def test_기준_배치라는_말(text, want):
    assert r.understand(text, ALIASES, {1, 2, 3}) == want


def test_기준_배치는_후크_둘에_공구_하나는_되고_하나에_둘은_안_됨():
    state = rack((EMPTY, []), (FULL, ["hammer"]), (FULL, ["hammer"]), homes={"wrench": [B], "saw": [A]})
    assert r.baseline(state, BOARD) == ({"hammer": [B, C]}, ["wrench"])             # 걸려 있지 않은 톱의 자리는 남긴다
    state["homes"] = {"hammer": [C, B]}
    assert r.baseline(state, BOARD) == ({}, [])
    for bad, why in ((rack((FULL, ["wrench", "saw"])), "겹쳐"), (rack((EMPTY, [])), "없어"), (rack((FULL, ["hammer"])), "자리로 정할 수 없어요")):
        with pytest.raises(places.PlaceError, match=why):
            r.baseline(bad, BOARD)


def test_자리_없는_공구는_빈_후크로():
    ways = [i[0] for i, _, _ in BOARD.choices("wrench")]
    state = rack((EMPTY, []), (EMPTY, []), (EMPTY, []), lying=["wrench", "cutter"])
    wrench, cutter = r.tidy(state, BOARD, {})
    assert wrench["to"] == [ways[0]] and wrench["new"] and not wrench["why"] and "치수를 몰라" in cutter["why"]
    text, tool = r.tidy_words(state, [wrench, cutter])
    assert tool == "wrench" and "자리로 정하고" in text
    state["homes"] = {"saw": [ways[0]]}                                              # 다른 공구 자리는 비어 있어도 쓰지 않는다
    assert r.tidy(state, BOARD, {})[0]["to"] != [ways[0]]
    unsure = rack((UNKNOWN, []), (FULL, []), (UNKNOWN, []), lying=["wrench"])
    assert "빈 후크가 없어요" in r.tidy(unsure, BOARD, {})[0]["why"]


def test_언제_본_것인지_짧게(monkeypatch):
    monkeypatch.setattr(r.time, "time", lambda: 1e9)
    assert [r.checked(1e9 - ago) for ago in (5, 120, 7200, 3 * 86400)] == [
        " 방금 확인했어요.", " 2분 전에 확인했어요.", " 2시간 전에 본 기록이라 지금은 다를 수 있어요.", " 3일 전에 본 기록이라 지금은 다를 수 있어요."]
    assert r.checked(None) == ""


@pytest.mark.parametrize("tail", ["어딨어", "어딨다고", "어디 있다고", "어디 있더라"])
def test_다시_물어도_같은_뜻(tail):
    assert r._WHERE.fullmatch(tail.replace(" ", ""))
