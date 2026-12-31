"""gt-tool 명령. 가짜 DB로 본다."""

import pytest
from test_tool_store import BLUE, SCENE, World, blue

from gt_control.rack import hang
from gt_task.tools import tool_cli, tool_form
from gt_task.tools.tool_store import TUNED, StoreError
from gt_voice import tool_repo, tools


@pytest.fixture
def cli(monkeypatch, tmp_path):
    w = World()
    monkeypatch.setenv("GT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GT_MONGO_URI", "mongodb://fake")
    monkeypatch.setattr(tool_repo, "_kept", {})
    monkeypatch.setattr(tool_repo, "database", lambda: w.db)
    monkeypatch.setattr(tool_form, "Places", lambda graph, board: type("P", (), {"sync_tool": lambda self, tool: w.synced.append(tool) or ""})())
    out = tool_cli.Cli(w.store, yes=True)
    out.w, w.synced = w, []
    out.store.graph.run = lambda *s, real=w.graph.run: [[]] if "a.text IN $texts" in s[0][0] else real(*s)
    yield out
    monkeypatch.undo()
    tools.refresh()


def typed(monkeypatch, *lines):
    lines = iter(lines)
    monkeypatch.setattr("builtins.input", lambda _: next(lines))


SET = ["id=monkey_red", "ko=빨간 몽키", "kind=monkey_wrench", "hang.thick=8", "give=handle", 'look={"color": "red"}']


def test_손으로_맞추는_모양이_로봇_코드와_같다():
    from gt_control.rack.board_return import TIGHT
    assert set(TUNED) == set(TIGHT)


def test_기록에서_잰_값을_가져온다():
    got = tool_cli.measured("2026-12-30-153047-tilt-monkey")
    assert (got["hang.hole"], got["hang.grip"], got["hang.width"], got["weight_g"]) == (16.3, 114.8, 17.4, 327.1)
    assert "hang.thick" not in got and "length_mm" not in got           # 재지 않은 값을 짐작해 넣지 않는다
    assert tool_cli.records()[0][0].name >= "2026-12-30-153047-tilt-monkey"
    with pytest.raises(StoreError, match="기록이 아닙니다"):
        tool_cli.measured("/없는/폴더")


def test_기록으로_등록하면_바로_쓸_수_있다(cli, capsys):
    cli.add("2026-12-30-153047-tilt-monkey", SET)
    doc = cli.w.docs["monkey_red"]
    assert doc["record"] == "2026-12-30-153047-tilt-monkey" and doc["hang"]["hole"] == 16.3 and doc["store"] == "hook"
    assert tools.NAMES["monkey_red"] == "빨간 몽키" and cli.w.synced == ["monkey_red"]
    assert hang.sizes(tool_cli.tool_seed.SCENE)[0]["monkey_red"] == doc["hang"]
    assert "저장했습니다" in capsys.readouterr().out


def test_빠진_값이_있으면_저장하지_않는다(cli):
    with pytest.raises(StoreError, match="thick"):
        cli.add("2026-12-30-153047-tilt-monkey", [s for s in SET if "thick" not in s])
    assert cli.w.docs == {}


def test_묻는_대로_답해서_등록한다(cli, monkeypatch, capsys):
    cli.yes = False
    #                     분류       이름        영어 이름 정리 방식 방식 구멍 두께(한 번 잘못 침) 폭 거리 쪽 색 별명 저장
    kinds = sorted({tool_cli.tool_seed.KIND.get(t, t) for t in tools.BUILT_IN})
    typed(monkeypatch, "", str(kinds.index("saw") + 1), "빨간 톱", "saw_red", "", "1", "15", "두꺼움", "4", "20", "90", "1", "", "응")
    cli.add()
    doc = cli.w.docs["saw_red"]
    assert doc["hang"] == {"way": "hole", "hole": 15.0, "thick": 4.0, "width": 20.0, "grip": 90.0} and doc["give"] == "handle"


@pytest.mark.parametrize("answer", ["아니", "q", ""])
def test_아니라고_하면_아무것도_안_바뀐다(cli, monkeypatch, answer):
    cli.w.store.save(blue(), SCENE)
    before = cli.w.both()
    cli.yes = False
    typed(monkeypatch, answer, "아니요")
    with pytest.raises(tool_cli.Cancel):
        cli.remove(BLUE)
    assert cli.w.both() == before


def test_헷갈릴_공구를_알려_준다(cli, capsys):
    cli.w.store.save(blue(), SCENE)
    cli.add(None, ["id=monkey_two", "ko=파란몽키", "kind=monkey_wrench", "hang.way=hole", "hang.hole=13", "hang.thick=8", "hang.width=17", "hang.grip=100", 'look={"color": "blue"}'])
    out = capsys.readouterr().out
    assert "한국어 이름이 같습니다" in out and "색이 같습니다" in out


def test_doctor가_두_DB의_다른_점을_찾아_고친다(cli, capsys):
    cli.w.store.save(blue(), SCENE)
    cli.w.docs["monkey_wrench"] = {"_id": "monkey_wrench", "id": "monkey_wrench", "ko": "검은 몽키", "kind": "monkey_wrench", "source": "seed"}
    real = cli.store.graph.run
    cli.store.graph.run = lambda *s: [[[n] for n in cli.w.graph.tools]] if "RETURN t.name" in s[0][0] else real(*s)
    assert cli.doctor() == 0
    good = cli.w.both()
    del cli.w.graph.tools[BLUE]                              # 옛 백업으로 되돌린 Neo4j
    cli.w.graph.tools["monkey_wrench"]["props"]["ko"] = "옛 이름"
    assert cli.doctor() == 2 and cli.w.graph.tools["monkey_wrench"]["props"]["ko"] == "옛 이름"
    cli.doctor(fix=True)
    assert cli.w.both() == good and cli.doctor() == 0
    cli.store.remove(BLUE)
    cli.w.graph.tools[BLUE] = good[1][BLUE]                  # 옛 코드의 웹이 되살렸다
    cli.doctor(fix=True)
    assert BLUE not in cli.w.graph.tools and cli.doctor() == 0


def test_값은_숫자와_글자를_가려_읽는다():
    assert tool_cli.pairs(["a=1.5", "b=파란 몽키", "c=true", "d=", "e=[3, -2]"]) == {"a": 1.5, "b": "파란 몽키", "c": True, "d": None, "e": [3, -2]}
    with pytest.raises(StoreError):
        tool_cli.pairs(["그냥"])


def test_안_되면_까닭을_말하고_1로_끝난다(capsys, monkeypatch):
    monkeypatch.setattr(tool_cli, "Cli", lambda yes: type("C", (), {"list": lambda s: (_ for _ in ()).throw(tool_repo.RepoError("닿지 않음")),
                                                                  **{k: None for k in ("show", "remove", "undo", "verify", "add", "edit", "seed", "doctor")}})())
    assert tool_cli.main(["list"]) == 1 and "안 됨: 닿지 않음" in capsys.readouterr().out
