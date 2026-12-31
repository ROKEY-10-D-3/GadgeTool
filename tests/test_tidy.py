"""'정리해': 책상 공구를 빈 후크에 나눠 거는 판단과 순서. 집고 거는 동작은 가상 작업장(test_board_return)을 쓴다."""
import json
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from gt_control.rack import hang
from gt_control.common.tool_shoot import TIP
from gt_task import give_task as gt
from gt_task import tidy
from gt_task import tool_task as tt
from gt_task.board_cycle import Board

CONTROL_TEST = Path(__file__).resolve().parents[1] / "src/gt_control/test"
sys.path.insert(0, str(CONTROL_TEST))
try:
    from test_board_look import SCENE
    from test_board_return import SimReturn
    from test_board_return import world as bench
    from test_overview import Fake as Camera
finally:
    sys.path.pop(0)
SCENE = str(SCENE)
CLAW_SIDE = tidy.claw_side
HAMMER = ["r2c8-9", "r2c10-11"]           # 3, 4번. DB에 다른 자리가 없으면 여기부터 건다


def square(x, y, r=60):
    return np.array([[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]], float)


def row(name, x, y, conf=0.9):
    return dict(name=name, conf=conf, outline=square(x, y))


K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])


def down(x, y, z=600.0):
    """(x, y) 위에서 곧게 내려다보는 카메라. 화면 오른쪽이 +x, 위쪽이 +y"""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), [x, y, z]
    return T


def photos(folder, *cameras):
    """책상 사진들과 맨 끝의 걸이판 사진"""
    views = [dict(name=f"{k:02d}", camera=T.tolist()) for k, T in enumerate([*cameras, np.eye(4)], 1)]
    (folder / "views.json").write_text(json.dumps(dict(K=K.tolist(), table=0.0, views=views)))
    for v in views:
        cv2.imwrite(str(folder / f"{v['name']}.png"), np.zeros((720, 1280, 3), np.uint8))


def seen(name, T, box, conf=0.9):
    """책상 위(mm)의 네모 (x0, y0, x1, y1)가 카메라 T에 보인 것. 화면 밖은 잘린다."""
    x0, y0, x1, y1 = box
    P = (np.array([[x0, y0, tidy.THICK], [x1, y0, tidy.THICK], [x1, y1, tidy.THICK], [x0, y1, tidy.THICK]]) - T[:3, 3]) @ T[:3, :3]
    uv = (P @ K.T)[:, :2] / P[:, 2:]
    return dict(name=name, conf=conf, outline=np.clip(uv, 0, [1279, 719]))


@pytest.mark.parametrize("text", ["정리해!", "정리해 줘", "바닥에 있는 공구들 정리해", "다 끝났어 정리해줘"])
def test_정리하라는_말(text):
    assert gt.heard(text).action == "tidy"


def test_하나만_걸라는_말(monkeypatch):
    monkeypatch.setattr(gt, "ToolDB", lambda: SimpleNamespace(tool_aliases=lambda: {"망치": {"hammer"}, "렌치": {"wrench"}}))
    said = gt.heard("망치 걸어줘")
    assert (said.action, said.tool) == ("return", "hammer")
    with pytest.raises(gt.Stop, match="하나씩"):
        gt.heard("망치 렌치 걸어줘")
    assert gt.heard("망치 줘").action == "deliver"


def test_책상_사진에서_공구마다_윤곽_하나(tmp_path):
    photos(tmp_path, down(400, 0))
    rows = [row("hammer", 300, 300), row("wrench", 303, 300, 0.6),       # 같은 물건을 두 이름으로 봤으면 확실한 쪽
            row("pliers", 600, 300), row("wrench", 900, 300), row("wrench", 900, 600), row("saw", 100, 600, 0.3)]
    found, many = tidy.desk_tools(tmp_path, rows=[rows])
    assert set(found) == {"hammer", "pliers"} and many == ["wrench"]
    assert tidy.box(square(100, 700)) == (0, 580, 220, 140)              # 화면 밖으로 나가지 않는다


def test_정한_자리와_맞춰_둔_후크를_먼저_쓰고_겹치지_않음():
    board = Board(SCENE)
    names = ["wrench", "hammer", "monkey_wrench"]
    ways, full = tidy.assign(names, board, SCENE, set(range(1, 9)), {"hammer": HAMMER})
    assert ways["hammer"][0] == [3, 4] and not full
    assert ways["wrench"][0] == [7]
    assert ways["monkey_wrench"][:2] == [[8], [6]]                                # 맞춰 둔 8번이 먼저
    assert tidy.options("hammer", board, SCENE, set(range(1, 9)), {"hammer": ["r2c13-14", "r2c15-16"]})[:2] == [[5, 6], [3, 4]]      # DB가 먼저
    first = [k for w in ways.values() for k in w[0]]
    assert len(first) == len(set(first))
    ways, full = tidy.assign(names, board, SCENE, {2, 4}, {})             # 이웃한 빈 후크가 없다
    assert "hammer" in full and set(ways) == {"wrench", "monkey_wrench"}


def test_네_공구가_모두_자리를_받음(tmp_path):
    """파란 몽키는 한 번 맞춘 뒤에만 말로 건다."""
    board, names = Board(SCENE), ["wrench", "hammer", "monkey_wrench", "monkey_wrench_blue"]
    board.sizes["monkey_wrench_blue"].pop("nudge_hook", None)
    ways, full = tidy.assign(names, board, SCENE, set(range(1, 9)), {}, True)
    assert full == ["monkey_wrench_blue"] and "맞추지" in tidy.no_room(board, full[0], True)
    board.sizes["monkey_wrench_blue"]["nudge_hook"] = board.hooks[board.order[5]]["shape"][0]
    ways, full = tidy.assign(names, board, SCENE, set(range(1, 9)), {}, True)
    assert not full and {n: w[0] for n, w in ways.items()} == {"hammer": [3, 4], "monkey_wrench_blue": [6], "wrench": [7], "monkey_wrench": [8]}


def test_몽키가_8번을_쓰면_렌치는_5번에_걺():
    """12-30 실기: 렌치에게 팔이 닿지 않는 1, 2번을 주고, 몽키를 못 걸어 빈 8번은 돌려주지 않았다."""
    board = Board(SCENE)
    ways, _ = tidy.assign(["wrench", "hammer", "monkey_wrench"], board, SCENE, set(range(1, 9)) - {7}, {}, True)
    assert ways["monkey_wrench"] == [[8]] and ways["wrench"][:3] == [[5], [8], [6]] and ways["hammer"][0] == [3, 4]


def test_말만으로_할_때_몽키는_맞춰_둔_후크에만_걺():
    board, every = Board(SCENE), set(range(1, 9))
    assert tidy.options("monkey_wrench", board, SCENE, every, {}, True) == [[8]]
    assert tidy.assign(["monkey_wrench"], board, SCENE, every - {8}, {}, True) == ({}, ["monkey_wrench"])


def test_마이크로_들은_정리해만_따로_보냄():
    from gt_task import give_voice as gv
    p = SimpleNamespace(_publisher=Mock(), get_logger=Mock(), bar=Mock(), speaker=Mock())
    assert gv.GiveVoice.event(p, "text", "하이 가제툴, 정리해 줘") is True
    assert p._publisher.publish.call_args.args[0].action == "tidy"
    assert gv.GiveVoice.event(p, "waiting") is None and p._publisher.publish.call_count == 1


@pytest.fixture
def job(monkeypatch):
    """사진과 거는 동작을 정해 주고 순서와 기록만 본다."""
    db, node = Mock(), Mock()
    db.chosen_hooks.return_value = None                         # 웹에서 저장한 후크 목록이 없다
    db.state.return_value = dict(homes={"hammer": HAMMER}, hooks=[], lying=[])
    node.get_node_names.return_value = []
    node.get_parameter.return_value.value = True
    monkeypatch.setattr(gt, "Places", lambda: db)
    monkeypatch.setattr(gt, "scene_dir", lambda: SCENE)
    monkeypatch.setattr(gt.settings, "load", dict)
    monkeypatch.setattr(gt.grip, "robot_lock", nullcontext)
    w = SimpleNamespace(db=db, desk={"hammer": square(300, 300), "wrench": square(700, 300), "pliers": square(900, 600)}, many=[],
                        rack={"monkey_wrench": [8]}, after=None, hung=[], fail={}, photos=[], home=0, after_spots=[])

    def photo(self, area, board):
        w.photos.append(area)
        now = dict(w.rack) if area == "all" else {**w.rack, **dict(w.hung)} if w.after is None else w.after
        return "", now, [], []

    def hang_one(self, name, spot, places, hung, things, after=None):
        w.after_spots.append(after)
        if name in w.fail:
            raise w.fail[name]
        assert not {k for ks in hung.values() for k in ks} & set(places[0])
        w.hung.append((name, places[0]))
        return places[0]
    monkeypatch.setattr(tidy.Tidying, "photo", photo)
    monkeypatch.setattr(tidy.Tidying, "hang_one", hang_one)
    monkeypatch.setattr(tidy.Tidying, "go_home", lambda self: setattr(w, "home", w.home + 1))
    monkeypatch.setattr(tidy, "desk_tools", lambda folder, sizes, eyes=None: (w.desk, w.many))
    w.task = gt.GiveTask(node)
    w.task.record_db = True
    states, tell = [], w.task.state.tell
    w.task.state.tell = lambda kind, text: (states.append((kind, text)), tell(kind, text))

    def say(action="tidy", tool=""):
        w.task.put(tt.VoiceCommand(action=action, tool=tool))
        w.task.job.result(30)
        return states[-1]
    w.say, w.states = say, states
    yield w
    w.task.close()


def test_다_걸고_다시_찍어_확인함(job):
    kind, text = job.say()
    assert kind == "완료" and "걸었어요" in text and "못 걸었어요: 아직 걸지 못하는" in text
    assert dict(job.hung)["hammer"] == [3, 4] and set(dict(job.hung)) == {"hammer", "wrench"} and job.photos == ["all", "rack"]
    last = job.hung[-1][0]
    assert job.after_spots[0][0] == last and job.after_spots[0][1] is job.desk[last] and job.after_spots[1] is None and not job.home      # 다음 공구 위로, 끝나면 걸이판으로
    job.db.hung.assert_any_call("hammer", HAMMER, "give_task")
    assert job.db.hung.call_count == job.db.hung_unseen.call_count == 2


def test_적으라고_하지_않으면_정리해도_DB는_읽기만_함(job):
    job.task.record_db = gt.GiveTask.record_db
    assert job.say()[0] == "완료" and {c[0] for c in job.db.method_calls} == {"state", "chosen_hooks"}       # 둘 다 읽기만 한다


def test_사진에_안_보이면_걸렸다고_하지_않음(job):
    job.after = {"monkey_wrench": [8], "hammer": [3, 4]}
    kind, text = job.say()
    assert kind == "완료" and "확인하지 못했어요" in text
    assert [c.args[0] for c in job.db.hung.call_args_list] == ["hammer"]


def test_하나를_못_집어도_나머지는_걸음(job):
    job.fail["hammer"] = gt.Stop("잡지 못했습니다.")
    kind, text = job.say()
    assert [n for n, _ in job.hung] == ["wrench"] and "잡지 못했습니다" in text


def test_하나만_걸기와_책상에_없을_때(job):
    job.say("return", "wrench")
    assert [n for n, _ in job.hung] == ["wrench"]
    assert job.say("return", "monkey_wrench")[0] == "중단" or "찾지 못했어요" in job.say("return", "monkey_wrench")[1]
    assert job.say("return", "pliers")[0] == "거절" and len(job.hung) == 1


def test_말한_후크에만_걺(job):
    def say(hooks, tool="wrench"):
        job.task.put(tt.VoiceCommand(action="return", tool=tool, hooks=hooks))
        job.task.job.result(30)
        return job.states[-1]
    assert say(["r2c13-14"])[0] == "완료" and job.hung == [("wrench", [5])]
    assert ("확인 중", "렌치는 5번에 걸어둘게요.") in job.states
    kind, why = say(["r11c13-14"])                               # 사진에 검은 몽키가 있다
    assert kind != "완료" and why == "8번에 검은 몽키가 있어서 못 걸어요." and job.home == 1 and len(job.hung) == 1
    photos, job.task.quiet = len(job.photos), True               # 말로만 시킬 때의 제한이다
    assert say(["r2c13-14"], "monkey_wrench") == ("거절", "검은 몽키는 아직 8번에만 걸 수 있어요.")
    assert say(["r2c5-6", "r2c8-9"], "hammer")[0] == say(["없음"])[0] == "거절" and len(job.photos) == photos      # 움직이기 전에 안다


def looked(job, monkeypatch, known, things=(), unsure=(), homes=None):
    """걸이판 사진에서 이렇게 보였을 때의 (상태, 말)"""
    board = Board(SCENE)
    job.db.state.return_value = {"hooks": [{"id": i, "no": n, "state": "비어 있음", "tools": [], "checked_at": 1} for n, i in enumerate(board.order, 1)],
                                 "homes": homes or {}, "lying": []}

    def photo(self, area, board, plan=""):
        job.photos.append(area)
        return "", known, [(t, ks, None) for t, ks in things], list(unsure)
    monkeypatch.setattr(tidy.Tidying, "photo", photo)
    return job.say("check")


def test_걸이판을_보고_와서_지금_걸린_곳만_적음(job, monkeypatch):
    kind, text = looked(job, monkeypatch, {"hammer": [3, 4], "wrench": [7]}, [("pliers", [8])], [1], {"hammer": ["r2c13-14", "r2c15-16"]})
    assert kind == "완료" and job.photos == ["rack"] and not job.hung
    seen = job.db.record.call_args.args[0]
    order = Board(SCENE).order
    assert seen["tools"] == {"hammer": order[2:4], "wrench": [order[6]], "pliers": [order[7]]}
    assert [seen["hooks"][i] for i in order] == ["확인 못 함", "비어 있음", "있음", "있음", "비어 있음", "비어 있음", "있음", "있음"]
    assert "망치는 3, 4번" in text and "정한 자리가 5, 6번인데 지금 3, 4번" in text and "이대로 저장해" in text
    assert {c[0] for c in job.db.method_calls} == {"state", "record", "chosen_hooks", "saw_hooks"}                  # 정한 자리는 건드리지 않는다


def test_빠진_후크와_새_후크를_말함(job, monkeypatch, hooks_there):
    hooks_there.now = [1, 2, 7], [(5, (3, 4))]
    _, text = looked(job, monkeypatch, {"wrench": [7]})             # 렌치가 걸린 7번은 후크가 있는 것이다
    assert "1, 2번 후크는 없어요" in text and "5행 3-4열" in text and "3, 4, 5, 6, 8번은 비어 있어요" in text
    seen, order = job.db.record.call_args.args[0]["hooks"], Board(SCENE).order
    assert [seen[i] for i in order[:3]] == ["확인 못 함", "확인 못 함", "비어 있음"]


@pytest.mark.parametrize("kind", [Board, tidy.Board])
def test_두_걸이판_객체로_모두_후크를_확인함(kind, tmp_path, monkeypatch, looking):
    """"걸이대 확인"은 places의, "정리해"는 board_cycle의 Board를 쓴다. 사진 읽기까지 진짜로 돌린다."""
    board, seen = kind(SCENE), []
    (tmp_path / "views.json").write_text(json.dumps({"views": [{"name": "01"}]}))
    cv2.imwrite(str(tmp_path / "01.png"), np.zeros((720, 1280, 3), np.uint8))
    monkeypatch.setattr(tidy, "detect", lambda image, eyes: [{"outline": [[1, 1], [2, 1], [2, 2]]}] if image.shape == (720, 1280, 3) else 1 / 0)
    monkeypatch.setattr(tidy.Tidying, "open_eyes", lambda self: None)

    def flatten(folder, outlines):
        seen.append(len(outlines))
        return None, None, None
    monkeypatch.setattr(tidy.hook_find, "flatten", flatten)
    score = {(h["row"], h["cols"][0]): 7.0 for h in list(board.hooks.values())[2:]} | {(h["row"], h["cols"][0]): 1.0 for h in list(board.hooks.values())[:2]} | {(6, 9): 7.0}
    monkeypatch.setattr(tidy.hook_find, "scores", lambda *a: score)
    assert looking(tidy.Tidying(None, None, SCENE, None), tmp_path, board) == ([1, 2], [(6, (9, 10))]) and seen == [1]


def test_빠진_후크에는_걸지_않고_모르는_후크가_있으면_멈춤(monkeypatch, hooks_there):
    order, hung, home = Board(SCENE).order, [], []
    monkeypatch.setattr(tidy.Tidying, "photo", lambda self, area, board: ("", {"hammer": [3, 4]}, [], []) if area == "rack" else ("", {}, [], []))
    monkeypatch.setattr(tidy.Tidying, "go_home", lambda self: home.append(1))
    monkeypatch.setattr(tidy.Tidying, "hang_one", lambda self, name, spot, places, *a: hung.append(places) or places[0])
    monkeypatch.setattr(tidy, "desk_tools", lambda folder, sizes, eyes=None: ({"hammer": square(300, 300)}, []))
    said = []
    task = SimpleNamespace(state=SimpleNamespace(tell=lambda kind, words: said.append(words)), quiet=True, stuck=False, check_start=lambda: None,
                           cancel=SimpleNamespace(is_set=lambda: False), note=lambda f, what: None, moved=lambda *a: None)
    # 번호는 사람이 부르는 DB의 것이다. 앞의 후크를 뺀 뒤에도 3번은 3번이라 파일의 순서(1, 2번째)와 다르다
    places = SimpleNamespace(state=lambda: dict(homes={}, hooks=[{"id": i, "no": n} for n, i in enumerate(order, 11)]))
    run = lambda at=(): tidy.Tidying(task, None, SCENE, places).run("hammer", at)
    hooks_there.now = [1, 2], []
    run()
    assert hung and all(not {1, 2} & set(w) for w in hung[0])
    assert any(f"{hung[0][0][0] + 10}, {hung[0][0][1] + 10}번" in w for w in said)
    with pytest.raises(gt.Stop, match="11, 12번 후크가 없어서"):
        run(order[:2])
    hooks_there.now = [], [(5, (3, 4))]
    with pytest.raises(gt.Stop, match="등록하지 않은 후크가 5행 3-4열"):
        run()
    assert len(hung) == 1 and len(home) == 2


def test_본_것을_못_적으면_말해_줌(job, monkeypatch):
    job.db.record.side_effect = tidy.PlaceError("더 새로운 기록")
    kind, text = looked(job, monkeypatch, {"hammer": [3, 4]}, homes={"hammer": ["r2c13-14", "r2c15-16"]})
    assert kind == "완료" and "기록하지는 않았어요" in text and "이대로 저장해" not in text
    job.task.record_db, job.db.record.side_effect = False, None
    job.db.record.reset_mock()
    assert "기록하지는 않았어요" in looked(job, monkeypatch, {"hammer": [3, 4]})[1] and not job.db.record.called


def test_확실하지_않은_것은_확인_못_함(job):
    board = Board(SCENE)
    seen, notes = tidy.saw(board, {"wrench": [7]}, [("hammer", [3], None), ("wrench", [8], None), ("mystery", [1], None), ("pliers", [], None)], [2])
    assert not seen["tools"] and len(notes) == 3                  # 렌치가 두 곳이면 어느 쪽인지 모른다
    assert [seen["hooks"][i] for i in board.order] == ["있음", "확인 못 함", "확인 못 함", "비어 있음", "비어 있음", "비어 있음", "확인 못 함", "확인 못 함"]
    seen, _ = tidy.saw(board, {"hammer": [3, 4]}, [("wrench", [4], None)], [])          # 겹쳐 보인 후크
    assert not seen["tools"] and [seen["hooks"][i] for i in board.order[2:4]] == ["확인 못 함"] * 2


def test_보러_가는_중에_멈추면_아무것도_적지_않음(job, monkeypatch):
    def photo(self, *a):
        job.task.cancel.set()
        raise gt.Stop("정지 요청으로 중단했습니다.")
    looked(job, monkeypatch, {})
    job.db.record.reset_mock()
    monkeypatch.setattr(tidy.Tidying, "photo", photo)
    assert job.say("check")[0] == "취소" and not job.db.record.called
    monkeypatch.setattr(tidy.Tidying, "photo", lambda self, *a: job.task.cancel.set() or ("", {}, [], []))      # 사진에서 찾는 동안 멈춤
    assert job.say("check")[0] == "취소" and not job.db.record.called


@pytest.mark.parametrize("text", ["걸이대 확인해?!", "작업대 정리해?", "공구판" * 30 + "끝"])
def test_묻거나_긴_말로는_움직이지_않음(text, monkeypatch):
    monkeypatch.setattr(gt, "ToolDB", lambda: SimpleNamespace(tool_aliases=lambda: {"망치": {"hammer"}}))
    with pytest.raises(gt.Stop):
        gt.heard(text)


@pytest.mark.parametrize("text, action", [("걸이대 확인해 봐", "check"), ("자, 작업판 스캔해 줘", "check"), ("거치대 보고 와", "check"), ("작업대 정리해", "tidy")])
def test_걸이판을_보라는_말(text, action):
    assert gt.heard(text).action == action


@pytest.mark.parametrize("held", [False, True])
def test_거는_중에_자리를_고쳐_말함(job, monkeypatch, held):
    """집기 전이면 멈추고 새 자리로, 집은 뒤면 하던 대로 한다."""
    real = tidy.Tidying.hang_one

    def hang_one(self, name, spot, places, *rest):
        if places[0] == [5]:
            job.task.move = SimpleNamespace(engaged=held, halt=lambda: None)
            job.task.put(tt.VoiceCommand(action="return", tool="wrench", hooks=["r2c15-16"]))
            job.task.move = None
            if job.task.cancel.is_set():
                raise gt.Stop("정지 요청으로 중단했습니다.")
        return real(self, name, spot, places, *rest)
    monkeypatch.setattr(tidy.Tidying, "hang_one", hang_one)
    job.task.put(tt.VoiceCommand(action="return", tool="wrench", hooks=["r2c13-14"]))
    first = job.task.job
    first.result(30)
    for _ in range(100):
        if held or job.task.job is not first:
            break
        time.sleep(0.02)
    job.task.job.result(30)
    assert job.hung == [("wrench", [5] if held else [6])] and not job.task.stuck and job.states[-1][0] == "완료"


@pytest.mark.parametrize("order", [("switch", "stop"), ("stop", "switch"), ("switch", "close"), ("switch", "back")])
def test_멈춘_작업이_저절로_다시_시작되지_않음(job, monkeypatch, order):
    """자리를 바꾸려고 멈추는 사이에 온 멈춤과 종료가 이긴다. 마지막에 말한 자리는 처음 자리여도 따른다."""
    put = lambda action, *hooks: job.task.put(tt.VoiceCommand(action=action, tool="wrench" if hooks else "", hooks=list(hooks)))
    does = {"switch": lambda: put("return", "r2c15-16"), "stop": lambda: put("stop"), "back": lambda: put("return", "r2c13-14"),
            "close": lambda: threading.Thread(target=job.task.close).start() or time.sleep(0.2)}
    real, tried = tidy.Tidying.hang_one, []

    def hang_one(self, name, spot, places, *rest):
        tried.append(places[0])
        if len(tried) == 1:
            for what in order:
                does[what]()
            raise gt.Stop("정지 요청으로 중단했습니다.")
        return real(self, name, spot, places, *rest)
    monkeypatch.setattr(tidy.Tidying, "hang_one", hang_one)
    put("return", "r2c13-14")
    job.task.job.result(30)
    time.sleep(0.3)
    job.task.job.result(30)
    assert tried == ([[5], [5]] if order[1] == "back" else [[5]])


def test_꺼낸_뒤에_온_멈춤도_새_작업을_멈춤(job, monkeypatch):
    """resume이 할 일을 꺼낸 바로 뒤의 멈춤은 새 작업이 시작된 다음에 처리돼 그 작업을 멈춘다."""
    task, stops = job.task, []
    real = tt.ToolTask.put

    def put(self, msg):
        if msg.action == "return":
            stops.append(threading.Thread(target=lambda: task.put(tt.VoiceCommand(action="stop"))))
            stops[0].start()
            time.sleep(0.2)
        real(self, msg)
    monkeypatch.setattr(tt.ToolTask, "put", put)
    release = threading.Event()
    monkeypatch.setattr(task, "work", lambda *a: release.wait(5))
    task.later = tt.VoiceCommand(action="return", tool="wrench", hooks=["r2c13-14"])
    task.resume(None)
    stops[0].join(5)
    assert task.cancel.is_set() and not task.job.done()
    release.set()
    task.job.result(5)


def test_마이크로_아니라고_하면_취소(monkeypatch):
    from gt_task import give_voice as gv
    p = SimpleNamespace(_publisher=Mock(), get_logger=Mock(), bar=Mock(), speaker=Mock())
    recent = []

    def heard(text, last="", tell=None):
        recent.append(last)
        if text == "망치 걸어줘":
            tell("망치는 걸어둘게요.")
        return tt.VoiceCommand(action="return" if "걸어" in text else "stop", tool="hammer")
    monkeypatch.setattr(gv, "heard", heard)
    sent = lambda: p._publisher.publish.call_args.args[0].action
    say = lambda text: gv.GiveVoice.event(p, "text", text)
    assert say("망치 걸어줘") and sent() == "return" and p.speaker.say.call_args.args == ("망치는 걸어둘게요.",)
    assert say("아니") and sent() == "cancel"
    say("5번에 걸어")
    assert recent[-1] == ""                                      # 취소한 공구는 잊는다
    say("아니, 5번에 걸어")
    assert recent[-1] == "hammer"
    p.last = time.monotonic() - 1, "hammer"
    say("5번에 걸어")
    assert recent[-1] == ""


def test_가위_정리해는_전부_정리가_아님():
    from gt_task import rack_words
    assert not rack_words._TIDY.fullmatch("가위정리해") and not rack_words._TIDY.fullmatch("이제가위정리해") and rack_words._TIDY.fullmatch("책상위정리해")


def test_글로_말한_번호를_후크로_바꿈(monkeypatch):
    from gt_task.places import Board as Rack
    rack = Rack(SCENE)
    rows = [{"id": i, "no": n, "state": "확인 못 함", "tools": []} for n, i in enumerate(rack.order, 1)]
    monkeypatch.setattr(gt, "ToolDB", lambda: SimpleNamespace(tool_aliases=lambda: {"망치": {"hammer"}, "렌치": {"wrench"}, "드라이버": {"screwdriver"}, "커터칼": {"cutter"}}))
    monkeypatch.setattr(gt, "Places", lambda: SimpleNamespace(board=rack, state=lambda: {"hooks": rows, "homes": {}}))
    pairs = {n: [rack.order.index(i) + 1 for i in gt.heard(f"망치 {n}번에 걸어줘").hooks] for n in range(1, 7)}
    assert pairs == {1: [1, 2], 2: [1, 2], 3: [3, 4], 4: [3, 4], 5: [5, 6], 6: [5, 6]}
    assert gt.heard("아니, 5번에 걸어", "wrench").hooks == ["r2c13-14"]
    for text, why in (("망치 7번에 걸어줘", "옆에 망치를 걸칠"), ("망치 2, 3번에 걸어줘", "걸 수 없어요"), ("커터칼 꽂아줘", "직접 꽂아"), ("앞으로 망치는 3번에 걸어", "화면")):
        with pytest.raises(gt.Refused, match=why):
            gt.heard(text)
    for text, said in (("드라이버 꽂아줘", "드라이버는 꽂이에 꽂아둘게요."), ("드라이버 꽂이에 꽂아줘", "드라이버는 꽂이에 꽂아둘게요."),
                       ("드라이버 2번에 걸어줘", "드라이버는 꽂는 공구라 꽂이에 꽂아둘게요.")):
        told = []
        got = gt.heard(text, tell=told.append)                    # 꽂이의 칸은 정해져 있어 후크 번호는 보내지 않는다
        assert (got.action, got.tool, list(got.hooks), told) == ("return", "screwdriver", [], [said])


def test_걸_것이_없으면_그대로_알려_줌(job):
    job.desk = {}
    assert job.say() == ("완료", "책상에서 걸 공구를 찾지 못했어요.") and job.photos == ["all"] and job.home == 1


def test_멈추면_다음_공구로_가지_않음(job):
    job.fail["hammer"] = job.fail["wrench"] = gt.Stop("정지 요청으로 중단했습니다.")
    job.task.check_start = lambda: job.task.cancel.set() if job.photos else None
    assert job.say()[0] == "취소" and job.photos == ["all"]


class Arm(tidy.Tidy, SimReturn):
    """가상 작업장의 망치 하나. 후크는 계산보다 touch만큼 내려간 데서 닿는다. None이면 닿지 않는다."""
    touch, pressed = 14.0, 0.0

    def height(self, pose):                                  # Sim.tip은 함수라 Shoot.height를 쓸 수 없다
        return pose[2] - TIP - self.table

    def push(self):
        return np.array([0, 0, self.pressed])

    def stop(self):
        pass

    def watch(self, go, left, limit, note):
        if "닿을 때까지" not in note:
            return super().watch(go, left, limit, note)
        top, n = tidy.forward(self.q)[-1][:3, 3], len(self.track)
        go()
        for q in self.track[n:]:
            self.q = q
            self.pressed = 6.0 if self.touch and (top - tidy.forward(q)[-1][:3, 3]) @ self.rack.u >= self.touch - 0.1 else 0.0
            left()
        del self.track[n:]


LOOKING = tidy.Tidying.hooks_seen


@pytest.fixture
def looking():
    return LOOKING


@pytest.fixture(autouse=True)
def hooks_there(monkeypatch):
    """후크는 모두 제자리에 있다. 빠지거나 새로 꽂힌 때는 seen을 바꾼다. 사진에서 찾는 것은 test_hook_find에서 본다."""
    seen = SimpleNamespace(now=([], []))
    monkeypatch.setattr(tidy.Tidying, "hooks_seen", lambda self, folder, board: seen.now)
    return seen


@pytest.fixture(autouse=True)
def claw(monkeypatch):
    """가상 작업장 사진에는 망치가 그려지지 않는다."""
    side = Mock(return_value=1)
    monkeypatch.setattr(tidy, "claw_side", side)
    return side


def arm(places, offset=0):
    a = Arm(bench(), answers=[""], thing=18.0)
    a.confirm, a.eyes, a.name, a.args = True, Mock(), "hammer", (str(CONTROL_TEST / "scene"), ())
    a.cancel, a.places, a.numbers = Mock(is_set=lambda: False), places, None
    a.ros = SimpleNamespace(node=SimpleNamespace(get_node_names=lambda: ["gt_control"]))
    a.spot = np.c_[HAMMER_AT if not offset else AROUND_IT, np.full(len(HAMMER_AT if not offset else AROUND_IT), a.table + 20.0)]
    return a


HAMMER_AT = np.array([[340, -70], [460, -70], [460, 150], [340, 150]], float)              # 가상 작업장의 망치 둘레(mm)
AROUND_IT = np.array([[330, -80], [470, -80], [470, 160], [440, 160], [440, -72], [360, -72], [360, 160], [330, 160]], float)     # 망치만 비켜 감싼 것


def test_홈을_거치지_않고_다음_공구_위로_감():
    a = arm([[2, 3]])
    a.coming = "hammer", np.c_[HAMMER_AT + [-60, -60], np.full(4, a.table + 20.0)]
    assert a.run() is True and not a.engaged
    assert min(np.abs(a.q - p).max() for p in a.overs(a.coming[1])) < 0.1 and np.abs(a.q - tidy.HOME).max() > 5
    T = a.camera(a.q)
    assert np.allclose(a.look_at(T)[:2], a.coming[1][:, :2].mean(0), atol=1)                   # 다음 공구가 화면 한가운데


def test_공구_위에_서_있으면_첫_장으로_바로_집음(monkeypatch):
    a, looks = arm([[2, 3]]), []
    a.q, real = a.overs(a.spot)[0], tidy.VoiceReturn.look
    monkeypatch.setattr(tidy.VoiceReturn, "look", lambda self, note: (looks.append(note), real(self, note))[1])
    assert a.run() is True and len(looks) == 1
    assert np.allclose(a.q, tidy.overview.RACK, atol=0.1)                                  # 마지막 공구면 걸이판 앞으로


def test_바로_가는_길이_막히면_홈으로_감(monkeypatch):
    a, real = arm([[2, 3]]), hang.cramped
    a.coming = "hammer", np.c_[HAMMER_AT + [-60, -60], np.full(4, a.table + 20.0)]
    there = a.overs(a.coming[1])
    monkeypatch.setattr(hang, "cramped", lambda q, *args: any(np.allclose(q, p, atol=0.01) for p in there) or real(q, *args))
    assert a.run() is True and np.allclose(a.q, tidy.HOME, atol=0.1)


@pytest.mark.parametrize("x", [130, 430, 730])
def test_흰_판_어디에_있어도_위에서_다_보임(x):
    a = arm([[2, 3]])
    for y in (-280, -100, 100, 270):
        spot = np.array([[x - 30, y - 30, 30], [x + 30, y - 30, 30], [x + 30, y + 30, 30], [x - 30, y + 30, 30]], float)
        assert all(a.inside(a.project(a.camera(q), spot)).all() for q in a.overs(spot))


def test_건_뒤에는_손목이_덜_도는_화면_방향으로_감():
    a = arm([[2, 3]])
    a.rests = [*a.overs(a.spot), tidy.HOME]
    q = np.array(a.rests[0]) + [0, 0, 0, 0, 0, -170.0 if a.rests[0][5] > -45 else 170.0]      # J6이 범위 안에 남는 쪽
    way = tidy.Tidy.way_back(a, q, 30.0, [])
    turns = [np.abs(p - q).max() for p in a.rests[:-1]]
    assert len(turns) >= 3 and np.isclose(np.abs(way[-1] - q).max(), min(turns)) and min(turns) < 100


def test_검은_몽키는_늘_보던_자리에서_봄():
    """nudge가 look_pose에서 맞춘 값이고 1.2mm만 빗나가도 안 걸린다."""
    a = arm([[2, 3]])
    a.args = SCENE, ()
    assert [a.steady(n) for n in ("monkey_wrench", "monkey_wrench_blue", "wrench", "hammer")] == [True, False, False, False]
    look = tidy.look_pose()
    assert np.allclose(a.overs(a.spot, True), [look]) and len(a.overs(a.spot)) > 1
    far = np.array([[x, y, 30.0] for x, y in ((300, -260), (360, -260), (360, -150), (300, -150))])      # look_pose에서는 잘린다
    assert not a.inside(a.project(a.camera(look), far)).all()
    for q in a.overs(far, True):
        assert a.camera(q)[:3, 0] @ a.camera(look)[:3, 0] > 0.99 and a.inside(a.project(a.camera(q), far)).all()


def test_시간은_안쪽을_빼고_적음(tmp_path):
    from gt_task.laps import Laps
    now = [0.0]
    laps = Laps(lambda: now[0])

    def wait(s):
        now[0] += s
    with laps.of("준비"):
        wait(1)
        with laps.of("망치"):
            with laps("걸기"):
                wait(2)
                with laps("이동"):
                    wait(5)
            wait(1)
    assert laps.rows["망치"]["걸기"] == 2 and laps.rows["망치"]["이동"] == 5 and laps.rows["망치"]["그 밖"] == 1
    assert laps.rows["준비"]["그 밖"] == 1 and "걸린 시간 9초" in laps.text()
    laps.save(tmp_path)
    assert json.loads((tmp_path / "times.json").read_text())["망치"]["이동"] == 5


@pytest.fixture
def crew(monkeypatch, tmp_path):
    """모델과 로봇 연결을 흉내 내고 Tidying의 순서만 본다."""
    w = SimpleNamespace(opened=[], closed=0, looks=[], homes=0)

    class Eyes:
        def __init__(self):
            w.opened.append(self)

        def close(self):
            w.closed += 1

    class Hand:
        engaged = False

        def __init__(self, cfg):
            self.ros = None

        def run(self, area):
            w.looks.append(area)
            return str(tmp_path)

        def check_empty(self):
            pass

        def go_home(self):
            w.homes += 1

        def close(self):
            pass
    monkeypatch.setattr(tidy, "ToolEyes", Eyes)
    monkeypatch.setattr(tidy, "Look", Hand)
    monkeypatch.setattr(tidy.board_take, "no_window", lambda: False)
    task = SimpleNamespace(state=SimpleNamespace(tell=lambda *a: None), quiet=True, stuck=False, confirm=True, quick=1.0, check_start=lambda: None,
                           using=lambda move: nullcontext(), cancel=SimpleNamespace(is_set=lambda: False), note=lambda f, what: None, moved=lambda *a: None)
    w.tidying = tidy.Tidying(task, None, SCENE, SimpleNamespace(state=lambda: dict(homes={})))
    return w


def test_모델은_한_번만_켜고_시간을_남김(crew, monkeypatch, tmp_path):
    used = []
    monkeypatch.setattr(tidy, "spot_tools", lambda folder, board, name, eyes: (used.append(eyes), (None, [("hammer", [3, 4])] if len(crew.looks) > 1 else [], [], []))[1])
    monkeypatch.setattr(tidy, "desk_tools", lambda folder, sizes, eyes: (used.append(eyes), ({"hammer": square(300, 300)}, []))[1])
    monkeypatch.setattr(tidy.Tidying, "hang_one", lambda self, name, spot, places, hung, things, after=None: (used.append(self.open_eyes()), places[0])[1])
    done, failed, unseen = crew.tidying.run()
    assert set(done) == {"hammer"} and not unseen and crew.looks == ["all", "rack"]
    assert len(crew.opened) == crew.closed == 1 and used == crew.opened * 4
    assert set(json.loads((tmp_path / "times.json").read_text())) >= {"준비", "망치", "확인"}


@pytest.mark.parametrize("where", ["spot_tools", "desk_tools"])
def test_찍은_뒤_모델이_꺼지면_홈으로_보내고_멈춤(crew, monkeypatch, where):
    monkeypatch.setattr(tidy, "spot_tools", lambda *a, **k: (None, [], [], []))
    monkeypatch.setattr(tidy, where, Mock(side_effect=tidy.NoEyes("꺼짐")))
    with pytest.raises(tidy.Stop, match="모델"):
        crew.tidying.run()
    assert crew.homes == 1 and crew.closed == 1


def test_모델이_안_켜지면_움직이지_않음(crew, monkeypatch):
    monkeypatch.setattr(tidy, "ToolEyes", Mock(side_effect=tidy.NoEyes("없음")))
    with pytest.raises(tidy.Stop, match="모델"):
        crew.tidying.run()
    assert not crew.looks and not crew.homes


def test_첫_자리가_안_되면_다음_자리에_걺(monkeypatch):
    a, real, tried = arm([[2, 3], [3, 2]]), tidy.VoiceReturn.aim, []      # 이 작업장에서 망치는 2, 3번에만 걸린다

    def aim(self, dep, q):
        tried.append(self.numbers)
        real(self, dep, q)
        if len(tried) == 1:
            raise gt.Stop("그 자리까지 안전하게 갈 수 없습니다.")
    monkeypatch.setattr(tidy.VoiceReturn, "aim", aim)
    assert a.run() is True and a.numbers == [3, 2] and not a.engaged and a.held is None
    assert tried == [None, None]                                          # 한 장만 찍고 집는다


def test_다른_물건을_잡으려_하면_집지_않음():
    a = arm([[2, 3]], offset=1)
    with pytest.raises(gt.Stop, match="다른 물건"):
        a.run()
    assert a.held is None and not a.engaged


def test_마이크_상태를_구분해_보임():
    import io
    from gt_task.give_voice import MicBar
    bar = MicBar(io.StringIO())
    assert "켜는 중" in bar.text()[1]
    bar.event("waiting", "헬로 로키")
    bar.event("level", (300.0, 100.0))
    assert "마이크 켜짐 [████" in bar.text()[1] and "헬로 로키" in bar.text()[1]
    bar.event("listening")
    assert "지금 말하세요" in bar.text()[1]
    bar.event("transcribing")
    assert "알아듣는 중" in bar.text()[1]
    bar.event("ask", "무엇을 정리할까요?")
    bar.event("waiting", "헬로 로키")
    assert "무엇을 정리할까요?" in bar.text()[1]
    bar.sound_at -= 5                              # 켜져 있어도 소리가 0이면 끊긴 것
    assert "안 들어옵니다" in bar.text()[1]
    bar.event("no_mic")
    assert "못 열었습니다" in bar.text()[1]


def test_빨리_움직이라면_빈_곳을_도는_이동만_빨라짐(monkeypatch):
    """처음 값이면 다른 프로그램과 같은 속도다. 후크 앞의 곧은 이동(follow)은 배수를 쓰지 않는다."""
    import inspect
    from gt_control.rack import board_return
    from gt_control.common.scene_scan import SPEED, Scan
    assert Scan.quick == 1.0 and gt.VoiceGive.quick == 1.0
    assert "quick" not in inspect.getsource(board_return.Return.follow)
    for times in (1.0, 2.0):
        sent, move = [], object.__new__(tidy.Tidy)
        move.quick, move.robot = times, SimpleNamespace(posj=lambda: np.zeros(6), start_joint=lambda q, v: sent.append(v))
        move.watch = lambda start, left, limit, note: (start(), sent.append(limit))
        move.joint_to(np.full(6, 80.0), "")
        assert sent == [SPEED * times, 80 / (SPEED * times) * 2 + 8]
    for bad in ("0.5", "3", "inf"):
        with pytest.raises(gt.argparse.ArgumentTypeError):
            gt.quick(bad)


@pytest.mark.parametrize("side", [1, -1])
def test_망치를_집게발_쪽으로_치우쳐_닿을_때까지_내려_놓음(claw, side):
    claw.return_value = side
    a = arm([[2, 3]])
    assert a.run() is True and a.held is None and not a.engaged
    g = a.found.grasp
    tool = {**a.tool, "width": g.width, "grip": g.ratio * g.length - 30.0}
    spot = hang.held(a.opened, tool, a.camera_up)[:3, 3] - np.mean([h[1] for h in a.hooks], 0)
    way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
    right = hang.held(a.down, tool, a.camera_up)[:2, 0]                    # 책상에서 볼 때, 걸면 오른쪽이 될 방향
    claw_right = np.sign(side * right @ [-way[1], way[0]])
    assert abs(spot @ a.rack.r - tidy.SEAT * claw_right) < 3               # 목이 가운데에서 집게발 쪽으로 8mm
    assert abs(spot @ a.rack.u - 2.75 - (a.high - a.touch)) < 4            # 닿은 높이에서 벌렸다


def test_내려도_후크에_안_닿으면_놓지_않음():
    a = arm([[2, 3]])
    a.touch = None
    with pytest.raises(gt.Stop, match="닿지 않아"):
        a.run()
    assert a.held is not None and a.opened is None


def test_집게발을_못_가리면_가운데로_걺(claw):
    """12-30 17:22 실기: 사진 구석의 망치를 집게발을 모른다며 집지 않았다."""
    claw.return_value = 0
    a = arm([[2, 3]])
    held = dict(grip=70.0)
    a.tool = dict(way="head", thick=25.0)
    a.bgr = a.K = a.seen_from = None
    a.found = SimpleNamespace(grasp=SimpleNamespace(handle_deg=0.0, point=(0, 0), ratio=0.5, length=180.0), floor=0.0)
    assert a.settle(held, None) is held


def test_책상_밖_나무가_붙어_보여도_집게발을_가림():
    """머리 바로 옆에 어두운 나무(밝기 100)가 닿아 있다."""
    dark = np.full((200, 240), 200, np.uint8)
    dark[:, :60] = 100                                                       # 나무
    dark[70:100, 45:195] = 30                                                # 머리
    dark[100:200, 108:132] = 60                                              # 손잡이
    dark[70:78, 150:166] = dark[92:100, 150:166] = 200                       # 때리는 쪽의 잘록한 목
    level = cv2.threshold(dark, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[0]
    sides = [tidy.head_side((dark <= level * part).astype(np.uint8), 2) for part in (1.0, 0.8, 0.65)]
    assert next(v for v in sides if v) == -1                                 # 그림 오른쪽 끝이 굵으니 집게발은 그림 왼쪽. claw_side의 그림은 좌우가 뒤집혀 있어 -1이다


def test_집게발_방향을_머리_모양으로_가림():
    """오른쪽은 가늘어지는 집게발, 왼쪽은 목이 잘록하고 끝이 굵은 때리는 쪽. 카메라는 500mm 위에서 똑바로 내려다본다."""
    real = CLAW_SIDE
    K = np.array([[1000.0, 0, 320], [0, 1000.0, 240], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.diag([1.0, -1.0, -1.0]), [0, 0, 500]           # 화면 오른쪽이 +x, 아래쪽이 -y
    img = np.full((480, 640, 3), 200, np.uint8)
    cv2.fillPoly(img, [np.int32([[290, 240], [350, 240], [395, 285], [395, 300], [290, 300]])], (40, 40, 40))
    cv2.rectangle(img, (272, 255), (292, 285), (40, 40, 40), -1)
    cv2.rectangle(img, (246, 245), (272, 295), (40, 40, 40), -1)
    cv2.rectangle(img, (305, 300), (335, 470), (40, 40, 40), -1)
    end, way = np.array([0.0, 0.0]), np.array([0.0, 1.0])                   # 머리 끝은 (320, 240), 머리는 화면 위쪽
    assert real(img, K, T, end, way, 0.0) == -1                             # 오른쪽이 집게발
    assert real(img[:, ::-1].copy(), K, T, end, way, 0.0) == 1
    flat = np.full_like(img, 200)
    cv2.rectangle(flat, (250, 240), (390, 300), (40, 40, 40), -1)
    cv2.rectangle(flat, (305, 300), (335, 470), (40, 40, 40), -1)
    assert real(flat, K, T, end, way, 0.0) == 0                             # 양쪽이 같으면 모른다


def test_못_본_곳은_빈_것으로_보고_본_물건은_피함():
    from gt_control.common.space import Space, between
    from gt_control.common.tool_shoot import HOME
    way = between(HOME, np.array([40, 10, 80, 0, 90, 0.0]))
    space = Space(0.0, np.array(HOME, float))
    assert not space.clear(way)                                      # 다른 프로그램은 그대로 막는다
    space.trust = True
    assert space.clear(way)
    hand = hang.forward(way[-1])[-1][:3, 3]
    space.solid |= ((space.centers - hand) ** 2).sum(-1) < 60 ** 2
    space.refresh()
    assert not space.clear(way)
    assert tidy.Tidy.home_first and tidy.Look.home_first and gt.VoiceGive.home_first


def test_사진_끝에_잘린_것은_두_번째_공구로_세지_않음(tmp_path):
    """12-30 실기: 책상 밖에 잘려 보이는 검은 공구 때문에 몽키를 '두 개 이상'이라며 건너뛰었다."""
    photos(tmp_path, down(400, 0))
    half = np.array([[1200, 500], [1279, 500], [1279, 600], [1200, 600]], float)
    whole = row("monkey_wrench", 300, 300, 0.7)
    for score in (0.6, 0.9):                                              # 잘린 것이 더 확실해 보여도 온전한 쪽
        found, many = tidy.desk_tools(tmp_path, rows=[[whole, dict(name="monkey_wrench", conf=score, outline=half)]])
        assert not many and found["monkey_wrench"][:, 0].max() < 400     # 온전한 것은 화면 왼쪽(x가 작은 쪽)


def test_두_사진에_나온_공구는_하나로_셈(tmp_path):
    far, near = down(390, -120), down(390, 80)
    photos(tmp_path, far, near)
    both, one, long = (300, -40, 330, 30), (500, 200, 530, 300), (600, -180, 630, 210)
    found, many = tidy.desk_tools(tmp_path, rows=[
        [seen("wrench", far, both), seen("hammer", far, long, 0.8)],
        [seen("wrench", near, both, 0.7), seen("pliers", near, one), seen("hammer", near, long, 0.8)]])
    assert not many and set(found) == {"wrench", "pliers", "hammer"}
    assert np.allclose([*found["wrench"][:, :2].min(0), *found["wrench"][:, :2].max(0)], both, atol=1)
    assert np.allclose([*found["hammer"][:, :2].min(0), *found["hammer"][:, :2].max(0)], long, atol=1)      # 양쪽에서 잘린 것은 이어 붙인다


def test_다른_자리의_같은_공구는_둘로_세고_흰_판_밖은_뺌(tmp_path):
    far, near = down(390, -120), down(390, 80)
    photos(tmp_path, far, near)
    a, b, out = (300, -200, 330, -100), (300, 150, 330, 250), (10, 150, 40, 250)
    assert tidy.desk_tools(tmp_path, rows=[[seen("wrench", far, a)], [seen("wrench", near, b)]]) == ({}, ["wrench"])
    found, many = tidy.desk_tools(tmp_path, rows=[[seen("wrench", far, a)], [seen("wrench", near, out)]])
    assert not many and np.allclose(found["wrench"][:, :2].min(0), a[:2], atol=1)
    found, many = tidy.desk_tools(tmp_path, rows=[[], [seen("wrench", near, out)]])      # 하나뿐이면 판 밖이어도 그대로 둔다
    assert not many and "wrench" in found


class Eye(tidy.Look, Camera):
    """걸이판과 책상을 찍는 팔. 길은 진짜로 계산하고 이동은 적기만 한다."""
    begun = told = quiet = True
    ask = tidy.Look.ask
    check_empty = lambda self: None                              # 그대로 두면 유선랜의 진짜 그리퍼에 접속한다

    def __init__(self):
        Camera.__init__(self)
        self.cancel = SimpleNamespace(is_set=lambda: False)


def test_흰_판이_두_장에_다_들어오고_가운데가_겹침():
    s = Eye()
    P = np.array([(x, y, s.table) for x in range(100, 761, 20) for y in range(-310, 301, 10)], float)
    a, b = (s.inside(s.project(s.camera(q), P)) for q in tidy.DESK)
    assert (a | b).all() and np.ptp(P[a & b][:, 1]) >= 200
    for q in tidy.DESK:
        assert s.camera(q)[2, 2] < -0.9999 and (np.abs(q) <= hang.RANGE - hang.ROOM).all()


def test_걸이판과_책상_두_장을_찍고_책상_위에_섬(tmp_path, monkeypatch):
    monkeypatch.setattr(tidy.settings, "DATA_DIR", str(tmp_path))
    s = Eye()
    folder = Path(s.run("all"))
    assert s.moves == ["이동: 걸이판", "이동: 책상 1", "이동: 책상 2"] and np.allclose(s.q, tidy.DESK[1])
    views = json.loads((folder / "views.json").read_text())["views"]
    assert np.allclose([v["joints"] for v in views], [*tidy.DESK, tidy.overview.RACK])      # 걸이판이 늘 마지막
    assert all((folder / (v["name"] + end)).is_file() for v in views for end in (".png", "_depth.png"))


def test_걸이판_앞에_서_있으면_그_자리에서_찍고_홈으로(tmp_path, monkeypatch):
    monkeypatch.setattr(tidy.settings, "DATA_DIR", str(tmp_path))
    s = Eye()
    s.q = s.q_now = tidy.overview.RACK.copy()
    folder = Path(s.run("rack"))
    assert s.moves == ["이동: 홈포즈"] and np.allclose(s.q, tidy.HOME)
    views = json.loads((folder / "views.json").read_text())["views"]
    assert len(views) == 1 and np.allclose(views[0]["joints"], tidy.overview.RACK)


@pytest.mark.parametrize("frees", [True, False])
def test_옆_공구에_막힌_것은_다른_것을_건_뒤에_한_번_더_함(monkeypatch, frees):
    asked = []

    def hang_one(self, name, spot, places, hung, things, after=None):
        asked.append(name)
        if name == "hammer" and not (frees and len(asked) > 1):
            raise tidy.Blocked("손가락이 내려갈 자리에 다른 물건이 있습니다.")
        return places[0]
    monkeypatch.setattr(tidy.Tidying, "hang_one", hang_one)
    monkeypatch.setattr(tidy.Tidying, "photo", lambda self, area, board: ("", {"hammer": [3, 4], "wrench": [7]}, [], []) if area == "rack" else ("", {}, [], []))
    monkeypatch.setattr(tidy.Tidying, "go_home", lambda self: None)
    monkeypatch.setattr(tidy, "desk_tools", lambda folder, sizes, eyes=None: ({"hammer": square(300, 300), "wrench": square(600, 300)}, []))
    task = SimpleNamespace(state=SimpleNamespace(tell=lambda *a: None), quiet=True, stuck=False, check_start=lambda: None,
                           cancel=SimpleNamespace(is_set=lambda: False), note=lambda f, what: None, moved=lambda *a: None)
    places = SimpleNamespace(state=lambda: dict(homes={}))
    done, failed, _ = tidy.Tidying(task, None, SCENE, places).run()
    assert asked == ["hammer", "wrench", "hammer"]
    assert (set(done), set(failed)) == (({"hammer", "wrench"}, set()) if frees else ({"wrench"}, {"hammer"}))


@pytest.mark.parametrize("second", [True, False])
def test_못_집으면_한_번만_다시_집는다(monkeypatch, second):
    asked = []

    def hang_one(self, name, spot, places, hung, things, after=None):
        asked.append(name)
        if not (second and len(asked) > 1):
            raise tidy.Stop("잡지 못했습니다(오므린 폭 15.9mm). 다시 실행하세요.")
        return places[0]
    monkeypatch.setattr(tidy.Tidying, "hang_one", hang_one)
    monkeypatch.setattr(tidy.Tidying, "photo", lambda self, area, board: ("", {"hammer": [3, 4]}, [], []) if area == "rack" else ("", {}, [], []))
    monkeypatch.setattr(tidy.Tidying, "go_home", lambda self: None)
    monkeypatch.setattr(tidy, "desk_tools", lambda folder, sizes, eyes=None: ({"hammer": square(300, 300)}, []))
    task = SimpleNamespace(state=SimpleNamespace(tell=lambda *a: None), quiet=True, stuck=False, check_start=lambda: None,
                           cancel=SimpleNamespace(is_set=lambda: False), note=lambda f, what: None, moved=lambda *a: None)
    done, failed, _ = tidy.Tidying(task, None, SCENE, SimpleNamespace(state=lambda: dict(homes={}))).run()
    assert asked == ["hammer", "hammer"] and (set(done) == {"hammer"}) == second and bool(failed) != second
