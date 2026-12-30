"""문장 → 작업 콜백 → 찾기·재기·빼기·건네기 → 위치 기록. 가짜 팔과 카메라를 쓴다. 저장소 루트에서 pytest로 실행."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gt_task import give_task as gt
from gt_task import no_enter as ne
from gt_task import tool_task as tt
from gt_voice.command import parse

CONTROL_TEST = Path(__file__).resolve().parents[1] / "src/gt_control/test"
sys.path.insert(0, str(CONTROL_TEST))
try:
    from test_board_give import CFG, SCENE, Fake, bg, bl, result, scene_scan, tg
finally:
    sys.path.pop(0)

ALIASES = {"망치": {"hammer"}, "해머": {"hammer"}, "펜치": {"pliers"}}


class Arm(gt.VoiceGive, Fake):
    def close(self):
        pass                                                    # 실제 ROS와 그리퍼 연결이 없다


@pytest.fixture
def world(monkeypatch, tmp_path):
    now = [0.0]
    monkeypatch.setattr(tg, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s)))
    db, node, arm = Mock(), Mock(), Arm()
    node.get_node_names.return_value = []
    node.get_parameter.return_value.value = True
    arm.cfg, arm.K, arm.result, arm.notes, arm.leaned = CFG, bl.K, result(), [], []
    arm.space, arm.save = SimpleNamespace(clear=lambda way: True), lambda folder: None
    monkeypatch.setattr(bg, "ToolEyes", Mock())
    monkeypatch.setattr(bg, "spot_tools", lambda *a: ([5, 6], [("wrench", [8])], [], []))
    monkeypatch.setattr(gt, "Places", lambda: db)
    monkeypatch.setattr(gt, "scene_dir", lambda: SCENE)
    monkeypatch.setattr(gt, "VoiceGive", lambda cfg: arm)
    monkeypatch.setattr(gt.settings, "load", lambda: CFG)
    monkeypatch.setattr(gt.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(gt.grip, "robot_lock", nullcontext)
    monkeypatch.setattr(scene_scan, "wait_depth", lambda rig, clock: clock())
    monkeypatch.setitem(sys.modules, "gt_control.hung_look", SimpleNamespace(measure=arm.measure))
    task = gt.GiveTask(node)
    task.record_db = True
    states, tell = [], task.state.tell
    task.state.tell = lambda kind, text: (states.append((kind, text)), tell(kind, text))

    def say(text):
        cmd = parse(text, ALIASES)
        task.put(tt.VoiceCommand(action=cmd.action, tool=cmd.tool))
        task.job.result(90)
        return states[-1]
    yield SimpleNamespace(task=task, arm=arm, db=db, say=say, states=states)
    task.close()


def test_망치_달라고_하면_찾아서_건네고_DB에_적음(world):
    kind, text = world.say("해머 줘")
    assert (kind, text) == ("완료", "망치를 건넸어요.")
    assert world.arm.held is None and not world.arm.got and not world.task.stuck
    world.db.hung.assert_called_once_with("hammer", ["r2c13-14", "r2c15-16"], "give_task")      # 사진으로 찾은 5, 6번
    world.db.lies.assert_called_once_with("hammer", gt.HAND, "give_task", left=tt.EMPTY)
    assert any(k == "확인 대기" and "당겨" in t for k, t in world.states)
    assert any("찾고" in t for _, t in world.states)


def test_DB의_자리가_틀려도_사진대로_가져옴(world):
    world.db.hung.side_effect = gt.PlaceError("그 후크에는 렌치가 걸려 있습니다.")
    assert world.say("망치 줘")[0] == "완료"
    world.db.lies.assert_called_once()


@pytest.mark.parametrize("text, why", [("펜치 줘", "빼지 못해요")])
def test_못_빼는_공구는_움직이지_않고_거절(world, text, why):
    kind, said = world.say(text)
    assert kind == "거절" and why in said and not world.arm.commands


def test_DB가_없을_때는_움직이지_않음(world):
    world.db.state.side_effect = gt.PlaceError("DB에 연결하지 못했습니다.")
    assert world.say("망치 줘") == ("거절", "공구 DB에 연결하지 못했어요.") and not world.arm.commands


def test_찾는_중에_취소하면_잡지_않고_다음_말을_받음(world, monkeypatch):
    def spot(*a):
        world.task.put(tt.VoiceCommand(action="cancel"))
        return [5, 6], [], [], []
    monkeypatch.setattr(bg, "spot_tools", spot)
    assert world.say("망치 줘")[0] == "취소"
    assert not world.arm.widths and not world.task.stuck
    world.db.lies.assert_not_called()


def test_기다리는_중에_취소하면_쥔_채로_잠금(world):
    def hand(t):
        if t > 2:
            world.task.cancel.set()
        return 0, 0, 0
    world.arm.hand = hand
    kind, _ = world.say("망치 줘")
    assert world.arm.got and world.task.stuck and ("잠김" in [k for k, _ in world.states])
    world.db.lost.assert_called_once()
    world.db.lies.assert_not_called()


def test_이동을_멈추는_기능이_이어져_있음():
    names = [c.__name__ for c in gt.VoiceGive.__mro__]
    assert names.index("Guard") < names.index("Give")
    assert any("moving" in c.__dict__.get("watch", SimpleNamespace(__code__=SimpleNamespace(co_names=()))).__code__.co_names
               for c in tt.VoiceTake.__mro__) == any("moving" in c.__dict__.get("watch", SimpleNamespace(
                   __code__=SimpleNamespace(co_names=()))).__code__.co_names for c in gt.VoiceGive.__mro__)


def test_되물을_말이면_시작하지_않음(monkeypatch):
    monkeypatch.setattr(gt, "ToolDB", lambda: SimpleNamespace(tool_aliases=lambda: ALIASES))
    assert gt.heard("망치 줘").tool == "hammer"
    with pytest.raises(gt.Stop, match="어떤 공구"):
        gt.heard("줘")

    def broken():
        raise gt.ToolDBError("401")
    monkeypatch.setattr(gt, "ToolDB", lambda: SimpleNamespace(tool_aliases=broken))
    with pytest.raises(gt.Stop, match="NEO4J_PASSWORD"):
        gt.heard("망치 줘")


def test_켜_두고_이어서_칠_수_있음(monkeypatch):
    lines, done = ["정리해\n", "\n", "줘\n", "망치 줘\n", "q\n"], [True]
    monkeypatch.setattr(gt, "ToolDB", lambda: SimpleNamespace(tool_aliases=lambda: ALIASES))
    monkeypatch.setattr(gt.sys, "stdin", SimpleNamespace(isatty=lambda: True, readline=lambda: lines.pop(0)))
    monkeypatch.setattr(gt.select, "select", lambda *a: ([1], [], []))
    task = Mock()
    task.job.done = lambda: done[0]
    assert all(gt.typed(task) for _ in range(4)) and not gt.typed(task)
    assert [c.args[0].action for c in task.put.call_args_list] == ["tidy", "deliver"]      # 못 알아들은 말은 넘기지 않는다
    done[0], lines[:] = False, ["q\n"]
    assert gt.typed(task) and lines                                      # 일하는 동안의 q는 작업이 읽는다


def test_Enter_없이_말만으로_건네고_놓은_뒤에는_움직이지_않음(world, monkeypatch):
    world.task.quiet = True
    monkeypatch.setattr(ne, "NOTICE", 0.2)
    assert world.say("망치 줘") == ("완료", "망치를 건넸어요.")
    assert world.arm.asked == [] and world.arm.commands[-1] == "공구를 들고 홈포즈로"
    assert sum("초 뒤에 움직" in t for _, t in world.states) == 1


@pytest.fixture
def quiet():
    p = object.__new__(gt.VoiceGive)
    p.quiet, p.cancel = True, Mock(is_set=lambda: False)
    p.check_stop = lambda: p.check_cancel()
    return p


def test_Enter를_대신_답하는_것과_멈추는_것(quiet, monkeypatch):
    monkeypatch.setattr(ne, "NOTICE", 0.0)
    assert quiet.ask("  걸이판을 찍습니다. Enter = 시작, q = 취소: ", "") == ""
    assert quiet.ask("  찍습니다. 시작하려면 Enter (끝내기 q): ", "") == ""
    assert quiet.ask("  Enter = 다시 기다리기, q = 쥔 채 끝내기: ", "") == ""
    assert quiet.ask("  공구를 빼고 떨어진 뒤 Enter = 홈포즈로(손목이 돕니다), q = 이대로 끝내기: ", "") == "q"
    for text in ("  2번 후크가 비었는지 확실하지 않습니다. 눈으로 보고 비었으면 Enter = 계속", "  치운 뒤 Enter = 이어서"):
        with pytest.raises(gt.Stop, match="눈으로 확인할"):
            quiet.ask(text, "")


def test_알리는_동안_멈추라고_하면_출발하지_않음(quiet):
    quiet.cancel.is_set = lambda: True
    with pytest.raises(gt.Stop, match="정지"):
        quiet.ask("  Enter = 시작, q = 취소: ", "")


def test_적으라고_하지_않으면_DB는_읽기만_함(world):
    world.task.record_db = gt.GiveTask.record_db
    assert world.say("망치 줘")[0] == "완료"
    assert {c[0] for c in world.db.method_calls} == {"state"}


@pytest.mark.parametrize("text", ["정리해", "쉿! 정리해", "바닥정리해", "바닥 정리해 줘", "자, 바닥에 있는 거 정리해", "바닥에 있는 공구 다 정리해 줘"])
def test_정리해는_바닥의_공구를_다_거는_것(text):
    assert (gt.heard(text).action, gt.heard(text).tool) == ("tidy", "")


@pytest.mark.parametrize("text", ["정리하지 마", "아니, 정리해", "망치, 정리해", "바닥 정리하지 마"])
def test_말리거나_공구를_말하면_전부_걸지_않음(text, monkeypatch):
    monkeypatch.setattr(gt, "ToolDB", lambda: Mock(tool_aliases=lambda: {"망치": "hammer"}))
    try:
        assert gt.heard(text).action != "tidy"
    except gt.Stop:
        pass
