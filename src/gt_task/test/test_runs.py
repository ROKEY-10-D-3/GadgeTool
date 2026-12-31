"""작업 기록. 로봇과 DB 없이 확인한다."""
import json
from types import SimpleNamespace

import pytest

from gt_task import runs
from gt_task.task_state import TaskState


@pytest.fixture
def record(monkeypatch, tmp_path):
    monkeypatch.setattr(runs.settings, "DATA_DIR", str(tmp_path))
    now = [1000.0]
    log = runs.RunLog("give_task", lambda: now[0])
    return log, now


def test_단계마다_시간을_재고_사람을_기다린_시간은_뺀다(record):
    log, now = record
    state = TaskState(SimpleNamespace())                   # 발행은 안 되어도 기록은 한다
    state.runs = log
    log.start("get", "hammer")
    assert runs.load()[0]["result"] == ""                  # 도중에 꺼져도 시작한 것은 남는다
    for kind, text, sec in [("확인 중", "찾기", 2), ("이동 중", "공구 앞으로", 3), ("이동 중", "공구 앞으로", 2), ("확인 대기", "당겨 주세요", 9)]:
        state.tell(kind, text)
        now[0] += sec
    log.moved("hammer", ["r2c13-14", "r2c15-16"], "작업자 손")
    state.tell("완료", "망치를 건넸어요.")
    state.tell("완료", "뒤늦은 말")
    run, = runs.load()
    assert [(s["name"], s["sec"]) for s in run["steps"]] == [("찾기", 2), ("공구 앞으로", 5), ("당겨 주세요", 9)]
    assert run["result"] == "완료" and run["why"] == "망치를 건넸어요." and run["moves"][0]["end"] == "작업자 손"
    rows, steps = runs.summary(runs.load())
    assert rows == [("get", "hammer", 1, 1, 7.0)] and steps == [("공구 앞으로", 1, 5.0), ("찾기", 1, 2.0)]


def test_잠긴_뒤의_중단은_잠김으로_남는다(record):
    log, _ = record
    state = TaskState(SimpleNamespace())
    state.runs = log
    log.start("return", "")
    state.tell("잠김", "옮기다 멈췄어요.")
    state.tell("중단", "그 뒤의 말")
    assert runs.load()[0]["result"] == "잠김"
    assert runs.summary(runs.load())[0] == [("return", "", 1, 0, None)]


def test_파일을_못_써도_작업은_이어_감(record, monkeypatch):
    log, _ = record
    monkeypatch.setattr(runs, "folder", lambda: (_ for _ in ()).throw(OSError("꽉 참")))
    log.start("get", "hammer")
    log.step("완료", "끝")


def test_후크와_자리를_나눠_DB에_보낸다(record):
    log, _ = record
    log.start("get", "wrench")
    log.moved("wrench", ["r3c9-10"], "작업자 손")
    log.step("완료", "끝")
    sent = []
    assert runs.send(runs.load(), SimpleNamespace(run=lambda *s: sent.extend(s))) == 1
    move, = sent[-1][1]["moves"]
    assert (move["from_hooks"], move["from_place"], move["to_hooks"], move["to_place"]) == (["r3c9-10"], [], [], ["작업자 손"])
    json.dumps([s[1] for s in sent])
