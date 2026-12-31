"""작업 중의 걸이판 기록과 늦게 온 카메라 자료."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from gt_task.places import SCENE, Board, PlaceError
from gt_ui import links
from gt_ui.server import ShelfDesk
from gt_ui.shelf import Shelf


def test_저장_지연과_실패_뒤_DB_복구():
    link = links.RosLink(Mock())
    desk = SimpleNamespace(link=link, turn=Mock())
    db = Mock()
    db.saved.return_value = db.looked.return_value = db.chosen_hooks.return_value = None
    db.board = Board(SCENE)
    db.sync.return_value = {"hooks": [{"id": "a", "no": 1, "tools": [{"tool": "hammer"}]}],
                            "homes": {}, "lying": [{"tool": "wrench", "place": "책상", "seen_at": 0}]}
    shelf = Shelf(ShelfDesk(desk), db)
    shelf.look()

    def ask(text, how="말"):
        assert shelf.hear(how, text, lambda: {"망치": {"hammer"}, "렌치": {"wrench"}})
        return desk.turn.call_args.args[3]

    link.state(SimpleNamespace(data="[tool_task] 확인 중 · 공구 위치를 기록하고 있어요."))
    for text in ("망치 어디 있어", "렌치 어디 있어", "1번 후크 봐봐", "거치대 상태 알려줘"):
        assert "확신할 수 없어요" in ask(text)
    db.state.side_effect = PlaceError("연결 끊김")
    shelf.look()
    assert not shelf.now["ok"]
    link.state(SimpleNamespace(data="[tool_task] 잠김 · 망치를 옮겼지만 위치를 저장하지 못했어요."))
    shelf.look()
    assert shelf.now["ok"]
    assert "기록을 확인" in ask("망치 어디 있어", "글") and "1번" not in ask("망치 어디 있어")
    assert "책상에" in ask("렌치 어디 있어")
    link.state(SimpleNamespace(data="[tool_task] 대기 · 준비"))
    assert "1번에 걸려" in ask("망치 어디 있어")


@pytest.mark.parametrize("lan, skew", [(False, 0), (True, 120), (True, -120)])
def test_끊긴_뒤_재수신(monkeypatch, lan, skew):
    clock = SimpleNamespace(monotonic=Mock(return_value=100), time=Mock(return_value=1000))
    monkeypatch.setattr(links, "time", clock)
    link = links.RosLink(Mock(), lan)
    image = link.small if lan else link.image

    def receive(at):
        header = SimpleNamespace(stamp=SimpleNamespace(sec=at, nanosec=0))
        image(SimpleNamespace(header=header, data=bytes(192), width=8, height=8, step=24, encoding="bgr8"))
        link.points("live", SimpleNamespace(header=header, data=bytes(16), point_step=16))
        link.take_tools(json.dumps({"stamp": at, "size": [8, 8], "tools": []}))

    receive(999 + skew)
    clock.monotonic.return_value = 101
    clock.time.return_value = 1001
    receive(1000 + skew)
    assert link.camera_ok() and link.scan("live") and link.seen_tools()
    count = link.count
    clock.monotonic.return_value = 130
    clock.time.return_value = 1030
    receive(1000 + skew)
    assert link.count == count and not link.camera_ok() and not link.scan("live") and not link.seen_tools()
    receive(1030 + skew)
    assert link.camera_ok() and link.scan("live") and link.seen_tools()
