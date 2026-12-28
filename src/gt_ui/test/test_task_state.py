"""작업별 안내와 로봇 노트북 연결을 따로 확인한다."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gt_ui import links
from gt_ui.server import Desk


@pytest.fixture
def link(monkeypatch):
    clock = SimpleNamespace(monotonic=Mock(return_value=10))
    monkeypatch.setattr(links, "time", clock)
    link = links.RosLink(Mock())
    link.receive = lambda text: link.state(SimpleNamespace(data=text))
    return link


def test_출처별로_보관(link):
    assert link.task_state() == ("", "")
    link.receive("[tool_task] 확인 대기 · 잠김 여부를 보세요.")
    link.receive("[ruler_task] 처음")
    link.receive("이름 없음")
    link.receive("[ruler_task] 두 번째")
    link.receive("[tool_task] 잠김 · ")
    link.receive("[tool_task] 모름 · 오류")
    assert link.task_state() == ("확인 대기", "확인 대기 · 잠김 여부를 보세요.\n[ruler_task] 두 번째\n이름 없음")
    link.receive("")
    assert "이름 없음" not in link.task_state()[1]


@pytest.mark.parametrize("kind", ["잠김", "이동 중", "확인 대기"])
def test_다른_글이_와도_3초_뒤_만료(link, kind):
    link.receive(f"[tool_task] {kind} · 공구")
    links.time.monotonic.return_value = 12.99
    assert link.task_state()[0] == kind
    link.receive("[ruler_task] 자")
    links.time.monotonic.return_value = 13
    color, text = link.task_state()
    assert "공구 작업 상태를 받을 수 없어요" in text and "[ruler_task] 자" in text
    assert ("잠김" in text) == (color == "잠김") == (kind == "잠김")
    link.receive("[tool_task] 대기 · 준비")
    assert link.task_state() == ("대기", "대기 · 준비\n[ruler_task] 자")


def test_브리지와_작업은_별개(link):
    pubs = link.node.get_publishers_info_by_topic
    pubs.return_value = [SimpleNamespace(node_name="tool_task")]
    assert not link.bridge()
    pubs.assert_called_with("task_state")
    pubs.return_value = [SimpleNamespace(node_name="lan_bridge")]
    link.listeners = lambda: 1
    desk = SimpleNamespace(link=link, robot=None, now=None, mode="remote")
    assert Desk.common(desk)["connected"] and not Desk.common(desk)["task"]
    link.receive("[tool_task] 잠김 · 담당자를 불러 주세요.")
    for _ in range(2):
        now = Desk.common(desk)
        assert now["task_kind"] == "잠김" and "담당자" in now["task"]
