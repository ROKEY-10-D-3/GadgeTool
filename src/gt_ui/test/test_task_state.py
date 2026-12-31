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


def test_단계가_바뀔_때만_걸린_시간과_함께_알림(link):
    link.news = Mock()
    link.receive("[tool_task] 확인 중 · 길을 보고 있어요.")
    links.time.monotonic.return_value = 11
    link.receive("[tool_task] 확인 중 · 길을 보고 있어요.")
    link.receive(f"[tool_task] 확인 중 · 길을 보고 있어요. {links.BUSY}")
    links.time.monotonic.return_value = 12
    assert link.step_age() == 2
    link.receive("[tool_task] 중단 · 길이 막혔어요.")
    assert [c.args for c in link.news.call_args_list] == [
        ("확인 중", "길을 보고 있어요.", None, None), ("중단", "길이 막혔어요.", "확인 중", 2)]
    assert link.dropped() is None
    links.time.monotonic.return_value = 20
    assert link.step_age() is None
    assert link.dropped()[:2] == ("중단", "길이 막혔어요.") and link.dropped() is None      # 한 번만
    link.receive("[tool_task] 완료 · 놓았어요.")
    assert link.news.call_args.args == ("완료", "놓았어요.", None, None)


def test_실패는_다음_완료까지_남김():
    desk = SimpleNamespace(say=Mock(), failed=None, voice=SimpleNamespace(speaker=None))
    Desk.task_news(desk, "중단", "막혔어요.", "이동 중", 12.4)
    assert desk.failed["text"] == "막혔어요." and desk.say.call_args.args == ("warn", "공구 작업 중단: 막혔어요. (앞 단계 '이동 중' 12초)")
    Desk.task_news(desk, "대기", "기다려요.", "중단", 10)
    Desk.task_news(desk, "확인 중", "봐요.", "대기", 5)
    assert desk.failed
    Desk.task_news(desk, "완료", "놓았어요.", "이동 중", 5)
    assert desk.failed is None


def test_랜에서는_작업_상태로_받을_노드를_판단(link):
    assert link.ready("deliver")                          # 같은 컴퓨터에서는 노드 수로 안다
    link.lan = True
    pubs = link.node.get_publishers_info_by_topic
    pubs.return_value = [SimpleNamespace(node_name="lan_bridge")]
    assert link.ready("deliver") is False and link.ready("hold") is None and link.ready("cancel")
    link.receive("[tool_task] 대기 · 준비")
    assert link.ready("deliver")
    pubs.return_value = []
    assert not link.ready("deliver")


def test_다른_노드의_오래된_글에는_시간을_붙임(link):
    link.receive("[ruler_task] 잡고 있어요")
    links.time.monotonic.return_value = 200
    assert link.task_state()[1] == "[ruler_task] 잡고 있어요 (3분 전)"
