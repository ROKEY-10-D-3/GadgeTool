"""작업을 시작할 때만 공구를 다시 읽는지. ROS, 로봇, DB 없이 본다."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gt_control.common.robot import Stop
from gt_task import give_task as gt
from gt_task import tool_task as tt


@pytest.fixture(params=[tt.ToolTask, gt.GiveTask])
def task(request, monkeypatch):
    node = Mock()
    node.get_node_names.return_value = []
    monkeypatch.setattr(tt.grip, "robot_lock", Mock(side_effect=Stop("여기까지")))      # 로봇을 잡기 전에 끝낸다
    monkeypatch.setattr(gt.stores, "stands", lambda *a: True)
    out = request.param(node)
    out.result = Mock()
    yield out
    out.close()


def test_로봇을_잡기_전에_한_번만_다시_읽는다(task, monkeypatch):
    seen = []
    monkeypatch.setattr(tt.tools, "refresh", lambda: seen.append(tt.grip.robot_lock.called))
    task.put(SimpleNamespace(action="deliver", tool="hammer", hooks=[]))
    task.job.result(5)
    assert seen == [False] and tt.grip.robot_lock.called


def test_다시_읽지_못해도_작업은_한다(task, monkeypatch):
    monkeypatch.setattr(tt.tools, "refresh", Mock(side_effect=RuntimeError("깨진 문서")))
    task.put(SimpleNamespace(action="deliver", tool="hammer", hooks=[]))
    task.job.result(5)
    assert tt.grip.robot_lock.called


def test_읽는_동안에도_멈춤을_바로_받는다(task, monkeypatch):
    waiting, go = threading.Event(), threading.Event()
    monkeypatch.setattr(tt.tools, "refresh", lambda: (waiting.set(), go.wait(5)))
    task.put(SimpleNamespace(action="deliver", tool="hammer", hooks=[]))
    assert waiting.wait(5)
    task.put(SimpleNamespace(action="stop", tool="", hooks=[]))
    assert task.cancel.is_set() and not go.is_set()          # 다시 읽기가 끝나기 전에 이미 멈춤을 받았다
    go.set()
    task.job.result(5)


def test_일하는_동안에는_다시_읽지_않는다(monkeypatch):
    task = SimpleNamespace(job=Mock(done=lambda: False), renew=Mock())
    assert gt.typed(task) and not task.renew.called
