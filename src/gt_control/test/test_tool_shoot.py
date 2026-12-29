from unittest.mock import Mock

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from rclpy.qos import ReliabilityPolicy

from gt_control import tool_shoot as shoot


def test_화면을_닫으면_멈추고_다시_열면_풀림(monkeypatch):
    node, clock = Mock(), Mock()
    node.get_clock.return_value.now.return_value.to_msg.return_value = Time(sec=10)
    monkeypatch.setattr(shoot, "time", clock)
    clock.monotonic.return_value = 0.0
    web = shoot.Web(node)
    _, topic, qos = node.create_publisher.call_args.args
    assert topic == "program_view/compressed" and qos.depth == 1 and qos.reliability == ReliabilityPolicy.BEST_EFFORT
    pub = node.create_publisher.return_value
    pub.get_subscription_count.return_value = 0
    assert web.lost()
    pub.get_subscription_count.return_value = 1
    assert not web.lost()
    img = np.zeros((8, 8, 3), np.uint8)
    web.show(img)
    web.show(img)
    pub.publish.assert_called_once()
    frame = pub.publish.call_args.args[0]
    assert frame.format == "jpeg" and bytes(frame.data).startswith(b"\xff\xd8")
    pub.get_subscription_count.return_value = 0
    clock.monotonic.return_value = shoot.WEB_LOST - 0.1
    assert not web.lost()
    clock.monotonic.return_value = shoot.WEB_LOST + 0.1
    assert web.lost()
    pub.get_subscription_count.return_value = 1
    assert not web.lost()


def test_보는_사람이_없으면_팔과_그리퍼를_움직이지_않음():
    from gt_control.tool_pick import Pick
    p = object.__new__(Pick)
    p.web, p.rg, p.robot, p.force = Mock(), Mock(), Mock(), 20
    p.web.lost.return_value = True
    go = Mock()
    with pytest.raises(shoot.Stop, match="보는 사람"):
        shoot.Shoot.watch(p, go, lambda: (0.0, 0.0), 1.0, "공구 재기")
    with pytest.raises(shoot.Stop, match="보는 사람"):
        p.fingers(10.0)
    go.assert_not_called()
    p.rg.move.assert_not_called()
