from unittest.mock import Mock

import numpy as np
import pytest
from builtin_interfaces.msg import Time
from rclpy.qos import ReliabilityPolicy

from gt_control.common import tool_shoot as shoot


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
    from gt_control.pick.tool_pick import Pick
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


def test_빈_책상을_건너뛰면_새_공구_바퀴만_남음():
    assert [r["name"] for r in shoot.make_rounds(["가", "나"])] == ["empty", "g1_front", "g1_back", "test1"]
    rounds = shoot.make_rounds(["가", "나"], empty=False)
    assert [r["name"] for r in rounds] == ["g1_front", "g1_back", "test1"]
    assert all(r["tools"] == ["가", "나"] for r in rounds)


@pytest.mark.parametrize("args, first", [(["plan", "2"], "empty"), (["plan", "2", "--no-empty"], "front"), (["plan", "--no-empty", "2"], "front")])
def test_명령에서_빈_책상을_건너뜀(monkeypatch, args, first):
    show = Mock()
    monkeypatch.setattr(shoot, "show_plan", show)
    monkeypatch.setattr(shoot.sys, "argv", ["tool_shoot", *args])
    shoot.main()
    rounds = show.call_args.args[0]
    assert rounds[0]["kind"] == first and len(rounds[-1]["tools"]) == 2


def test_빈_책상_없이_첫_바퀴를_찍음(tmp_path):
    """기준 사진이 없어도 안내를 그리고, 첫 바퀴부터 끝까지 간다."""
    s = object.__new__(shoot.Shoot)
    s.old, s.start, s.plan, s.zone = None, [400.0, 0, 300, 0, 180, 0], [], [np.array([[300.0, -80, 0], [500, -80, 0], [500, 80, 0], [300, 80, 0]])]
    s.X, s.table, s.target = np.eye(4), 0.0, np.array([400.0, 0, 0])
    s.ex, s.ey, s.K = np.array([1.0, 0, 0]), np.array([0, -1.0, 0]), np.array([[900, 0, 640], [0, 900, 360], [0, 0, 1.0]])
    s.robot, s.ready, s.fresh, done, said = Mock(), lambda: True, Mock(), [], []
    s.robot.posx.return_value = s.start

    def ask(text, note, draw=None):
        marks, paint = draw()
        assert paint(np.zeros((720, 1280, 3), np.uint8)).any()      # 놓을 자리는 그대로 그린다
        said.append([m[0] for m in marks])
        return ""
    s.ask, s.round = ask, lambda out, r: done.append(r["name"])
    s.run(shoot.make_rounds(["가", "나"], empty=False), str(tmp_path))
    assert done == ["g1_front", "g1_back", "test1"]
    assert "눈으로 보고" in said[0][0] and said[0][1:] == ["가", "나"]
    s.fresh.assert_not_called()                                     # 빈 책상 기준 사진도 찍지 않는다


@pytest.mark.parametrize("args", [["--webcam"], ["--webcam", "가,,나"], ["--webcam", "가,가"], ["--webcam", "--no-empty"]])
def test_웹캠_이름이_없거나_겹치면_시작하지_않음(monkeypatch, args):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setattr("sys.argv", ["tool_shoot", "plan", "3", *args])
    with pytest.raises(SystemExit):
        shoot.main()


def test_웹캠이_안_되어도_로봇_촬영은_이어_감(monkeypatch, tmp_path):
    from gt_control.measure import webcam_shoot

    def broken(names, out):
        raise shoot.Stop("웹캠 없음")
    monkeypatch.setattr(webcam_shoot, "session", broken)
    shoot.shoot_webcam(["가"], str(tmp_path))


def test_손_검사는_따로_끌_때만_꺼짐():
    dep = np.full((720, 1280), 250, np.uint16)
    s = object.__new__(shoot.Shoot)
    s.X, s.K = np.eye(4), np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
    s.points = lambda dep, u, v, T: np.c_[u * 0.0, v * 0.0, np.full(len(u), 100.0)]      # 책상보다 10cm 높은 물체
    s.flash = lambda dep, pose, target, high: np.zeros(len(high), bool)
    s.no_hand = False
    assert s.hand(dep, [0, 0, 340, 0, 180, 0], np.zeros(3))
    s.no_hand = True
    assert not s.hand(dep, [0, 0, 340, 0, 180, 0], np.zeros(3))
