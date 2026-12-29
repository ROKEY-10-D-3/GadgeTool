import pytest

from gt_bringup.camera_share import BEST, WORST, Budget


def play(fps, mbps, viewers, full, seconds=20, camera=30):
    """화질 80에서 full 바이트인 화면을 30fps로 넣는다. 뒤쪽 절반의 (fps, Mbps, 화질)"""
    budget, sent = Budget(fps, mbps), []
    for i in range(seconds * camera):
        now = 100 + i / camera
        if budget.due(now):
            size = int(full * budget.quality / BEST)
            if budget.allow(size, viewers, now) and i >= seconds * camera / 2:
                sent.append(size * viewers)
    return len(sent) / (seconds / 2), sum(sent) * 8e-6 / (seconds / 2), budget.quality


def test_여유가_있으면_화질과_프레임을_모두_유지():
    fps, mbps, quality = play(15, 30, 1, 150_000)
    assert fps == pytest.approx(15, abs=0.5) and quality == BEST and mbps < 30


@pytest.mark.parametrize("viewers", [1, 2, 3])
def test_상한을_넘지_않고_프레임은_유지(viewers):
    fps, mbps, quality = play(15, 30, viewers, 280_000)
    assert mbps <= 30.5 and fps >= 13.5 and quality >= WORST


def test_화질을_다_낮춰도_넘치면_프레임을_거름():
    fps, mbps, quality = play(15, 5, 3, 300_000)
    assert mbps <= 5.1 and quality == WORST and 0 < fps < 15


def test_카메라_주기와_나누어떨어지지_않는_fps():
    assert play(12, 100, 1, 1000)[0] == pytest.approx(12, abs=1)


@pytest.fixture
def shared(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from sensor_msgs.msg import Image
    from gt_bringup import camera_share

    robot, team, clock = Mock(), Mock(), Mock()
    monkeypatch.setattr(camera_share, "time", clock)
    clock.monotonic.return_value = 10
    robot.declare_parameter.side_effect = lambda name, default: SimpleNamespace(value=default)
    pub = team.create_publisher.return_value
    pub.topic_name = "/camera_view/compressed"
    subs = [SimpleNamespace(node_name="listen")]
    pub.get_subscription_count.side_effect = lambda: len(subs)
    team.get_subscriptions_info_by_topic.return_value = subs
    camera_share.share(robot, team)
    watch = robot.create_timer.call_args_list[0].args[1]
    watch()
    team.get_subscriptions_info_by_topic.assert_called_once_with(pub.topic_name)
    robot.create_subscription.assert_called_once()
    raw = robot.create_subscription.call_args.args[2]
    subs.append(SimpleNamespace(node_name="gt_ui"))
    watch()
    _, topic, program, _ = robot.create_subscription.call_args.args
    assert topic == "program_view/compressed"
    image = Image(width=8, height=8, step=24, encoding="bgr8", data=bytes(192))
    return robot, pub, clock, subs, watch, program, lambda: raw(image)


def test_팀이_볼_때만_안내를_받고_끊기면_원본으로(shared):
    from sensor_msgs.msg import CompressedImage

    robot, pub, clock, subs, watch, program, raw = shared
    frame = CompressedImage(format="jpeg", data=bytes(500_000))
    program(frame)
    clock.monotonic.return_value = 10.1
    program(frame)                      # 두 명에게 보낸 첫 장으로 상한을 넘겨 쉰다
    clock.monotonic.return_value = 11.0
    raw()
    pub.publish.assert_called_once_with(frame)
    clock.monotonic.return_value = 11.2
    raw()
    assert bytes(pub.publish.call_args.args[0].data).startswith(b"\xff\xd8")
    subs.pop()                          # 마지막 브라우저를 닫아도 음성 노드는 남는다
    watch()
    robot.destroy_subscription.assert_called_once_with(robot.create_subscription.return_value)


def test_전송_사이에_한_장만_온_안내도_보냄(shared):
    from sensor_msgs.msg import CompressedImage

    robot, pub, clock, _, _, program, raw = shared
    flush = robot.create_timer.call_args_list[1].args[1]
    raw()
    clock.monotonic.return_value = 10.04
    raw()
    pub.publish.reset_mock()
    frame = CompressedImage(format="jpeg", data=b"program")
    clock.monotonic.return_value = 10.05
    program(frame)
    pub.publish.assert_not_called()
    clock.monotonic.return_value = 10.08
    flush()
    clock.monotonic.return_value = 10.2
    flush()
    pub.publish.assert_called_once_with(frame)
