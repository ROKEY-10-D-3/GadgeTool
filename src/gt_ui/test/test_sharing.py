"""노드를 켜지 않고 실제 메시지와 QoS로 공유 경로를 확인한다."""
from unittest.mock import Mock

import numpy as np
import pytest
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSCompatibility, QoSProfile,
                       ReliabilityPolicy, qos_check_compatible)
from rclpy.serialization import deserialize_message, serialize_message
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String

from gt_bringup import camera_share, cloud_share, lan_bridge
from gt_control.common import auto_calib, scene_scan, settings, space, tool_shoot
from gt_ui.links import LAN_CAMERA, RosLink


class Node:
    def __init__(self):
        self.pubs, self.subs, self.timers = {}, {}, {}
        self.get_logger = Mock()

    def create_publisher(self, kind, name, qos):
        pub = Mock(kind=kind, qos=qos)
        pub.get_subscription_count.return_value = 0
        self.pubs[name] = pub
        return pub

    def create_subscription(self, kind, name, callback, qos):
        self.subs[name.lstrip("/")] = Mock(kind=kind, qos=qos, callback=callback)
        return name

    def destroy_subscription(self, name):
        del self.subs[name.lstrip("/")]

    def create_timer(self, period, callback):
        self.timers[callback.__name__] = callback

    def create_client(self, kind, name):
        self.client = Mock(kind=kind)
        return self.client

    def get_clock(self):
        from rclpy.clock import Clock
        return Clock()

    def declare_parameter(self, name, value):
        return Mock(value=value)


def check(pub, sub, depth=1, reliable=False):
    assert pub.kind == sub.kind
    profiles = [QoSProfile(depth=q) if isinstance(q, int) else q for q in (pub.qos, sub.qos)]
    for q in profiles:
        assert q.history == HistoryPolicy.KEEP_LAST and q.depth == depth
        assert q.durability == DurabilityPolicy.VOLATILE
        assert q.reliability == (ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)
    assert qos_check_compatible(*profiles)[0] != QoSCompatibility.ERROR


def test_랜으로_옮기는_방향과_화면():
    robot, team, ui = Node(), Node(), Node()
    lan_bridge.carry_topics(robot, team)
    assert set(robot.pubs) == set(team.subs) == {"voice_command"}
    assert set(team.pubs) == set(robot.subs) == {"task_state", "tools_seen"}
    link = RosLink(ui, lan=True)
    camera_share.share(robot, team)
    link.viewers = 1
    ui.timers["camera"]()
    check(team.pubs["camera_view/compressed"], ui.subs["camera_view/compressed"])
    check(ui.pubs["voice_command"], team.subs["voice_command"], 10, True)
    check(robot.pubs["voice_command"], ui.subs["voice_command"], 10, True)
    for name, depth in (("task_state", 10), ("tools_seen", 1)):
        check(team.pubs[name], robot.subs[name], depth, depth == 10)
        check(team.pubs[name], ui.subs[name], depth, depth == 10)
    message = String(data='{"size":[1280,720],"tools":[]}')
    robot.subs["tools_seen"].callback(message)
    team.pubs["tools_seen"].publish.assert_called_once_with(message)
    robot.get_logger.assert_not_called()
    ui.subs["tools_seen"].callback(deserialize_message(serialize_message(message), String))
    assert link.seen_tools()["tools"] == []


@pytest.mark.parametrize("lan", [False, True])
def test_보는_쪽에만_한_번_계산해_보냄(monkeypatch, lan):
    monkeypatch.setattr(settings, "load", lambda: {"calibration": "fake.npy"})
    monkeypatch.setattr(settings, "path", lambda name: name)
    monkeypatch.setattr(np, "load", lambda path: np.eye(4))
    monkeypatch.setattr(auto_calib, "forward", lambda q: [np.eye(4)])
    cloud = Mock(return_value=(np.ones((1, 3)), np.zeros((1, 2), int)))
    monkeypatch.setattr(scene_scan, "cloud", cloud)
    body = Mock(return_value=(np.zeros((1, 3)), np.array([10.])))
    monkeypatch.setattr(space, "body", body)
    robot, team, ui = Node(), Node() if lan else None, Node()
    cloud_share.share(robot, team)
    link = RosLink(ui, lan=lan)
    ui.timers["space"]()
    assert not link.scan_subs
    link.lookers = 1
    ui.timers["space"]()
    names = {"scan/map", "scan/live"}
    if lan:
        names.add("scan/robot")
    assert set(link.scan_subs) == names
    for name in names:
        check((team or robot).pubs[name], ui.subs[name], reliable=name == "scan/map")

    joints = JointState(name=[f"joint_{i}" for i in range(1, 7)], position=[0.] * 6)
    for t in (1, 2):
        joints.header.stamp.sec = t
        robot.subs["dsr01/joint_states"].callback(joints)
    robot.subs["camera/color/camera_info"].callback(CameraInfo())
    for topic, encoding, step in (("color", "bgr8", 3), ("aligned_depth_to_color", "16UC1", 2)):
        image = Image(header=joints.header, width=1, height=1, encoding=encoding, step=step, data=bytes(step))
        robot.subs[f"camera/{topic}/image_raw"].callback(image)
    for timer in robot.timers.values():
        timer()
    cloud.assert_not_called()
    body.assert_not_called()

    for name in names:
        (team or robot).pubs[name].get_subscription_count.return_value = 1
    robot.pubs["scan/live"].get_subscription_count.return_value = 1
    for timer in robot.timers.values():
        timer()
    cloud.assert_called_once()
    if lan:
        assert body.call_count == 2
        robot.pubs["scan/map"].publish.assert_not_called()
        robot.pubs["scan/robot"].publish.assert_not_called()
        assert robot.pubs["scan/live"].publish.call_args.args[0] is team.pubs["scan/live"].publish.call_args.args[0]
    for name in names:
        pub = (team or robot).pubs[name]
        pub.publish.assert_called_once()
        ui.subs[name].callback(deserialize_message(serialize_message(pub.publish.call_args.args[0]), pub.kind))
        assert link.scan(name.split("/")[1])
    link.lookers = 0
    ui.timers["space"]()
    assert not any(name.startswith("scan/") for name in ui.subs)


def test_랜_없이_안쪽만(monkeypatch, tmp_path):
    monkeypatch.setenv("GT_CLOUD_LOCAL", "1")
    monkeypatch.setenv("GT_INSIDE_DOMAIN", "103")
    monkeypatch.setenv("CYCLONEDDS_URI", "")
    monkeypatch.setenv("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")
    monkeypatch.setattr(lan_bridge.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(lan_bridge, "wired_address", Mock(return_value=None))
    monkeypatch.setattr(lan_bridge, "run", Mock())
    cloud_share.main()
    lan_bridge.wired_address.assert_not_called()
    lan_bridge.run.assert_called_once_with("cloud_share", cloud_share.share, 103, None, None)
    for main in (camera_share.main, lan_bridge.main):
        with pytest.raises(SystemExit, match="유선랜 주소"):
            main()


def test_원격_화면을_닫고_음성만_남으면_멈춤(monkeypatch):
    robot, team, ui, node, clock = (Mock() for _ in range(5))
    monkeypatch.setattr(tool_shoot, "time", clock)
    clock.monotonic.return_value = 10
    link = RosLink(ui, lan=True)
    ui.create_subscription.side_effect = lambda kind, name, callback, qos: name
    team.get_subscriptions_info_by_topic.side_effect = lambda topic: (
        [Mock(node_name="listen")] + ([Mock(node_name="gt_ui")] if link.sub == LAN_CAMERA else []))
    robot.declare_parameter.side_effect = lambda name, default: Mock(value=default)
    subs = set()
    robot.create_subscription.side_effect = lambda kind, name, callback, qos: subs.add(name) or name
    robot.destroy_subscription.side_effect = subs.remove
    camera_share.share(robot, team)
    watch = robot.create_timer.call_args_list[0].args[1]
    web = tool_shoot.Web(node)
    node.create_publisher.return_value.get_subscription_count.side_effect = lambda: int("program_view/compressed" in subs)

    def view(n):
        link.viewers = n
        link.camera()
        watch()

    view(1)
    assert not web.lost()
    view(0)
    clock.monotonic.return_value += tool_shoot.WEB_LOST
    assert web.lost()
    view(1)
    assert not web.lost()


def test_외력은_보는_쪽이_있을_때만_묻고_답이_없어도_막히지_않음(monkeypatch):
    pytest.importorskip("dsr_msgs2")
    from rclpy.task import Future
    robot, team, ui = Node(), Node(), Node()
    lan_bridge.carry_force(robot, team)
    ask, client, pub = robot.timers["ask_force"], robot.client, team.pubs["tool_force"]
    client.call_async.side_effect = lambda request: Future()
    ask()
    client.call_async.assert_not_called()

    link = RosLink(ui, lan=True)
    ui.timers["watch_force"]()
    assert "tool_force" not in ui.subs
    link.watchers = 1
    ui.timers["watch_force"]()
    check(pub, ui.subs["tool_force"])

    pub.get_subscription_count.return_value = 1
    futures = [Future(), Future(), Future()]
    client.call_async.side_effect = futures
    ask(), ask()
    assert client.call_async.call_count == 1                 # 앞의 답을 기다리는 동안 더 묻지 않는다
    monkeypatch.setattr(lan_bridge, "FORCE_LOST", 0.0)
    ask()
    client.remove_pending_request.assert_called_once_with(futures[0])
    assert client.call_async.call_count == 2

    futures[1].set_result(Mock(success=True, tool_force=[1.0, -2.0, 3.5, 0, 0, 0]))
    futures[1]._callbacks and [call(futures[1]) for call in futures[1]._callbacks]
    sent = pub.publish.call_args.args[0]
    ui.subs["tool_force"].callback(deserialize_message(serialize_message(sent), type(sent)))
    assert link.force() == (1, [1.0, -2.0, 3.5])
    link.push = (1, link.push[1] - 2, link.push[2])
    assert link.force() == (1, None)                         # 끊기면 옛 값을 보이지 않는다
    link.watchers = 0
    ui.timers["watch_force"]()
    assert "tool_force" not in ui.subs


def test_웹캠은_보는_동안만_랜으로_주고받음(monkeypatch):
    from gt_bringup import camera_share
    from gt_control.measure import webcam_stream
    robot, team, laptop, made = Node(), Node(), Node(), {}

    class Stream:
        def __init__(self, wanted, show, quality):
            made.update(wanted=wanted, show=show)

        def start(self):
            return self
    monkeypatch.setattr(webcam_stream, "WebcamStream", Stream)
    laptop.count_publishers = lambda name: 0
    camera_share.share_webcam(robot, team)
    pub = team.pubs["webcam_view/compressed"]
    link = RosLink(laptop, lan=True)
    link.watch_webcam()
    assert "webcam_view/compressed" not in laptop.subs and "camera_share" in link.webcam.state()["note"]
    made["show"](b"jpeg")
    assert not pub.publish.called and not made["wanted"]()                  # 볼 사람이 없으면 보내지 않는다
    link.webcam.viewers = pub.get_subscription_count.return_value = 1
    link.watch_webcam()
    check(pub, laptop.subs["webcam_view/compressed"])
    made["show"](b"jpeg")
    laptop.subs["webcam_view/compressed"].callback(pub.publish.call_args.args[0])
    assert link.webcam.jpeg == b"jpeg" and link.webcam.state() == {"ok": True, "note": ""}
    link.webcam.viewers = 0
    link.watch_webcam()
    assert "webcam_view/compressed" not in laptop.subs
