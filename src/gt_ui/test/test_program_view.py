from unittest.mock import Mock

from sensor_msgs.msg import CompressedImage, Image

from gt_ui import links


def test_카메라를_볼_때만_구독하고_안내가_끊기면_원본으로(monkeypatch):
    node, clock = Mock(), Mock()
    monkeypatch.setattr(links, "time", clock)
    link = links.RosLink(node)
    node.create_subscription.reset_mock()
    node.create_subscription.side_effect = lambda kind, name, callback, qos: name
    link.camera()
    node.create_subscription.assert_not_called()
    link.viewers = 1
    link.camera()
    raw, program = node.create_subscription.call_args_list
    assert program.args[1] == "program_view/compressed"
    image = Image(width=8, height=8, step=24, encoding="bgr8", data=bytes(192))
    clock.monotonic.return_value = 10
    program.args[2](CompressedImage(data=b"program"))
    clock.monotonic.return_value = 10.9
    raw.args[2](image)
    assert link.jpeg == b"program"
    clock.monotonic.return_value = 11.1
    raw.args[2](image)
    assert link.jpeg.startswith(b"\xff\xd8")
    link.viewers = 0
    link.camera()
    assert {c.args[0] for c in node.destroy_subscription.call_args_list} == {links.CAMERA, program.args[1]}

    remote = links.RosLink(node, lan=True)
    node.create_subscription.reset_mock()
    remote.viewers = 1
    remote.camera()
    node.create_subscription.assert_called_once()
    assert node.create_subscription.call_args.args[1] == links.LAN_CAMERA
    node.destroy_subscription.reset_mock()
    remote.viewers = 0
    remote.camera()
    node.destroy_subscription.assert_called_once_with(links.LAN_CAMERA)
