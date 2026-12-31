"""인식한 공구를 받아 거르고, 오래되면 지우고, 두 화면과 3D에 보내는지 확인한다."""
import json
import math
import time

import pytest
from gt_ui import seen
from gt_ui.links import FakeLink, Link
from gt_ui.moves import Points
from gt_ui.robots import FakeRobot
from gt_ui.server import Desk

HAMMER = {"name": "hammer", "conf": 0.91, "box": [10, 20, 110, 220]}


def message(*tools, **more):
    return json.dumps({"stamp": 1.0, "size": [1280, 720], "tools": list(tools), **more})


def one(**change):
    return seen.clean(message({**HAMMER, **change}))[0]["tools"]


def test_reads_a_tool():
    tool, = one(outline=[[10, 20], [110, 20], [60, 220]], xyz=[400, -50, 20])
    assert tool == {"name": "hammer", "label": "망치", "conf": 0.91, "box": [10, 20, 110, 220],
                    "outline": [[10, 20], [110, 20], [60, 220]], "xyz": [400, -50, 20]}
    assert one()[0]["outline"] is None and one()[0]["xyz"] is None


@pytest.mark.parametrize("change", [
    {"name": "spoon"}, {"name": None}, {"name": ["hammer"]}, {"conf": None}, {"conf": "0.9"}, {"conf": True}, {"conf": 91},
    {"conf": math.nan}, {"box": None}, {"box": [1, 2, 3]}, {"box": [1, 2, "3", 4]}, {"box": [110, 20, 10, 220]},
    {"box": [2000, 20, 2100, 220]}, {"box": [0, 0, math.inf, 5]}, {"box": [0, 0, 10 ** 400, 5]}, {"box": {"x": 1}}])
def test_drops_only_the_bad_tool(change):
    data, bad = seen.clean(message({**HAMMER, **change}, {**HAMMER, "name": "saw"}))
    assert [t["name"] for t in data["tools"]] == ["saw"] and bad == 1


@pytest.mark.parametrize("change", [{"outline": "x"}, {"outline": [[1, 2]]}, {"outline": [[1, 2], [3], [4, 5]]}, {"outline": [1, 2, 3]},
                                    {"xyz": [1, 2]}, {"xyz": [1, 2, math.nan]}, {"xyz": [1, 2, 10 ** 400]}, {"xyz": {}}])
def test_bad_extra_keeps_the_box(change):
    tool, = one(**change)
    assert tool["outline"] is None and tool["xyz"] is None


@pytest.mark.parametrize("text", ["", "망치", "[]", "null", "3", "{}", '{"size": [1, 1], "tools": {}}', message(size=None), message(size=[0, 720]),
                                  message(size=[1280]), message(size=[math.nan, 720]), "[" * 100_000, " " * 300_000, "9" * 5000])
def test_unreadable_message_keeps_the_last_one(text):
    with pytest.raises(ValueError):
        seen.clean(text)
    link = Link()
    link.take_tools(message(HAMMER))
    link.take_tools(text)
    assert link.seen_tools()["tools"][0]["name"] == "hammer"


def test_limits():
    tool, = one(box=[-50, -5, 5000, 700], outline=[[i, i] for i in range(1000)])
    assert tool["box"] == [0, 0, 1280, 700] and 3 <= len(tool["outline"]) <= seen.CORNERS
    data, _ = seen.clean(message(*[{**HAMMER, "conf": i / 100} for i in range(100)]))
    assert len(data["tools"]) == seen.MOST and min(t["conf"] for t in data["tools"]) == 0.8


def test_drops_a_doubtful_name_on_a_sure_tool():
    def names(*tools):
        return [(t["name"], t["conf"]) for t in seen.clean(message(HAMMER, *tools))[0]["tools"]]
    doubt = {"name": "monkey_wrench", "conf": 0.29, "box": [15, 20, 110, 215]}
    assert names(doubt) == [("hammer", 0.91)]
    assert len(names({**doubt, "conf": 0.8})) == 2                         # 둘 다 확실하면 사람이 보고 판단하게 둔다
    assert len(names({**doubt, "box": [90, 20, 190, 215]})) == 2           # 옆에 놓인 다른 공구


def test_gets_old_by_receive_time():
    link = Link()
    assert link.seen_tools() is None
    link.take_tools(message(HAMMER, stamp=time.time() - 9999))            # 다른 노트북의 시계는 보지 않는다
    assert link.seen_tools()["age"] < 0.5
    now, data = link.found
    link.found = (now - 2, data)
    assert 2 <= link.seen_tools()["age"] < 2.5
    link.found = (now - 3.1, data)
    assert link.seen_tools() is None
    link.take_tools(message(HAMMER))
    link.take_tools(message())                                            # 아무것도 없다고 오면 바로 지운다
    assert link.seen_tools()["tools"] == []


def test_labels_in_space():
    data, _ = seen.clean(message({**HAMMER, "xyz": [400, -50, 20]}, {**HAMMER, "name": "saw", "conf": 0.4, "box": [300, 20, 400, 220], "xyz": [1, 2, 3]},
                                 {**HAMMER, "name": "file"}))
    assert seen.labels({**data, "age": 0.1}) == [{"text": "망치", "at": [0.4, -0.05, 0.02], "kind": "seen"},
                                                {"text": "톱?", "at": [0.001, 0.002, 0.003], "kind": "seen"}]
    assert {t["kind"] for t in seen.labels({**data, "age": 2})} == {"seen old"}
    assert seen.labels(None) == []


def test_every_screen_gets_it(tmp_path):
    desk = Desk(FakeRobot(), FakeLink(), "fake", Points(str(tmp_path / "p.json")), 11.6)
    assert desk.user(0)["seen"] is None and desk.space.parts()[1]["practice"] == ""
    desk.link.practice()
    for state in (desk.user(0), desk.full(0)):
        assert {t["name"] for t in state["seen"]["tools"]} == {"hammer", "wrench", "file"}
        json.dumps(state, allow_nan=False)
    about = desk.space.parts()[1]
    assert {"망치", "렌치", "쇠줄?"} <= {t["text"] for t in about["labels"]} and "연습용" in about["practice"]
    assert not desk.link.camera_ok()                                      # 보는 사람이 없으면 그림은 만들지 않는다
    desk.link.viewers = 1
    desk.link.practice()
    assert desk.link.camera_ok() and desk.link.jpeg[:2] == b"\xff\xd8"


def test_real_message(monkeypatch):
    """진짜 ROS 토픽으로 받는다. 이상한 글이 와도 다음 것을 계속 받는다."""
    import rclpy
    from gt_ui.links import RosLink
    from rclpy.executors import SingleThreadedExecutor
    from std_msgs.msg import String
    monkeypatch.setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    context = rclpy.Context()
    rclpy.init(context=context, domain_id=86)                             # 켜져 있는 로봇 쪽으로 가지 않게 떼어 놓는다
    nodes = [rclpy.create_node(name, context=context) for name in ("seen_screen", "seen_camera")]
    executor = SingleThreadedExecutor(context=context)
    for node in nodes:
        executor.add_node(node)
    try:
        link, pub = RosLink(nodes[0]), nodes[1].create_publisher(String, "tools_seen", 10)

        def until(name):
            end = time.monotonic() + 8
            while time.monotonic() < end:
                pub.publish(String(data="{잘못된 글"))
                pub.publish(String(data=message({**HAMMER, "name": name}, stamp=time.time())))
                executor.spin_once(timeout_sec=0.05)
                found = link.seen_tools()
                if found and found["tools"][0]["name"] == name:
                    return True
            return False
        assert until("hammer") and until("saw")
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        context.try_shutdown()
