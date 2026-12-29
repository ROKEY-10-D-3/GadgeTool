import threading
import time

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

from gt_bringup.fakes import FakeControl, FakeVision
from gt_interfaces.action import DeliverTool
from gt_interfaces.srv import GetToolPosition


@pytest.fixture
def ros():
    rclpy.init(domain_id=95)
    vision, control, user = FakeVision(), FakeControl(), rclpy.create_node("user")
    vision.set_parameters([Parameter("delay", value=0.0)])
    control.set_parameters([Parameter("step_sec", value=0.15)])
    executor = MultiThreadedExecutor()
    for node in (vision, control, user):
        executor.add_node(node)
    thread = threading.Thread(target=executor.spin)
    thread.start()
    service = user.create_client(GetToolPosition, "get_tool_position")
    action = ActionClient(user, DeliverTool, "deliver_tool")
    assert service.wait_for_service(5) and action.wait_for_server(5)
    yield vision, control, service, action
    executor.shutdown()
    thread.join()
    for node in (vision, control, user):
        node.destroy_node()
    rclpy.shutdown()


def wait(future):
    end = time.time() + 8
    while not future.done():
        assert time.time() < end, "답이 오지 않음"
        time.sleep(0.01)
    return future.result()


def ask(service, tool="hammer", ratio=0.0):
    return wait(service.call_async(GetToolPosition.Request(tool=tool, ratio=ratio)))


def goal(service):
    found = ask(service)
    return DeliverTool.Goal(tool="hammer", grasp=found.grasp, width=found.width)


def test_위치를_받아_전달까지(ros):
    _, _, service, action = ros
    seen = []
    handle = wait(action.send_goal_async(goal(service), feedback_callback=lambda m: seen.append((m.feedback.state, m.feedback.holding))))
    answer = wait(handle.get_result_async())
    assert answer.status == GoalStatus.STATUS_SUCCEEDED and answer.result.success and not answer.result.holding
    assert seen == [("approach", False), ("grasp", False), ("lift", True), ("move", True), ("release", True)]


@pytest.mark.parametrize("when, releases", [("approach", False), ("move", True)])
def test_취소하면_잡고_있을_때만_내려놓고_끝남(ros, when, releases):
    _, _, service, action = ros
    seen, reached = [], threading.Event()

    def feedback(m):
        seen.append(m.feedback.state)
        if m.feedback.state == when:
            reached.set()
    handle = wait(action.send_goal_async(goal(service), feedback_callback=feedback))
    assert reached.wait(5)
    wait(handle.cancel_goal_async())
    answer = wait(handle.get_result_async())
    assert answer.status == GoalStatus.STATUS_CANCELED and not answer.result.holding
    assert (seen[-1] == "release") is releases
    assert wait(action.send_goal_async(goal(service))).accepted      # 끝난 뒤에는 새 일을 받는다


def test_하는_일이_있으면_거절(ros):
    _, _, service, action = ros
    first = wait(action.send_goal_async(goal(service)))
    assert first.accepted and not wait(action.send_goal_async(goal(service))).accepted
    wait(first.get_result_async())


def test_집기_실패(ros):
    _, control, service, action = ros
    control.set_parameters([Parameter("fail", value="grasp")])
    answer = wait(wait(action.send_goal_async(goal(service))).get_result_async())
    assert answer.status == GoalStatus.STATUS_ABORTED and not answer.result.success and not answer.result.holding


def test_모르는_공구와_비율(ros):
    _, _, service, _ = ros
    assert not ask(service, "banana").success
    assert abs(ask(service, ratio=0.4).ratio - 0.4) < 1e-6 and ask(service).ratio > 0


def test_공구_이름은_공통_표에_있음():
    from gt_bringup.fakes import TOOLS
    from gt_bringup.tools_pub import TOOLS as SEEN
    from gt_voice.tools import NAMES
    assert set(TOOLS) | SEEN <= set(NAMES)
