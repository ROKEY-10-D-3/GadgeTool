"""다른 담당의 노드가 없을 때 대신 켜는 가짜 노드. 로봇과 카메라에 연결하지 않는다.

  ros2 run gt_bringup fake_vision      GetToolPosition에 정해진 위치를 답한다
  ros2 run gt_bringup fake_control     DeliverTool을 시간만 보내며 흉내 낸다

fail 파라미터로 실패를 흉내 낸다. 실행 중에도 바꿀 수 있다: ros2 param set /fake_control fail grasp
"""
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node

from gt_interfaces.action import DeliverTool
from gt_interfaces.srv import GetToolPosition

TOOLS = {"hammer": 0.022, "cutter": 0.032, "screwdriver": 0.028, "monkey_wrench": 0.029, "file": 0.022, "ruler": 0.028}   # 폭(m)


class FakeVision(Node):
    def __init__(self):
        super().__init__("fake_vision")
        self.declare_parameter("fail", "")             # 비어 있지 않으면 이 글을 이유로 실패한다
        self.declare_parameter("delay", 0.5)
        self.create_service(GetToolPosition, "get_tool_position", self.answer)
        self.get_logger().info("가짜 위치 노드입니다. 카메라를 쓰지 않습니다.")

    def answer(self, request, response):
        time.sleep(self.get_parameter("delay").value)
        why = self.get_parameter("fail").value
        if not why and request.tool not in TOOLS:
            why = f"보이지 않는 공구입니다: {request.tool}"
        if not why and not 0 <= request.ratio < 1:
            why = f"비율은 0 이상 1 미만이어야 합니다: {request.ratio}"
        response.success, response.message = not why, why
        if response.success:
            g = response.grasp
            g.header.frame_id, g.header.stamp = "camera_color_optical_frame", self.get_clock().now().to_msg()
            g.pose.position.z = 0.59                   # 카메라 바로 아래 59cm
            g.pose.orientation.w = 1.0
            response.width, response.ratio = TOOLS[request.tool], request.ratio or 0.25
        self.get_logger().info(f"{request.tool} -> {why or '찾음'}")
        return response


class FakeControl(Node):
    STEPS = (("approach", False), ("grasp", False), ("lift", True), ("move", True), ("release", True))

    def __init__(self):
        super().__init__("fake_control")
        self.declare_parameter("fail", "")             # 이 단계에서 실패한다. approach, grasp, lift, move, release
        self.declare_parameter("step_sec", 1.0)
        self.busy = False
        self.server = ActionServer(self, DeliverTool, "deliver_tool", self.run, goal_callback=self.accept,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT, callback_group=ReentrantCallbackGroup())
        self.get_logger().info("가짜 집기 노드입니다. 로봇을 움직이지 않습니다.")

    def accept(self, goal):
        """한 번에 하나만 한다. 앞의 일이 끝나기 전에 온 요청은 거절한다."""
        if self.busy or not goal.tool or not goal.grasp.header.frame_id or not 0 < goal.width < 0.1:
            self.get_logger().warning("하는 일이 있거나 요청이 잘못되어 거절합니다.")
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def step(self, handle, state, holding, stoppable=True):
        """한 단계를 흉내 낸다. 도중에 취소되면 False"""
        self.get_logger().info(f"{handle.request.tool}: {state}")
        handle.publish_feedback(DeliverTool.Feedback(state=state, holding=holding))
        end = time.monotonic() + self.get_parameter("step_sec").value
        while time.monotonic() < end:
            if stoppable and handle.is_cancel_requested:
                return False
            time.sleep(0.02)
        return True

    def run(self, handle):
        try:
            for state, holding in self.STEPS:
                done = self.step(handle, state, holding, stoppable=state != "release")
                if done and state == self.get_parameter("fail").value:
                    if holding and state != "release":
                        self.step(handle, "release", True, stoppable=False)
                    handle.abort()
                    return DeliverTool.Result(success=False, message=f"{state} 실패", holding=state == "release")
                if not done:
                    if holding:                        # 잡고 있으면 내려놓은 뒤에 취소를 끝낸다
                        self.step(handle, "release", True, stoppable=False)
                    handle.canceled()
                    return DeliverTool.Result(success=False, message="취소함", holding=False)
            if handle.is_cancel_requested:             # 내려놓는 중에 온 취소. 이미 다 놓았다
                handle.canceled()
                return DeliverTool.Result(success=False, message="취소함", holding=False)
            handle.succeed()
            return DeliverTool.Result(success=True, message="전달함", holding=False)
        finally:
            self.busy = False


def spin(kind):
    rclpy.init()
    node = kind()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def vision():
    spin(FakeVision)


def control():
    spin(FakeControl)
