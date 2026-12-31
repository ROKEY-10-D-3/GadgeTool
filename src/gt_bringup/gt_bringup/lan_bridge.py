"""로봇 노트북 안(lo)의 ROS와 유선랜의 ROS 사이에서 정해 둔 토픽만 옮긴다. 로봇 노트북에서 켠다.

  ros2 run gt_bringup lan_bridge

드라이버와 카메라는 로봇 노트북 안에만 둔다. 그래서 다른 노트북이 로봇에 직접 명령할 수 없고, 큰 영상이 랜을 막지도 않는다.
다른 노트북은 lan.bash를 source하고 켠다(docs/network.md).
"""
import os
import subprocess
import sys
import tempfile

SUBNET = "192.168.1."
FORCE = "/dsr01/dsr_controller2/aux_control/get_tool_force"
FORCE_EVERY, FORCE_LOST = 0.2, 2.0      # 외력을 묻는 간격과 답을 포기하는 시간(초)
INSIDE = """<CycloneDDS xmlns="https://cdds.io/config">
<Domain id="{inside}"><General><Interfaces><NetworkInterface name="lo" multicast="true"/></Interfaces>
<AllowMulticast>true</AllowMulticast></General></Domain>
"""
LAN = """<Domain id="{lan}"><General><Interfaces><NetworkInterface address="{address}"/></Interfaces>
<AllowMulticast>false</AllowMulticast></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>30</MaxAutoParticipantIndex>
<Peers><Peer address="{address}"/></Peers></Discovery></Domain>
"""


def wired_address():
    out = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True, check=True).stdout
    found = [word.split("/")[0] for word in out.split() if word.startswith(SUBNET) and "/" in word]
    return found[0] if found else None


def connect(name, work, *, local=False):
    """work(robot, team)를 부른다. local이면 안쪽만 켜고 team은 None이다."""
    address = None if local else wired_address()
    if not local and not address:
        sys.exit(f"유선랜 주소({SUBNET}x)가 없습니다. 랜선을 확인하세요.")
    inside = int(os.getenv("GT_INSIDE_DOMAIN", "70"))
    lan = None if local else int(os.getenv("GT_LAN_DOMAIN", "71"))
    if inside == lan:
        sys.exit("안쪽과 유선랜의 도메인 번호가 같으면 안 됩니다.")
    with tempfile.NamedTemporaryFile("w", prefix="gt_bridge_", suffix=".xml", delete=False) as f:
        f.write(INSIDE.format(inside=inside))
        if address:
            f.write(LAN.format(lan=lan, address=address))
        f.write("</CycloneDDS>")
    os.environ.update(CYCLONEDDS_URI="file://" + f.name, RMW_IMPLEMENTATION="rmw_cyclonedds_cpp")
    try:
        run(name, work, inside, lan, address)
    finally:
        os.unlink(f.name)


def run(name, work, inside, lan, address):
    import rclpy                                       # 위에서 정한 통신 설정으로 켜지게 나중에 부른다
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    domains = [inside, lan] if address else [inside]
    contexts = [rclpy.Context() for _ in domains]
    nodes = []
    for context, domain in zip(contexts, domains):
        rclpy.init(context=context, domain_id=domain, signal_handler_options=SignalHandlerOptions.NO)
        nodes.append(rclpy.create_node(name, context=context))
    work(nodes[0], nodes[1] if address else None)
    nodes[0].get_logger().info(f"로봇 도메인 {inside}" + (f", 유선랜 도메인 {lan} ({address})" if address else "만 씁니다."))
    executors = [SingleThreadedExecutor(context=c) for c in contexts]
    for executor, node in zip(executors, nodes):
        executor.add_node(node)
    try:
        while True:
            executors[0].spin_once(timeout_sec=0.01)
            if address:
                executors[1].spin_once(timeout_sec=0)      # 조용한 랜 쪽을 기다리느라 로봇 쪽 토픽이 밀리지 않게
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for executor, node, context in zip(executors, nodes, contexts):
            executor.shutdown()
            node.destroy_node()
            context.try_shutdown()


def carry_topics(robot, team):
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    from gt_interfaces.msg import VoiceCommand

    def carry(kind, name, source, target, arrow="", qos=10):
        publisher = target.create_publisher(kind, name, qos)

        def pass_on(message):
            if arrow:
                robot.get_logger().info(f"{arrow} {name}: {message}")
            publisher.publish(message)
        source.create_subscription(kind, name, pass_on, qos)

    carry(VoiceCommand, "voice_command", team, robot, "랜 -> 로봇")
    carry(String, "task_state", robot, team, "로봇 -> 랜")
    carry(String, "tools_seen", robot, team, qos=QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))


def carry_force(robot, team):
    """드라이버에 외력을 물어 랜으로 보낸다. 랜에서 받는 화면이 있을 때만 묻고, 답을 기다리느라 다른 토픽을 막지 않는다."""
    import time

    from geometry_msgs.msg import Vector3Stamped
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    try:
        from dsr_msgs2.srv import GetToolForce
    except ImportError:
        robot.get_logger().warning("dsr_msgs2가 없어 외력은 보내지 않습니다. source env.bash를 확인하세요.")
        return
    publisher = team.create_publisher(Vector3Stamped, "tool_force", QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    client = robot.create_client(GetToolForce, FORCE)
    waiting = {"answer": None, "since": 0.0}

    def answered(future):
        if waiting["answer"] is future:
            waiting["answer"] = None
        if future.cancelled() or future.exception() or not future.result().success:
            return
        message = Vector3Stamped()
        message.header.stamp, message.header.frame_id = robot.get_clock().now().to_msg(), "base"
        message.vector.x, message.vector.y, message.vector.z = map(float, future.result().tool_force[:3])
        publisher.publish(message)

    def ask_force():
        if waiting["answer"] is not None:
            if time.monotonic() - waiting["since"] < FORCE_LOST:
                return
            client.remove_pending_request(waiting["answer"])       # 드라이버가 꺼지면 답이 영영 오지 않는다
            waiting["answer"] = None
        if publisher.get_subscription_count() and client.service_is_ready():
            waiting.update(answer=client.call_async(GetToolForce.Request(ref=0)), since=time.monotonic())
            waiting["answer"].add_done_callback(answered)
    robot.create_timer(FORCE_EVERY, ask_force)


def carry(robot, team):
    carry_topics(robot, team)
    carry_force(robot, team)


def main():
    connect("lan_bridge", carry)


if __name__ == "__main__":
    main()
