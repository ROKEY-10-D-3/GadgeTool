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


def main():
    connect("lan_bridge", carry_topics)


if __name__ == "__main__":
    main()
