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
CONFIG = """<CycloneDDS xmlns="https://cdds.io/config">
<Domain id="{inside}"><General><Interfaces><NetworkInterface name="lo" multicast="true"/></Interfaces>
<AllowMulticast>true</AllowMulticast></General></Domain>
<Domain id="{lan}"><General><Interfaces><NetworkInterface address="{address}"/></Interfaces>
<AllowMulticast>false</AllowMulticast></General>
<Discovery><ParticipantIndex>auto</ParticipantIndex><MaxAutoParticipantIndex>30</MaxAutoParticipantIndex>
<Peers><Peer address="{address}"/></Peers></Discovery></Domain>
</CycloneDDS>
"""


def wired_address():
    out = subprocess.run(["ip", "-4", "-o", "addr"], capture_output=True, text=True, check=True).stdout
    found = [word.split("/")[0] for word in out.split() if word.startswith(SUBNET) and "/" in word]
    return found[0] if found else None


def connect(name, work):
    """로봇 쪽과 유선랜 쪽 노드를 하나씩 만들어 work(robot, team)를 부르고, 끌 때까지 돈다."""
    address = wired_address()
    if not address:
        sys.exit(f"유선랜 주소({SUBNET}x)가 없습니다. 랜선을 확인하세요.")
    inside, lan = int(os.getenv("GT_INSIDE_DOMAIN", "70")), int(os.getenv("GT_LAN_DOMAIN", "71"))
    if inside == lan:
        sys.exit("안쪽과 유선랜의 도메인 번호가 같으면 안 됩니다.")
    with tempfile.NamedTemporaryFile("w", prefix="gt_bridge_", suffix=".xml", delete=False) as f:
        f.write(CONFIG.format(inside=inside, lan=lan, address=address))
    os.environ.update(CYCLONEDDS_URI="file://" + f.name, RMW_IMPLEMENTATION="rmw_cyclonedds_cpp")
    try:
        run(name, work, inside, lan, address)
    finally:
        os.unlink(f.name)


def run(name, work, inside, lan, address):
    import rclpy                                       # 위에서 정한 통신 설정으로 켜지게 나중에 부른다
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.signals import SignalHandlerOptions
    contexts = [rclpy.Context(), rclpy.Context()]
    nodes = []
    for context, domain in zip(contexts, (inside, lan)):
        rclpy.init(context=context, domain_id=domain, signal_handler_options=SignalHandlerOptions.NO)
        nodes.append(rclpy.create_node(name, context=context))
    robot, team = nodes
    work(robot, team)
    robot.get_logger().info(f"{address}에서 옮깁니다. 로봇 도메인 {inside}, 유선랜 도메인 {lan}")
    executors = [SingleThreadedExecutor(context=c) for c in contexts]
    for executor, node in zip(executors, nodes):
        executor.add_node(node)
    try:
        while True:
            executors[0].spin_once(timeout_sec=0.01)
            executors[1].spin_once(timeout_sec=0)      # 조용한 랜 쪽을 기다리느라 로봇 쪽 토픽이 밀리지 않게
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for executor, node, context in zip(executors, nodes, contexts):
            executor.shutdown()
            node.destroy_node()
            context.try_shutdown()


def carry_topics(robot, team):
    from std_msgs.msg import String

    from gt_interfaces.msg import VoiceCommand

    into_robot = [(VoiceCommand, "voice_command")]     # 유선랜 -> 로봇. 로봇이 움직일 수 있으니 꼭 필요한 것만 둔다
    out_to_lan = [(String, "task_state")]              # 로봇 -> 유선랜. gt_task의 상태

    def carry(kind, name, source, target, arrow):
        publisher = target.create_publisher(kind, name, 10)

        def pass_on(message):
            robot.get_logger().info(f"{arrow} {name}: {message}")
            publisher.publish(message)
        source.create_subscription(kind, name, pass_on, 10)

    for kind, name in into_robot:
        carry(kind, name, team, robot, "랜 -> 로봇")
    for kind, name in out_to_lan:
        carry(kind, name, robot, team, "로봇 -> 랜")


def main():
    connect("lan_bridge", carry_topics)


if __name__ == "__main__":
    main()
