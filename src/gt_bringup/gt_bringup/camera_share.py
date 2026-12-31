"""카메라 화면을 압축해 유선랜으로 보낸다. 사람이 보는 용도이고, 인식은 로봇 노트북에서 원본으로 한다.

  ros2 run gt_bringup camera_share                                      로봇 노트북에서
  ros2 run gt_bringup camera_share --ros-args -p fps:=10.0 -p mbps:=15.0

보는 사람이 없으면 압축도 전송도 하지 않는다. mbps는 보는 사람 모두에게 보내는 양을 합한 상한이다.
고정 웹캠도 webcam_view/compressed로 보낸다(10fps, 10Mbps 이하).
상한에 가까워지면 프레임을 유지하고 화질을 먼저 낮춘다. 화질을 끝까지 낮춰도 넘칠 때만 프레임을 거른다.
"""
import sys
import time

from gt_bringup.lan_bridge import connect

BEST, WORST = 80, 25       # JPEG 화질
WEBCAM_MBPS = 10.0         # 고정 웹캠이 따로 쓰는 상한


class Budget:
    """보낼 때를 정하고, 한 장에 쓸 수 있는 크기에 맞춰 화질을 조절한다."""

    def __init__(self, fps, mbps):
        self.fps, self.rate = fps, mbps * 1e6 / 8      # 초당 바이트
        self.quality, self.next, self.left, self.last = BEST, 0.0, 0.0, None

    def due(self, now):
        """이 프레임을 보낼 차례인지. 카메라 주기와 어긋나도 평균 fps를 지킨다."""
        if now < self.next - 0.005:
            return False
        self.next = max(self.next + 1 / self.fps, now)
        return True

    def allow(self, size, viewers, now):
        """size 바이트를 viewers명에게 보내도 되는지. 다음 장의 화질도 여기서 정한다."""
        frame = self.rate / self.fps / viewers         # 한 사람에게 보낼 한 장의 크기
        if size > 0.95 * frame:
            self.quality = max(WORST, int(self.quality * max(0.5, 0.85 * frame / size)))
        elif size < 0.7 * frame:
            self.quality = min(BEST, self.quality + 2)
        if self.last is None:
            self.left = 2 * self.rate / self.fps
        else:                                          # 아껴 둔 양은 두 장까지만 쌓는다
            self.left = min(2 * self.rate / self.fps, self.left + (now - self.last) * self.rate)
        self.last = now
        if self.left <= 0:                             # 넘치게 보낸 만큼 쉬어 평균을 지킨다
            return False
        self.left -= size * viewers
        return True


def share(robot, team):
    import cv2
    import numpy as np
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage, Image

    fps = robot.declare_parameter("fps", 15.0).value
    mbps = robot.declare_parameter("mbps", 30.0).value
    source = robot.declare_parameter("image", "/camera/color/image_raw").value
    if fps <= 0 or mbps <= 0:
        sys.exit("fps와 mbps는 0보다 커야 합니다.")
    newest = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    publisher = team.create_publisher(CompressedImage, "camera_view/compressed", newest)
    budget = Budget(fps, mbps)
    count = {"sent": 0, "bytes": 0, "skipped": 0, "since": time.monotonic()}

    program_sub, pending, program_until = None, None, 0.0

    def watch():
        # 음성 노드도 영상을 받지만, 카메라 칸을 열 때만 구독하는 건 gt_ui다.
        nonlocal program_sub, pending, program_until
        subs = team.get_subscriptions_info_by_topic(publisher.topic_name)
        if any(sub.node_name == "gt_ui" for sub in subs):
            if program_sub is None:
                program_sub = robot.create_subscription(CompressedImage, "program_view/compressed", program, newest)
        elif program_sub is not None:
            robot.destroy_subscription(program_sub)
            program_sub, pending, program_until = None, None, 0.0

    def send(message, viewers, now):
        size = len(message.data)
        if not budget.allow(size, viewers, now):
            count["skipped"] += 1
            return False
        publisher.publish(message)
        count["sent"] += 1
        count["bytes"] += size * viewers
        return True

    def flush():
        nonlocal pending
        if pending is None:
            return
        viewers, now = publisher.get_subscription_count(), time.monotonic()
        if now >= program_until:
            pending = None
        elif viewers and budget.due(now) and send(pending, viewers, now):
            pending = None

    def program(message):
        nonlocal pending, program_until
        pending, program_until = message, time.monotonic() + 1.0
        flush()

    def show(message):
        viewers, now = publisher.get_subscription_count(), time.monotonic()
        if not viewers or now < program_until or not budget.due(now):
            return
        if message.encoding not in ("rgb8", "bgr8"):
            robot.get_logger().error(f"모르는 영상 형식입니다: {message.encoding}", throttle_duration_sec=5)
            return
        image = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
        image = image[:, :message.width * 3].reshape(message.height, message.width, 3)
        if message.encoding == "rgb8":
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, budget.quality])[1].tobytes()
        send(CompressedImage(header=message.header, format="jpeg", data=data), viewers, now)

    def report():
        now = time.monotonic()
        spent = now - count["since"]
        if count["sent"] or count["skipped"]:
            robot.get_logger().info(f"{count['sent'] / spent:.1f}fps, {count['bytes'] * 8e-6 / spent:.1f}Mbps, "
                                    f"화질 {budget.quality}, 거른 장 {count['skipped']}")
        count.update(sent=0, bytes=0, skipped=0, since=now)

    robot.create_subscription(Image, source, show, newest)
    robot.create_timer(0.5, watch)
    robot.create_timer(0.02, flush)      # 다음 영상이 오지 않아도 남은 안내 한 장을 보낸다
    robot.create_timer(5.0, report)


def share_webcam(robot, team):
    """고정 웹캠. 화면에서 볼 때만 웹캠을 열어 다른 프로그램이 쓸 수 있게 한다."""
    from gt_control.measure.webcam_stream import FPS, WebcamStream
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage

    newest = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    publisher = team.create_publisher(CompressedImage, "webcam_view/compressed", newest)
    budget = Budget(FPS, WEBCAM_MBPS)

    def send(data):
        viewers, now = publisher.get_subscription_count(), time.monotonic()
        if viewers and budget.allow(len(data), viewers, now):
            message = CompressedImage(format="jpeg", data=data)
            message.header.stamp = robot.get_clock().now().to_msg()
            publisher.publish(message)
    return WebcamStream(publisher.get_subscription_count, send, quality=lambda: budget.quality).start()


def share_all(robot, team):
    share(robot, team)
    share_webcam(robot, team)


def main():
    connect("camera_share", share_all)


if __name__ == "__main__":
    main()
