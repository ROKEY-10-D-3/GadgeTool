"""마이크로 들은 말을 give_task에 보낸다. 듣기와 뜻풀이는 gt_voice의 listen이 하고, listen이 모르는 '정리해', '망치 걸어줘'만 여기서 보탠다.

로봇에 연결하지 않는다. OPENAI_API_KEY와 NEO4J_PASSWORD가 필요하다. listen이나 화면과 함께 켜지 않는다(마이크를 같이 듣는다).
"""
import rclpy

from gt_control.robot import Stop
from gt_task.give_task import heard
from gt_task.mic_bar import MicBar
from gt_voice.listen_node import WAKE, ListenNode


class GiveVoice(ListenNode):
    def __init__(self):
        self.bar = MicBar()
        super().__init__(on_event=self.event)

    def event(self, kind, value=None):
        """걸라는 말이면 바로 보내고 True. 나머지는 listen이 원래대로 처리한다."""
        self.bar.event(kind, value)
        if kind != "text" or not value:
            return None
        try:
            said = heard(WAKE.sub("", value).strip())
        except Stop:
            return None
        if said.action not in ("tidy", "return"):
            return None
        self._publisher.publish(said)
        self.get_logger().info(f"명령 발행: action={said.action}, tool={said.tool or '전부'}")
        return True


def cli():
    rclpy.init()
    node = None
    try:
        node = GiveVoice()
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.bar.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    cli()
