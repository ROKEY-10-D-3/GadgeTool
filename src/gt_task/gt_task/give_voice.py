"""마이크로 들은 말을 give_task에 보낸다. 듣기와 뜻풀이는 gt_voice의 listen이 하고, listen이 모르는 '정리해', '망치 걸어줘', '걸이대 확인해 봐'만 여기서 보탠다.

로봇에 연결하지 않는다. OPENAI_API_KEY와 NEO4J_PASSWORD가 필요하다. listen이나 화면과 함께 켜지 않는다(마이크를 같이 듣는다).
"""
import re
import time

import rclpy

from gt_control.robot import Stop
from gt_interfaces.msg import VoiceCommand
from gt_task.give_task import Refused, heard
from gt_task.mic_bar import MicBar
from gt_voice.listen_node import WAKE, ListenNode
from gt_voice.say import Speaker, reply


WAIT = 20.0                   # 걸라고 한 뒤 이만큼(초)은 "아니"와 "아니, 5번에 걸어"를 그 공구 이야기로 듣는다
NO = {"아니", "아니요", "아니야", "아뇨", "하지마", "됐어"}


class GiveVoice(ListenNode):
    last = (0.0, "")          # (언제까지, 방금 걸라고 한 공구)

    def __init__(self):
        self.bar, self.speaker = MicBar(), Speaker()
        super().__init__(on_event=self.event)

    def watch(self, message):
        super().watch(message)
        kind, text, _ = self._doing
        if message.data.startswith("[tool_task] "):
            self.speaker.task(kind, text)

    def event(self, kind, value=None):
        """걸라는 말이면 바로 보내고 True. 나머지는 listen이 원래대로 처리한다."""
        self.bar.event(kind, value)
        say = self.speaker.say
        self.speaker.hear(kind)
        if kind in ("ask", "error"):
            say(value)
        elif kind == "command":
            say(reply(*value))
        if kind != "text" or not value:
            return None
        text = WAKE.sub("", value).strip()
        until, recent = getattr(self, "last", (0.0, ""))
        fresh = time.monotonic() < until
        self.last = 0.0, ""                                      # 다른 말이 끼어들면 잊는다
        if fresh and not getattr(self, "_dialog", None) and re.sub(r"[\W_]", "", text) in NO:
            self._publisher.publish(VoiceCommand(action="cancel", tool=""))
            self.get_logger().info("명령 발행: action=cancel")
            return True
        try:
            words = []
            said = heard(text, recent if fresh else "", words.append)
        except Refused as why:
            self.get_logger().warning(str(why))
            say(str(why))
            return True
        except Stop:
            return None
        if said.action not in ("tidy", "return", "check"):
            return None
        self.last = time.monotonic() + WAIT, said.tool
        self._publisher.publish(said)
        say(words[0] if words else reply(said.action))
        self.get_logger().info(f"명령 발행: action={said.action}, tool={said.tool or ('걸이판' if said.action == 'check' else '전부')}")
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
