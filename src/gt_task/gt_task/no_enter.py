"""말만으로 움직일 때 Enter를 대신 답한다. 시작은 잠깐 알리고 움직이고, 사람이 봐야 하는 일은 멈춘다."""
import time

from rclpy.logging import get_logger

from gt_control.robot import Stop
from gt_task.tool_task import Guard

log = get_logger("give_task")
NOTICE = 3.0                  # 움직이기 전에 알리는 시간(초). 그동안 "멈춰"나 q로 그만둘 수 있다
GO = ("Enter = 시작", "시작하려면 Enter", "Enter = 홈포즈로(", "수직으로 올라갑니다")      # 말한 사람이 시킨 움직임
STAY = "공구를 빼고"           # 건넨 뒤. 사람이 바로 앞에 있으므로 움직이지 않고, 다음 명령 때 되돌린다


class NoEnter(Guard):
    quiet = False             # True면 Enter를 묻지 않는다
    told = False

    def ask(self, text, note):
        if not self.quiet:
            return super().ask(text, note)
        self.check_stop()
        if STAY in text:
            return "q"
        if "다시 기다리기" in text:
            log.info("당길 때까지 계속 기다립니다.")
            return ""
        if any(word in text for word in GO):
            if not self.told:
                self.notice()
            return ""
        raise Stop(f"눈으로 확인할 것이 있어 멈췄어요: {text.split('Enter')[0].strip() or note}")

    def leaving(self):
        if not self.told:
            self.notice()

    def notice(self):
        self.told = True
        log.info(f"{NOTICE:.0f}초 뒤에 움직입니다. 팔에서 떨어지세요. 그만두려면 \"멈춰\" 또는 q")
        self.tell("확인 대기", f"{NOTICE:.0f}초 뒤에 움직여요. 팔에서 떨어져 주세요.")
        end = time.monotonic() + NOTICE
        while time.monotonic() < end:
            self.check_stop()
            time.sleep(0.05)
