"""공구를 건네고 거는 일 말고 말로 시키는 네 가지: 자 누르기(hold), 들고 있는 자 잡기(catch), 새 공구 재기(register), 너트에 맞추기(nut).

움직이는 일은 gt_control의 것을 그대로 쓴다. 여기서는 give_task에서 시킬 때 멈추고, 알리고, 놓는 것만 더한다. 속도, 힘, 안전 확인은 바꾸지 않는다."""
import select
import sys
from types import SimpleNamespace

from rclpy.logging import get_logger

from gt_control.common import torque_log
from gt_control.common.auto_calib import Rig
from gt_control.common.posture import HOME
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import Web
from gt_control.measure import tool_grab
from gt_control.measure.tool_known import kind_of
from gt_control.measure.webcam_calibration import cam_number
from gt_control.nut import nut_drive
from gt_control.rack.board_take import no_window
from gt_control.ruler import ruler_catch, ruler_hover
from gt_control.ruler.ruler_hold import Hold
from gt_task.no_enter import NoEnter
from gt_task.tool_task import Guard
from gt_voice.command import parse, stop_action
from gt_voice.say import MOVING

log = get_logger("give_task")
COUNT = 3.0                   # 알리고 나서 움직이기까지 기다리는 시간(초)
CATCHES = 3                   # 든 자를 이만큼 해 보고 못 잡으면 그만둔다


class Freed(Exception):
    """놓으라고 해서 하던 일을 그친다."""


class Warned(Guard):
    quiet = True
    web = None                # 창을 띄울 수 없을 때 영상을 보낼 tool_shoot.Web. 보는 사람이 없으면 움직이지 않는다

    def check_cancel(self):
        self.typed()
        super().check_cancel()

    def typed(self):
        """일하는 동안 터미널에 친 줄. q와 "멈춰"는 말로 한 것과 같다."""
        while self.quiet and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:                                 # 입력이 끊겼다. 놓으라는 말로 보지 않는다
                return
            self.told_by_key(line.strip())

    def told_by_key(self, words):
        if words.lower() in ("q", "ㅂ") or stop_action(words):
            self.cancel.set()

    def on_air(self):
        """창을 띄울 수 없으면 화면으로 영상을 보내고, 보는 사람이 없으면 멈춘다."""
        if not self.web:
            return
        bgr = self.ros.frame()[1]
        if bgr is not None:
            self.web.show(bgr)
        if self.moving and self.web.lost():
            raise Stop("카메라 화면을 보는 사람이 없어 멈췄어요. 화면의 카메라를 켜 주세요.")

    def warn(self, seconds=None):
        """떨어지라고 알리고 잠깐 기다린다."""
        log.info('지금 움직입니다. 팔에서 떨어지세요. 그만두려면 "멈춰"')
        self.tell("확인 대기", MOVING)
        self.cancel.wait(COUNT if seconds is None else seconds)
        self.check_stop()
        if self.web and self.web.lost():
            raise Stop("카메라 화면을 보는 사람이 없어 움직이지 않았어요. 화면의 카메라를 켜고 다시 말해 주세요.")


class Side(Warned):
    """사람이 놓으라고 할 때까지 자를 누르거나 쥐는 일. 쥐고 있는 동안의 "취소"는 놓으라는 말이다."""
    holding = freed = False
    early = False             # 누르기 전에 한 "놔줘"도 받아 둘지
    caught_by = "자를 누르거나 쥔 채 멈췄어요."

    def release(self):
        self.freed = True

    def told_by_key(self, words):
        action = stop_action(words)
        if words.lower() in ("q", "ㅂ") or action == "stop" or action and not self.holding:
            self.cancel.set()
        elif self.holding and (not words or action or parse(words, {}).action == "release"):
            self.release()


class VoiceHold(Side, Hold):
    """책상의 자를 두 손가락 끝으로 누른다. 처음 위치에서 시작해 처음 위치로 돌아온다."""
    said, early = "", True
    STEPS = {"LOOKING": ("확인 중", "자를 찾고 있어요. 자에서 손을 떼 주세요."), "CHECK AGAIN": ("확인 중", "자가 그대로인지 보고 있어요."),
             "CHECKING HANDS": ("확인 중", "자 둘레에 손이 없는지 보고 있어요."), "OPENING": ("이동 중", "손가락 벌리기"),
             "MOVING": ("이동 중", "자 위로 가기"), "MOVING DOWN": ("이동 중", "자 위로 내려가기"), "LOWERING": ("이동 중", "자에 닿을 때까지 내려가기"),
             "GOING UP": ("이동 중", "올라가기"), "GOING BACK": ("이동 중", "처음 위치로 돌아가기")}

    def setup(self):
        if no_window():
            self.web = Web(self.ros.node)
        call = self.robot.call

        def checked(name, *args, **kwargs):              # 내려가기와 힘 조절은 move를 거치지 않는다
            if name == "motion/move_line":
                if self.holding and self.freed:          # 힘을 잰 뒤에 놓으라고 했으면 더 누르지 않는다
                    raise Freed
                self.check_stop()
            return call(name, *args, **kwargs)
        self.robot.call = checked

    def show(self, note):
        if note != self.said:
            self.said = note
            if note in self.STEPS:
                self.tell(*self.STEPS[note])
        super().show(note)
        self.check_cancel()

    def open_fingers(self):
        self.check_stop()
        return super().open_fingers()

    def look(self, note):
        Hold.look(self, note)                            # Guard.look은 공구를 찾는 일의 것이다
        self.check_stop()                                # Hold.look은 show의 Stop을 놓으라는 말로 본다

    def let_go(self):
        return self.freed                                # 터미널에 친 것은 typed가 읽는다

    def press(self, still):
        self.tell("확인 대기", '자를 누르고 있어요. 선을 다 그었으면 손을 빼고 "놔줘"라고 말해 주세요.')
        self.holding = True
        try:
            seen = super().press(still)
        except Freed:
            seen = []
        finally:
            self.holding = False
        self.check_stop()
        return seen

    def rise(self):
        if not self.cancel.is_set():                     # 멈추라고 했으면 그 자리에 선다
            super().rise()
            self.engaged = False

    def run(self):
        ruler_hover.WAIT = 25.0                          # 말로 시켰는데 자가 안 보이면 1분이나 기다리지 않는다
        self.setup()
        self.make_plan()
        self.warn()
        self.moving = True                               # 이제부터 "멈춰"는 로봇에도 바로 간다
        try:
            self.go()
            self.clear()
            self.engaged = True
            self.hold()
            self.move(self.above, "GOING UP")
            self.move(self.start, "GOING BACK")
            if not self.freed:                           # 닿지 않았거나 힘이 많이 걸려 스스로 그만뒀다
                raise Stop("자를 끝까지 누르지 못하고 돌아왔어요. 자가 책상에 붙어 있는지 보고 다시 말해 주세요.")
        finally:
            self.moving = False


class VoiceCatch(Side, ruler_catch.Catch):
    """사람이 든 자를 한 번 잡았다가, 당기거나 놓으라고 하면 놓고 홈포즈로 돌아온다."""
    gripped = False           # 자를 문 것을 확인하고 기다리는 중

    def state(self):
        self.check_cancel()
        if self.gripped and self.freed:
            raise Freed
        self.on_air()
        Rig.state(self)

    def fresh(self):
        self.check_cancel()
        return Rig.fresh(self)

    def watch(self, start, left, limit, most):
        self.check_cancel()
        self.moving = True
        try:
            return ruler_catch.Catch.watch(self, start, left, limit, most)
        finally:
            self.moving = False

    def fingers(self, width, force, wait=6.0):
        self.check_cancel()
        self.holding = self.engaged and width == 0       # 물기 시작하면 "취소"는 놓으라는 말이다. 문 것을 확인하기 전이라도 그렇다
        return ruler_catch.Catch.fingers(self, width, force, wait)

    def line(self, flange, speed, most):
        close = speed == ruler_catch.SLOW                # 자로 다가가는 마지막 구간. 여기서부터 손이 자 옆에 있다
        self.engaged = self.engaged or close
        super().line(flange, speed, most)
        self.engaged = close

    def pulled(self):
        self.tell("확인 대기", '자를 잡았어요. 손을 놓으세요. 돌려받을 때는 자를 잡고 당기거나 "놔줘"라고 말해 주세요.')
        self.holding = self.gripped = True
        try:
            super().pulled()
        except Freed:
            log.info("놓으라고 해서 놓습니다.")
        finally:
            self.gripped = False

    def run(self):
        if no_window():
            self.web = Web(self.ros.node)
        self.state()
        self.tcp_ok()
        if ruler_catch.path(self.robot.posj(), ruler_catch.READY, self.table) is None:
            raise Stop("지금 자세에서는 자를 볼 자리로 바로 갈 수 없어요. 팔을 처음 자세로 옮겨 주세요.")
        self.warn()
        self.robot.set_mode(1)
        self.fingers(0, ruler_catch.FORCE)
        self.empty = self.felt()[1]                      # 빈손의 폭. 문 것과 견준다
        self.fingers(ruler_catch.OPEN, 100)
        self.joint(ruler_catch.READY)
        caught = False
        for _ in range(CATCHES):
            self.tell("확인 대기", "흰 판 위에 자의 한쪽 끝을 잡고 가만히 들어 주세요.")
            caught = ruler_catch.catch(self)
            if caught or self.freed:
                break
        if ruler_catch.path(self.robot.posj(), HOME, self.table) is None:
            raise Stop("처음 자세로 바로 돌아갈 수 없어 그 자리에 섰어요.")
        self.warn(5.0)                                   # 사람이 바로 앞에 있었다
        self.joint(HOME)
        if not caught and not self.freed:
            raise Stop("자를 잡지 못했어요. 흰 판 위에서 가만히 들고 다시 말해 주세요.")


class VoiceGrab(NoEnter, Warned, tool_grab.SideGrab):
    """책상의 새 공구를 한 번 잡아 구멍, 폭, 무게를 재고 그 자리에 내려놓는다."""
    seen = None               # 잡기 전에 본 (YOLO가 부른 이름 또는 "", 사진, 윤곽)

    def setup(self):
        torque_log.OUT.mkdir(parents=True, exist_ok=True)
        a = self.options = tool_grab.parse(["run", "--tool", "new"])
        self.roi, self.force, self.clear, self.yolo, self.center = tool_grab.WHOLE, a.force, a.clear, True, a.center
        if no_window():
            self.web = Web(self.ros.node)

    def leaving(self):
        if self.quiet and not self.told:
            self.told = True
            self.warn()
        elif not self.quiet:
            super().leaving()

    def watch(self, start, left, limit, note):
        """이동하는 동안 "멈춰"가 로봇에도 바로 가게 한다. 이미 멈추라고 했으면 되돌아오는 이동도 보내지 않는다."""
        def go():
            self.check_cancel()
            start()
        self.check_cancel()
        self.moving = True
        try:
            return super().watch(go, left, limit, note)
        finally:
            self.moving = False

    def ask(self, text, note, draw=None):
        if "Enter = 집기" in text:
            score = kind_of(self.found.outline, self.named_seen, self.shape) if self.named_seen else {}
            self.seen = next(iter(score), ""), self.bgr.copy(), self.found.outline
        if self.quiet:
            self.check_stop()
            if "공구를 다시 놓고" in text:
                raise Stop("잴 공구를 찾지 못했어요. 책상 가운데에 하나만 놓고 다시 말해 주세요.")
            if "Enter = 집기" in text:
                return ""
            if "팔 둘레를 비우고" in text:
                self.leaving()
                return ""
        return super().ask(text, note)

    def closing(self, width):
        return self.found is not None and width <= self.found.grasp.close_to

    def fingers(self, width):
        self.engaged = self.engaged or self.closing(width)
        got, gripped = super().fingers(width)
        if not self.closing(width) and not gripped and got >= width - 5:
            self.engaged = False                         # 내려놓고 벌렸다
        return got, gripped

    def rise_empty(self):
        super().rise_empty()
        self.engaged = False                             # 놓쳐서 빈손으로 올라왔다


class VoiceNut(Warned, nut_drive.Arm):
    """웹캠으로 너트를 찾고 손목 카메라로 구멍 위까지 맞춘다. 조이지는 않고 그 위에 선다."""

    def __init__(self):
        super().__init__("voice")

    def move(self, goal, note):
        self.check_stop()
        self.tell("이동 중", note)
        self.moving = True
        try:
            super().move(goal, note)
        finally:
            self.moving = False

    def check_stop(self):
        super().check_stop()
        self.on_air()

    def run(self):
        if no_window():
            self.web = Web(self.ros.node)
        self.ready()
        self.warn()
        try:
            nut_drive.aim_at(self, SimpleNamespace(x=None, y=None, top=nut_drive.TOP, device=f"/dev/video{cam_number()}"))
        except SystemExit as why:                        # webcam_nut.shoot은 명령으로 쓰던 것이라 프로그램을 끝내려 한다
            raise Stop("웹캠을 열지 못했어요. 화면에서 웹캠을 보고 있으면 끄고 다시 말해 주세요.") from why
