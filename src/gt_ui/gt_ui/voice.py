"""말과 글을 명령으로 바꾸는 과정을 화면에 보여 준다. 듣기와 해석은 gt_voice의 ListenNode가 그대로 한다.

마이크를 못 써도 글은 받는다. 그때는 같은 해석 함수(parse)를 여기서 부른다."""
import queue
import re
import threading
from collections import deque

from gt_voice.command import parse
from gt_voice.tool_db import ToolDB, ToolDBError
from rclpy.logging import get_logger

TOOLS = {"hammer": "망치", "screwdriver": "드라이버", "wrench": "렌치", "monkey_wrench": "몽키", "pliers": "플라이어",
         "cutter": "커터칼", "saw": "톱", "file": "쇠줄", "ruler": "쇠자", "square": "직각자"}
# ListenNode가 아직 모르는 말. 문장 전체가 이 말일 때만 받는다
STOP = re.compile(r"(?:로봇)?(?:멈춰|정지|스톱|잠깐만?)(?:줘|요|해|해줘)*")
CANCEL = re.compile(r"(?:취소|됐어)(?:요|해|해줘|해주세요)*")
READY = ("waiting", "listening", "transcribing", "typed")
log = get_logger("ui_voice")


def understood(action, tool):
    """이해한 뜻을 사용자에게 되짚어 주는 말"""
    name = TOOLS.get(tool, tool)
    return {"deliver": f"{name} 가져다 달라는 말로 이해했어요.", "hold": "자를 눌러 고정해 달라는 말로 이해했어요.",
            "release": "누르던 자를 놓아 달라는 말로 이해했어요.", "cancel": "하던 일을 취소하라는 말로 이해했어요.",
            "stop": "멈추라는 말로 이해했어요.", "return": f"{name} 걸어 달라는 말로 이해했어요."}.get(action, f"{action} {name}".strip())


class Keys:
    """화면의 글과 말하기 버튼을 ListenNode에 전한다."""

    def __init__(self):
        self.inputs, self.muted = queue.Queue(), False

    def press(self, text=""):
        self.inputs.put(text)

    def read(self):
        try:
            return self.inputs.get_nowait()
        except queue.Empty:
            return None


class Voice:
    def __init__(self, desk):
        self.desk, self.keys = desk, Keys()
        self.state, self.phrase, self.mic, self.note = "off", None, False, ""
        self.level, self.threshold, self.scores = 0.0, 1.0, deque(maxlen=38)       # 점수는 최근 3초
        self.need, self.said, self.how, self.typed, self.skip = None, "", "말", [], False

    @property
    def alive(self):
        return self.state in READY

    # 듣기 --------------------------------------------------------------------
    def start(self, make=None):
        self.state = "loading"
        threading.Thread(target=self.listen, args=(make,), daemon=True).start()

    def listen(self, make):
        import rclpy
        node = None
        try:
            if make is None:
                from gt_voice.listen_node import ListenNode as make
            node = make(button=self.keys, on_event=self.event)
            self.mic = True
            node.run()
        except Exception as error:                           # 마이크 없이도 화면은 써야 한다
            if rclpy.ok():
                log.error(f"듣기를 켜지 못했거나 중단했습니다: {error!r}")
                self.note = "마이크를 켜지 못했습니다. 글로 써 주세요."
        finally:
            self.state, self.mic, self.level = "off", False, 0.0
            if node:
                node.destroy_node()

    def off(self, why):
        self.state, self.note = "off", why

    def event(self, kind, value=None):
        """ListenNode가 알려 주는 일. 뜻은 gt_voice/voice_ui.py와 같다."""
        if kind in ("waiting", "listening", "transcribing"):
            if kind == "waiting":
                self.phrase, self.skip = value, False
            self.state = kind
        elif kind == "no_mic":
            self.mic, self.note = False, "마이크를 찾지 못했습니다. 글로 써 주세요."
        elif kind == "level":
            self.level, self.threshold = value
        elif kind == "score":
            self.scores.append(value[0])
            self.need = value[1]
        elif kind == "text":
            how = "글" if value in self.typed else "말"
            if how == "글":
                self.typed.remove(value)
            self.said, self.how = value, how
            if not value:
                self.desk.turn(how, "", "miss", "말을 글로 바꾸지 못했어요. 조금 더 크게 말해 주세요.")
            elif self.special(how, value):
                self.skip = True                             # 곧 올 "못 알아들었어요"는 보여 주지 않는다
        elif kind == "command":
            self.desk.accepted(self.how, self.said, *value)
        elif kind in ("ask", "error"):
            if not self.skip:
                self.desk.turn(self.how, self.said, kind, value)
            self.skip = False
        elif kind == "no_speech":
            self.desk.turn("말", "", "miss", "말소리를 듣지 못했어요.")

    # 화면에서 온 것 -------------------------------------------------------------
    def special(self, how, text):
        whole = re.sub(r"[\W_]", "", text)
        action = "stop" if STOP.fullmatch(whole) else "cancel" if CANCEL.fullmatch(whole) else ""
        if action:
            self.desk.say_command(how, text, action, "")
        return bool(action) or self.desk.shelf.hear(how, text, self.names)

    def write(self, text):
        text = str(text or "").strip()[:200]
        if not text or self.special("글", text):
            return
        if self.alive:
            self.typed.append(text)
            self.keys.press(text)
            return
        result = parse(text, self.names())
        if result.ask:
            self.desk.turn("글", text, "ask", result.ask)
        else:
            self.desk.say_command("글", text, result.action, result.tool)

    def names(self):
        """{별명: 공구}. DB가 꺼져 있으면 화면에 있는 이름만 안다."""
        try:
            return ToolDB().tool_aliases()
        except ToolDBError:
            return {label: {name} for name, label in TOOLS.items()}

    def talk(self):
        """시동어 없이 바로 듣기"""
        if self.state == "waiting" and self.mic and not self.keys.muted:
            self.keys.press()

    def mute(self, on):
        self.keys.muted = bool(on)
        self.scores.clear()

    # 화면에 보낼 것 -------------------------------------------------------------
    def fast(self):
        return {"ear": self.state, "level": round(self.level / max(self.threshold, 1.0), 3), "mic": self.mic,
                "muted": self.keys.muted, "phrase": self.phrase, "note": self.note,
                "score": round(max(self.scores), 2) if self.scores else None, "need": self.need}
