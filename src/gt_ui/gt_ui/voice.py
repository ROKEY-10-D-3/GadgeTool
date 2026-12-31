"""말과 글을 명령으로 바꾸는 과정을 화면에 보여 준다. 듣기와 해석은 gt_voice의 ListenNode가 그대로 한다.

마이크를 못 써도 글은 받는다. 그때는 같은 해석 함수(parse)를 여기서 부른다."""
import os
import queue
import re
import threading
import time
from collections import deque
from contextvars import ContextVar

from gt_voice.advice import YES, Advisor, tool_names
from gt_voice.agent import Agent
from gt_voice.command import WAKE, answer, guide, parse, side_job, stop_action, with_labels
from gt_voice.tool_db import ToolDB, ToolDBError
from gt_voice.tools import NAMES as TOOLS
from rclpy.logging import get_logger

READY = ("waiting", "listening", "transcribing", "typed")
log = get_logger("ui_voice")


def understood(action, tool):
    """이해한 뜻을 사용자에게 되짚어 주는 말"""
    name = TOOLS.get(tool, tool)
    return {"deliver": f"{name} 가져다 달라는 말로 이해했어요.", "deliver_left": f"{name} 왼쪽에 가져다 달라는 말로 이해했어요.",
            "deliver_right": f"{name} 오른쪽에 가져다 달라는 말로 이해했어요.", "hold": "자를 눌러 고정해 달라는 말로 이해했어요.",
            "release": "누르던 자를 놓아 달라는 말로 이해했어요.", "cancel": "하던 일을 취소하라는 말로 이해했어요.",
            "check": "걸이판을 직접 보고 오라는 말로 이해했어요.", "catch": "들고 있는 자를 잡아 달라는 말로 이해했어요.",
            "nut": "너트에 맞춰 달라는 말로 이해했어요.", "register": "새 공구를 등록해 달라는 말로 이해했어요.", "stop": "멈추라는 말로 이해했어요.", "return": f"{name} 걸어 달라는 말로 이해했어요."}.get(action, f"{action} {name}".strip())


class WakeGate:
    """시동어를 화면에서 끄고 켠다. 꺼도 점수는 계속 재서 그래프로 얼마나 헛반응하는지 볼 수 있다."""

    def __init__(self, wake, keys):
        self.wake, self.keys = wake, keys

    def __getattr__(self, name):
        return getattr(self.wake, name)

    def feed(self, frame, loud):
        heard = self.wake.feed(frame, loud)
        return heard if self.keys.wake else None


class Keys:
    """화면의 글과 말하기 버튼을 ListenNode에 전한다."""

    def __init__(self):
        self.generation, self.publishing = object(), threading.RLock()
        self.inputs, self.muted, self.wake = queue.Queue(), False, True

    def press(self, text="", request=None):
        self.inputs.put((request or self.generation, text))

    def read(self):
        try:
            self.typed_request, text = self.inputs.get_nowait()
            return text
        except queue.Empty:
            return None


SILENT = "마이크에서 소리가 전혀 들어오지 않습니다. 노트북의 소리 설정을 확인하세요. 글로는 쓸 수 있습니다."
STUCK = "마이크에서 소리가 더 오지 않습니다. 마이크 연결을 확인하고 화면을 다시 켜세요. 글로는 쓸 수 있습니다."


class Voice:
    enroll = 0.0              # 이때까지는 "응"을 새 공구를 등록하라는 말로 듣는다

    def __init__(self, desk):
        self.desk, self.keys = desk, Keys()
        self.request = ContextVar("request")
        self.keys.receipts = None
        self.keys.stop = lambda text: self.special("말", text)
        self.state, self.phrase, self.mic, self.note = "off", None, False, ""
        self.level, self.threshold, self.scores = 0.0, None, deque(maxlen=38)       # 점수는 최근 3초
        self.level_at = self.score_at = 0.0                  # 마지막으로 값을 받은 시각. 오래된 값을 지금 값처럼 보이지 않는다
        self.sound = time.monotonic()                        # 마지막으로 소리가 들어온 시각
        self.need, self.said, self.how, self.typed = None, "", "말", []
        self.node = None
        self.speaker = None                                  # 대답을 소리로 내는 say.Speaker. 서버를 켤 때 넣는다
        self.advisor = Advisor(ToolDB())                     # 음성 노드가 없을 때 "볼트 조이려면 뭐 써?"에 답한다
        self.agent = None                                    # 음성 노드가 없을 때 정해 둔 말이 아닌 글의 뜻을 GPT-4o로 푼다
        self.latest = object()                               # 마지막으로 받은 글. 풀이가 늦게 오면 버린다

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
            node.speaker = self.speaker
            node.check_front = self.desk.shelf.places is not None
            if getattr(node, "_wake", None) is not None:
                node._wake = WakeGate(node._wake, self.keys)
            self.node, self.level_at = node, time.monotonic()
            self.mic = True
            node.run()
        except Exception as error:                           # 마이크 없이도 화면은 써야 한다
            if rclpy.ok():
                log.error(f"듣기를 켜지 못했거나 중단했습니다: {error!r}")
                self.note = "마이크를 켜지 못했습니다. 글로 써 주세요."
        finally:
            self.state, self.mic, self.level, self.threshold = "off", False, 0.0, None
            self.node = None
            if node:
                node.destroy_node()

    def hush(self, now):
        """진짜 마이크는 조용해도 값이 조금씩 흔들린다. 0만 3초 이어지면 소리 장치가 없는 것이다."""
        if self.level > 0 or self.keys.muted:
            self.sound = now
            if self.note == SILENT:
                self.note = ""
        elif now - self.sound > 3.0:
            self.note = SILENT

    def off(self, why):
        self.state, self.note = "off", why

    def event(self, kind, value=None):
        """ListenNode가 알려 주는 일. 여기서 처리한 말이면 True를 돌려줘 다시 해석하지 않게 한다."""
        if self.speaker:
            self.speaker.hear(kind)
        if kind in ("waiting", "listening", "transcribing"):
            if kind == "waiting":
                self.phrase, self.level_at = value, time.monotonic()
            elif kind == "listening" and self.keys.wake and self.scores and self.need is not None and self.scores[-1] >= self.need \
                    and time.monotonic() - self.score_at < 1.0:
                self.desk.say("info", f"시동어에 반응해 듣기 시작 (점수 {self.scores[-1]:.2f}, 기준 {self.need:.2f})")
            self.state = kind
        elif kind == "no_mic":
            self.mic, self.note = False, "마이크를 찾지 못했습니다. 글로 써 주세요."
        elif kind == "level":
            self.level, self.threshold = value
            self.level_at = time.monotonic()
            self.hush(time.monotonic())
        elif kind == "score":
            self.scores.append(value[0])
            self.need, self.score_at = value[1], time.monotonic()
        elif kind == "text":
            advisor = self.advisor
            typed = self.typed
            how = "글" if value in typed else "말"
            if how == "글":
                typed.remove(value)
            self.said, self.how = value, how
            if not value:
                self.desk.turn(how, "", "miss", "말을 글로 바꾸지 못했어요. 조금 더 크게 말해 주세요.")
            else:
                request = self.keys.generation
                if getattr(self.node, "_button", None) is self.keys:
                    request = getattr(self.node, "_request", request)
                taken = self.special(how, value, request)
                self.stops = self.desk.shelf.stops
                return taken or advisor is not self.advisor
        elif kind == "deliver":
            return self.deliver(self.how, self.said, self.stops, value)
        elif kind == "command":
            self.desk.accepted(self.how, self.said, *value)
        elif kind in ("ask", "error"):
            self.desk.turn(self.how, self.said, kind, value)
        elif kind == "no_speech":
            self.desk.turn("말", "", "miss", "말소리를 듣지 못했어요.")
        return False

    # 화면에서 온 것 -------------------------------------------------------------
    def invalidate(self):
        # 잠금이나 DB를 기다리기 전에 이전 말과 글부터 무효로 한다.
        self.keys.generation = object()
        if self.keys.receipts is not None:
            self.keys.receipts.reply = object()

    def forget(self):
        """조회 중이던 Advisor가 나중에 답해도 그 대화는 이어 가지 않는다."""
        self.invalidate()
        self.latest, self.agent = object(), None
        self.advisor = Advisor(self.advisor.db)
        self.keys.inputs = queue.Queue()
        self.typed = []
        node = self.node
        try:
            if node is not None:
                node.forget()
        finally:
            self.desk.shelf.forget()

    def deliver(self, how, text, stops, tool):
        shelf = self.desk.shelf
        if shelf.places is None:
            return False
        return shelf.deliver(how, text, stops, "deliver", tool) is True

    def special(self, how, text, request=None):
        action = stop_action(text)
        if action:
            self.enroll = 0.0
            if action == "cancel":
                self.invalidate()
                self.desk.shelf.forget()
            try:
                self.desk.say_command(how, text, action, "")
            finally:
                if action == "cancel":
                    self.forget()
            return True
        request = request or self.keys.generation
        if request is not self.keys.generation:
            return True
        token = self.request.set(request)
        try:
            if way := guide(text):
                self.enroll = 0.0
                self.desk.shelf.forget()
                self.desk.turn(how, text, "ask", way)
            elif job := self.side_job(text):
                self.desk.shelf.forget()
                self.desk.say_command(how, text, *job)
            elif not self.desk.shelf.hear(how, text, self.names):
                return request is not self.keys.generation
        finally:
            self.request.reset(token)
        if request is not self.keys.generation:
            return True
        self.advisor = Advisor(self.advisor.db)
        node = self.node
        if node is not None:
            node.forget()
        return True

    def side_job(self, text):
        """공구를 건네고 거는 일이 아닌 말(자, 너트, 새 공구 등록)이면 (명령, 붙일 글). "등록할까요?"의 대답도 여기서 듣는다."""
        until, self.enroll = self.enroll, 0.0                # 바로 다음 대답만 듣는다
        return time.monotonic() < until and answer(text) or side_job(text)

    def write(self, text, request=None):
        request = request or self.keys.generation
        text = str(text or "").strip()[:200]
        if not text:
            return
        if self.speaker:
            self.speaker.cut()                               # 새로 시켰으면 하던 대답은 그친다
        mine = self.latest = object()
        advisor, agent = self.advisor, self.agent
        offer, plain = None, re.sub(r"[\W_]", "", text) in YES
        if agent:
            offer, agent.pending = agent.pending, None       # 바로 다음 대답만 듣는다. 다른 말이 끼어들면 잊는다
        if self.special("글", text, request) or advisor is not self.advisor:
            return
        if self.alive:
            self.typed.append(text)
            self.keys.press(text, request)
            return
        stops = self.desk.shelf.stops
        result = parse(text, self.names())
        if result.action:
            advisor.wait = None
        else:
            advisor.check_front = self.desk.shelf.places is not None
            advice = None if offer and plain else advisor.hear(text)
            if not advice and self.think(text, request, mine, result.ask, offer if plain else None):
                return
            result = advice or result
            if result.action == "deliver" and self.deliver("글", text, stops, result.tool):
                return
        if advisor is not self.advisor:
            return
        if result.ask:
            self.desk.turn("글", text, "ask", result.ask)
        else:
            token = self.request.set(request)
            try:
                self.desk.say_command("글", text, result.action, result.tool)
            finally:
                self.request.reset(token)

    def think(self, text, request, mine, ask, offer):
        """규칙으로 모르는 글을 GPT-4o에 맡겼으면 True. 기다리는 동안에도 "멈춰"를 받도록 따로 돈다."""
        whole = re.sub(r"[\W_]", "", text)
        if not offer and (whole in YES or "중 어느 것" in ask or re.search("지마|지말|지않", whole)):
            return False
        if self.agent is None:
            if not os.environ.get("OPENAI_API_KEY"):
                return False
            from openai import OpenAI
            self.agent = Agent(self.advisor.db, OpenAI(timeout=8.0, max_retries=0))
        threading.Thread(target=self.answer, args=(self.agent, text, request, mine, offer), daemon=True).start()
        return True

    def answer(self, agent, text, request, mine, offer):
        """GPT-4o의 풀이는 늘 먼저 묻는다. "응"이면 정해 둔 말과 같은 검사를 거쳐 보낸다."""
        mind = Agent(agent.db, agent.client, agent.see, agent.model)      # 늦게 온 풀이가 새 제안을 덮지 않게 따로 푼다
        mind.pending = offer
        result = mind.hear(WAKE.sub("", text).strip() or text)
        if result.say:
            log.info(result.say)
        if mine is not self.latest or request is not self.keys.generation:
            return
        again = result.again or (f"{TOOLS.get(result.tool, result.tool)} 걸어 줘" if result.action == "return" else "")
        if again:
            if not self.special("글", again, request):
                self.desk.turn("글", text, "error", "걸이판 DB를 쓰지 못해 보내지 않았어요.")
        elif result.ask:
            agent.pending = mind.pending
            self.desk.turn("글", text, "ask", result.ask)
        elif result.action != "deliver" or not self.deliver("글", text, self.desk.shelf.stops, result.tool):
            token = self.request.set(request)
            try:
                self.desk.say_command("글", text, result.action, result.tool)
            finally:
                self.request.reset(token)

    def names(self):
        """{별명: 공구}. DB에서 별명을 얻지 못하면 화면의 기본 이름을 쓴다."""
        try:
            aliases = ToolDB().tool_aliases()
        except ToolDBError:
            aliases = {}
        return with_labels(aliases) if aliases else tool_names(TOOLS)

    def talk(self):
        """시동어 없이 바로 듣기"""
        if self.state == "waiting" and self.mic and not self.keys.muted:
            self.keys.press()

    def mute(self, on):
        self.keys.muted = bool(on)
        self.scores.clear()

    def listen_for_wake(self, on):
        """꺼도 바로 말하기 버튼으로는 듣는다."""
        self.keys.wake = bool(on)
        self.desk.say("info", "시동어를 켰습니다." if on else "시동어를 껐습니다. 바로 말하기를 누를 때만 듣습니다.")

    # 화면에 보낼 것 -------------------------------------------------------------
    def fast(self):
        now, scores = time.monotonic(), list(self.scores)
        fresh = self.threshold is not None and now - self.level_at < 0.6 and self.state != "transcribing"      # 옮기는 동안은 마이크가 쉰다
        scored = scores and now - self.score_at
        stuck = self.mic and not self.note and self.state in ("waiting", "listening") and now - self.level_at > 4.0
        return {"ear": self.state, "level": round(self.level / max(self.threshold or 1.0, 1.0), 3) if fresh else 0.0, "mic": self.mic,
                "muted": self.keys.muted, "phrase": self.phrase, "note": STUCK if stuck else self.note, "wake": self.keys.wake,
                "score": round(max(scores), 2) if scores and scored < 3.0 else None, "need": self.need,
                # 그래프에 그릴 값. 지금 들어오는 소리가 없으면 None
                "loud": round(float(self.level), 1) if fresh else None, "threshold": round(float(self.threshold), 1) if fresh else None,
                "score_now": round(scores[-1], 3) if scores and scored < 1.0 else None}
