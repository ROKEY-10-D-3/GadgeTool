"""걸이판 화면. 후크 번호, 공구의 자리, 걸린 공구를 보여 주고 고친다. 규칙과 DB는 gt_task의 places가 맡는다."""
import re
import threading
import time

from gt_task import rack_words
from gt_task.places import PlaceError, named, understand
from gt_task.rack_words import told
from gt_voice.command import parse

WAIT = 20.0                   # 물은 뒤 이 시간(초) 안의 대답만 받는다. gt_voice.advice와 같다
YES = {"응", "네", "넵", "예", "어", "그래", "그래요", "맞아", "맞아요", "좋아", "좋아요", "오케이", "부탁해", "해줘", "걸어줘", "걸어"}
NO = {"아니", "아니요", "아니야", "아뇨", "하지마", "됐어"}


def take_words(plan):
    """꺼내는 순서만 알려 준다. 이동 명령을 보내지 않는다."""
    check = "위치를 다시 확인한 뒤 " if any(step.get("recheck") for step in plan) else ""
    first = " ".join(named(step["tool"], "과와") for step in plan[:-2])
    if len(plan) > 1:
        first = (first + " " + named(plan[-2]["tool"], "을를")).strip() + (" 먼저 치우고 " if len(plan) == 2 else " 차례로 치우고 ")
    return check + first + named(plan[-1]["tool"], "을를") + " 꺼내야 해요."


class Shelf:
    def __init__(self, desk, places=None):
        self.desk, self.places, self.lock = desk, places, threading.Lock()
        self.asked = None                                    # (언제까지, 걸어도 되는지 물어본 공구)
        self.stops = 0                                       # 취소나 멈춤을 받은 횟수
        self.synced, self.now = False, {"ok": False, "note": "걸이판 DB를 쓰지 않고 켰습니다."}

    def forget(self):
        """취소나 멈춤. 물어본 것을 잊고, DB를 확인하던 명령도 보내지 않는다."""
        self.asked, self.stops = None, self.stops + 1

    def stopped(self, how, text, stops):
        if stops != self.stops:
            self.desk.turn(how, text, "ask", "취소해서 보내지 않았어요.")
        return stops != self.stops

    def look(self):
        """1초마다. DB가 꺼져 있어도 다른 화면은 그대로 써야 한다."""
        if self.places is None:
            return
        with self.lock:
            try:
                state = self.places.state() if self.synced else self.places.sync()
                saved = self.places.saved()
                if saved:
                    saved = {"at": saved["at"], "changes": rack_words.changes(saved, state)}
                self.synced, self.now = True, {"ok": True, "note": "", **state, "saved": saved}
            except PlaceError as why:
                self.synced, self.now = False, {"ok": False, "note": str(why)}

    def change(self, work, *values, **options):
        if not self.now["ok"]:
            raise PlaceError(self.now["note"])
        with self.lock:
            answer = work(*values, **options)
        self.look()
        return answer

    def names(self, tool):
        table = {h["id"]: h["no"] for h in self.now.get("hooks", [])}
        return sorted(table[i] for i in self.now.get("homes", {}).get(tool, []) if i in table)

    # 화면에서 누른 것 -----------------------------------------------------------
    def home(self, tool, hooks):
        self.change(self.places.set_home if self.places else None, tool, [str(h) for h in hooks])
        self.desk.say("info", f"자리: {tool} {hooks}")

    def hung(self, tool, hooks, *, front=False):
        self.change(self.places.hung if self.places else None, tool, [str(h) for h in hooks], "사람", front=front)
        self.desk.say("info", f"걸린 공구를 사람이 고침: {tool} {hooks}")

    def number(self, hook, no):
        self.change(self.places.renumber if self.places else None, hook, no)

    # 말과 글 --------------------------------------------------------------------
    def hear(self, how, text, names):
        """걸이에 관한 말이면 처리하고 True. names는 {별명: 공구 집합}을 주는 함수"""
        if self.places is None:
            return False
        stops = self.stops
        state, (asked, self.asked) = self.now, (self.asked, None)
        whole = re.sub(r"[\W_]", "", text)
        if asked and time.monotonic() < asked[0] and whole in YES | NO:
            if whole in YES:
                self.hang(how, text, asked[1], stops)
            else:
                self.desk.turn(how, text, "ask", "그대로 둘게요.")
            return True
        aliases = names()
        got = rack_words.understand(text, aliases, {h["no"] for h in state.get("hooks", [])})
        if got:
            self.whole(how, text, *got)
            return True
        got = understand(text, aliases, {h["no"] for h in state.get("hooks", [])})
        if got is None:
            if not state["ok"]:
                return False
            request = parse(text, {"".join(k.split()): v for k, v in aliases.items()})
            if not request.action.startswith("deliver"):
                return False
            try:                                             # 어차피 못 할 일이면 까닭을 바로 알려 준다. tool_task도 다시 확인한다
                plan = self.places.take_plan(request.tool)
            except PlaceError as why:
                self.desk.turn(how, text, "error", str(why), "", request.tool)
                return True
            if len(plan) > 1:
                self.desk.turn(how, text, "ask", take_words(plan))
            elif not plan[0]["from"]:
                self.desk.turn(how, text, "error", f"{named(request.tool, '은는')} 이미 책상에 있어요.", "", request.tool)
            else:
                return self.stopped(how, text, stops)        # 그대로 명령으로 보낸다
            return True
        if not state["ok"]:
            self.desk.turn(how, text, "error", state["note"])
            return True
        kind, tool, nos = got
        if kind == "ask":
            self.desk.turn(how, text, "ask", tool)
            return True
        if kind == "return":
            self.hang(how, text, tool, stops)
            return True
        try:
            self.home(tool, self.places.ids(nos))
            self.desk.turn(how, text, "command", f"{told(self.names(tool))}을 자리로 정했어요.", kind, tool)
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why), kind, tool)
        return True

    def hang(self, how, text, tool, stops):
        """정해 둔 자리에 걸라는 명령을 보낸다. 실제로 움직이는 것은 tool_task다."""
        try:
            nos = self.places.ready(tool)
            if self.stopped(how, text, stops):
                return
            self.desk.link.send("return", tool)
            later = "연습용이라 로봇은 움직이지 않아요." if self.desk.mode == "fake" else "tool_task가 켜져 있으면 확인 후 로봇이 움직입니다."
            self.desk.turn(how, text, "command", f"{told(nos)}에 걸어 달라는 말로 이해했어요. {later}", "return", tool)
            self.desk.say("info", f"{how}: {text} -> return {tool} {nos}")
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why), "return", tool)

    def whole(self, how, text, kind, what):
        """걸이판 전체를 보거나 저장하거나 정리해 달라는 말. 마지막 값은 화면에서 짚어 줄 후크들이다."""
        state, turn = self.now, self.desk.turn
        if kind == "ask" or not state["ok"]:
            turn(how, text, "ask" if state["ok"] else "error", what if state["ok"] else state["note"])
            return
        try:
            if kind == "save":
                self.change(self.places.save, "사람")
                turn(how, text, "command", "지금 상태를 저장했어요. " + (rack_words.everything(self.now) if self.now["ok"] else self.now["note"]), "look", "", [])
            elif kind == "look":
                turn(how, text, "command", rack_words.look(state, what), "look", "", [h["id"] for h in state["hooks"] if h["no"] in what])
            elif kind == "list":
                turn(how, text, "command", rack_words.everything(state), "look", "", [])
            elif kind == "where":
                turn(how, text, "command", rack_words.where(state, what), "look", what, rack_words.hanging(state).get(what, []))
            else:
                saved = self.places.saved()
                if saved is None and (kind == "diff" or what == "saved"):
                    raise PlaceError("저장해 둔 상태가 없어요. \"거치대 상태 저장해 놔\"라고 먼저 말해 주세요.")
                if kind == "diff":
                    found = rack_words.changes(saved, state)
                    turn(how, text, "command", f"{rack_words.clock(saved['at'])}에 저장한 것과 비교했어요. " + (" ".join(found) or "걸린 공구가 같아요."), "look", "", [])
                    return
                target = state["homes"]
                if what == "saved":
                    target = {}
                    for i, h in saved["hooks"].items():
                        for tool in h["tools"]:
                            target.setdefault(tool, []).append(i)
                answer, tool = rack_words.tidy_words(state, rack_words.tidy(state, self.places.board, target))
                turn(how, text, "ask" if tool else "command", answer, "look", tool, target.get(tool, []))
                if tool:
                    self.asked = time.monotonic() + WAIT, tool
        except PlaceError as why:
            turn(how, text, "error", str(why))
