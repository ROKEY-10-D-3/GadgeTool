"""걸이판 화면. 후크 번호, 공구의 자리, 걸린 공구를 보여 주고 고친다. 규칙과 DB는 gt_task의 places가 맡는다."""
import threading

from gt_task.places import PlaceError, named, understand
from gt_voice.command import parse


def take_words(plan):
    """꺼내는 순서만 알려 준다. 이동 명령을 보내지 않는다."""
    check = "위치를 다시 확인한 뒤 " if any(step.get("recheck") for step in plan) else ""
    first = " ".join(named(step["tool"], "과와") for step in plan[:-2])
    if len(plan) > 1:
        first = (first + " " + named(plan[-2]["tool"], "을를")).strip() + (" 먼저 치우고 " if len(plan) == 2 else " 차례로 치우고 ")
    return check + first + named(plan[-1]["tool"], "을를") + " 꺼내야 해요."


def told(nos):
    return ", ".join(map(str, nos)) + "번"


class Shelf:
    def __init__(self, desk, places=None):
        self.desk, self.places, self.lock = desk, places, threading.Lock()
        self.synced, self.now = False, {"ok": False, "note": "걸이판 DB를 쓰지 않고 켰습니다."}

    def look(self):
        """1초마다. DB가 꺼져 있어도 다른 화면은 그대로 써야 한다."""
        if self.places is None:
            return
        with self.lock:
            try:
                state = self.places.state() if self.synced else self.places.sync()
                self.synced, self.now = True, {"ok": True, "note": "", **state}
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
        state = self.now
        aliases = names()
        got = understand(text, aliases, {h["no"] for h in state.get("hooks", [])})
        if got is None:
            if not state.get("blocks"):
                return False
            request = parse(text, {"".join(k.split()): v for k, v in aliases.items()})
            if request.action != "deliver" or not any(r["back"] == request.tool for r in state["blocks"]):
                return False
            try:
                self.desk.turn(how, text, "ask", take_words(self.places.take_plan(request.tool)))
            except PlaceError as why:
                self.desk.turn(how, text, "error", str(why))
            return True
        if not state["ok"]:
            self.desk.turn(how, text, "error", state["note"])
            return True
        kind, tool, nos = got
        if kind == "ask":
            self.desk.turn(how, text, "ask", tool)
            return True
        try:
            if kind == "home":
                self.home(tool, self.places.ids(nos))
                self.desk.turn(how, text, "command", f"{told(self.names(tool))}을 자리로 정했어요.", kind, tool)
            else:
                nos = self.places.ready(tool)
                self.desk.link.send("return", tool)
                later = "연습용이라 로봇은 움직이지 않아요." if self.desk.mode == "fake" else "tool_task가 켜져 있으면 확인 후 로봇이 움직입니다."
                self.desk.turn(how, text, "command", f"{told(nos)}에 걸어 달라는 말로 이해했어요. {later}", kind, tool)
                self.desk.say("info", f"{how}: {text} -> return {tool} {nos}")
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why), kind, tool)
        return True
