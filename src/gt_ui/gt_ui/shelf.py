"""걸이판 화면. 후크 번호, 공구의 자리, 걸린 공구를 보여 주고 고친다. 규칙과 DB는 gt_task의 places가 맡는다."""
import hashlib
import json
import re
import threading
import time

from gt_task import hook_update, rack_words, stores
from gt_task.places import NAMES, SCENE, STAND, Board, NoRecord, PlaceError, hook_id, named, revision, understand
from gt_task.rack_words import told
from gt_voice import tool_repo, tools
from gt_voice.command import NO, WAKE, parse

FRESH = 900.0                 # 걸이대를 확인한 지 이 시간(초) 안이어야 본 후크를 저장한다
WAIT = 20.0                   # 물은 뒤 이 시간(초) 안의 대답만 받는다. gt_voice.advice와 같다
SWEEP = re.compile("책상|전부|모두|싹")      # "정리해 줘"만 말하면 기록을 보고 하나씩 묻고, 이 말이 있으면 "망치 걸어 줘"처럼 바로 보내 로봇이 책상을 보고 다 한다
PLAIN = {"응", "네", "넵", "예", "어", "그래", "그래요", "맞아", "맞아요", "좋아", "좋아요", "오케이", "부탁해", "해줘"}
YES = PLAIN | {"걸어줘", "걸어"}                     # 뒤의 둘은 걸까요?에만 맞는 대답이다


def take_words(plan):
    """꺼내는 순서만 알려 준다. 이동 명령을 보내지 않는다."""
    check = "위치를 다시 확인한 뒤 " if any(step.get("recheck") for step in plan) else ""
    first = " ".join(named(step["tool"], "과와") for step in plan[:-2])
    if len(plan) > 1:
        first = (first + " " + named(plan[-2]["tool"], "을를")).strip() + (" 먼저 치우고 " if len(plan) == 2 else " 차례로 치우고 ")
    return check + first + named(plan[-1]["tool"], "을를") + " 꺼내야 해요."


def blocking(tool, hung):
    """길 계산만 한다. 제어 패키지나 설정이 없는 화면에서도 말은 받는다."""
    from gt_control.common import settings
    from gt_control.rack import board_take
    from gt_control.common.robot import Stop
    try:
        return board_take.blocking(settings.load(), tool, hung[tool], SCENE, [(t, ids) for t, ids in hung.items() if t != tool])
    except Stop as why:
        raise PlaceError(str(why)) from why


def cells(board):
    """꽂이의 칸마다 정해진 공구 [{"no", "tool"}]. 꽂이가 없는 작업장이거나 파일을 읽지 못하면 빈 목록"""
    try:
        from gt_task import stand                            # 로봇 동작까지 불러와 무겁다
        have = stand.slots(board.folder) or {}
    except (ImportError, OSError, ValueError, KeyError, IndexError, TypeError):
        return []
    return [{"no": n, "tool": t} for t, n in sorted(stand.PLACE.items(), key=lambda p: p[1]) if n in have and t in NAMES]


def mark(state):
    """걸린 곳, 정한 자리, 번호를 한 줄로 줄인 것. 화면이 본 기록과 지금 DB가 같은지 견준다."""
    rows = ([[h["id"], h["no"], h.get("state"), sorted(t["tool"] for t in h["tools"])] for h in state["hooks"]],
            sorted([t, sorted(ids)] for t, ids in state["homes"].items()), sorted([t["tool"], t["place"]] for t in state.get("lying", [])))
    return hashlib.sha1(json.dumps(rows).encode()).hexdigest()[:12]


class Shelf:
    def __init__(self, desk, places=None):
        self.desk, self.places, self.lock = desk, places, threading.RLock()
        self.pending_edit = None
        self.questions = threading.Lock()
        self.asked = None                                    # (언제까지, 질문 종류, 확인할 내용)
        self.last = (0.0, "")                                # 방금 걸라고 보낸 것 (언제까지, 공구). "아니"로 고칠 수 있다
        self.hanging, self.paths, self.busy = {}, {}, False
        self.stops = 0                                       # 새 말이나 취소가 끼어들면 앞의 확인은 버린다
        self.read_at = time.monotonic()                      # DB 확인을 마지막으로 끝낸 시각
        self.synced, self.now = False, {"ok": False, "note": "걸이판 DB를 쓰지 않고 켰습니다."}
        self.known = tool_repo.snapshot().version            # 화면이 쓰고 있는 공구 문서들

    def forget(self):
        self.next_turn()

    def next_turn(self):
        """앞 질문은 한 번만 꺼낸다. DB를 확인하던 명령도 보내지 않는다."""
        with self.questions:
            asked, self.asked = self.asked, None
            self.stops += 1
            return asked, self.stops

    def ask(self, stops, kind, what):
        with self.questions:
            if stops == self.stops:
                self.asked = time.monotonic() + WAIT, kind, what

    def stopped(self, how, text, stops):
        if stops != self.stops:
            self.desk.turn(how, text, "ask", "취소해서 보내지 않았어요.")
        return stops != self.stops

    def edit_hooks(self, version, items, in_order=False):
        """in_order면 번호를 위에서부터, 왼쪽에서 오른쪽으로 다시 매긴다."""
        with self.lock:
            if not self.now["ok"]:
                raise PlaceError(self.now["note"])
            board = self.places.board
            if version != board.version:
                raise PlaceError("후크 파일이 바뀌었어요. 다시 골라 주세요.")
            state = self.places.state()
            rows, edit = hook_update.plan(board, state, items)
            if in_order:
                edit["numbers"] = {hook_id(h["row"], h["cols"]): n for n, h in enumerate(sorted(rows, key=lambda h: (h["row"], h["cols"][0])), 1)}
            try:
                backup = hook_update.save(board.folder / "hooks.json", rows, version)
            except (OSError, ValueError) as why:
                raise PlaceError("후크 파일을 저장하지 못했어요.") from why
            if not backup:
                raise PlaceError("바뀐 후크가 없어요.")
            self.forget()
            self.hanging, self.paths = {}, {}
            self.pending_edit = rows, dict(edit, token=backup.name + ":")
            self.synced = False
            self.now = {"ok": False, "note": "후크 파일을 저장하고 DB를 맞추고 있어요."}
            self.look()
            return self.now["note"]

    def renew(self):
        """5초마다 뒤에서. 등록하거나 고친 공구를 다시 켜지 않고 화면에 반영한다. MongoDB는 lock 밖에서 기다린다.
        DB의 후크 목록은 건드리지 않는다. 그 공구를 걸 수 있는 후크는 등록한 쪽이 이미 적었다."""
        tools.refresh()
        version = tool_repo.snapshot().version
        if version == self.known:
            return
        self.desk.space.load_hooks()
        old = self.places.board if self.places else None
        if old and old.version != revision(old.folder):
            new = Board(old.folder)
            with self.lock:
                if self.pending_edit or self.places.board is not old:      # 후크를 고치는 중이다. 다음 번에 한다
                    return
                if new.rows != old.rows:                     # 파일의 후크까지 바뀌었으면 DB와 어긋날 수 있어 여기서 바꾸지 않는다
                    self.desk.say("warn", "공구 치수를 바꾸지 못했어요. 후크 파일이 바뀌어 있어 화면 서버를 다시 켜야 해요.")
                else:
                    self.places.board = new
                    self.hanging, self.paths = {}, {}        # 가림을 새 치수로 다시 계산한다
        self.known = version

    def look(self):
        """1초마다. DB가 꺼져 있어도 다른 화면은 그대로 써야 한다."""
        if self.places is None:
            return
        with self.lock:
            try:
                if self.pending_edit:
                    rows, edit = self.pending_edit
                    board = self.places.board
                    if board.version != revision(board.folder):
                        board = Board(board.folder)
                        self.places.board = board
                        self.desk.space.load_hooks()
                    if rows != board.rows:
                        raise PlaceError("저장 뒤 후크 목록이 또 바뀌었어요.")
                    state = self.places.sync(edit)
                else:
                    if not self.synced and hook_update.follow(self.places, self.places.board.folder):      # 다른 노트북에서 저장한 후크 목록
                        self.places.board = Board(self.places.board.folder)
                        self.desk.space.load_hooks()
                    state = self.places.state() if self.synced else self.places.sync()
                saved = self.places.saved()
                if saved:
                    saved = {"at": saved["at"], "changes": rack_words.changes(saved, state)}
                self.synced, self.now = True, {"ok": True, "note": "", **state, "stand": cells(self.places.board), "saved": saved, "version": self.places.board.version, "mark": mark(state)}
                self.pending_edit = None
                hung = rack_words.hanging(state)
                if hung != self.hanging:
                    self.hanging, self.paths = hung, {}
                    if len(hung) > 1 and not self.busy:
                        self.busy = True
                        threading.Thread(target=self.prepare, daemon=True).start()
            except (PlaceError, OSError, ValueError, KeyError, TypeError) as why:
                self.synced, self.now = False, {"ok": False, "note": str(why)}
                if self.pending_edit:
                    note = f"후크 파일은 저장했지만 DB를 맞추지 못했어요. 자동으로 다시 시도해요. {why}"
                    self.now = {"ok": False, "note": note, "retry": True}
            self.read_at = time.monotonic()

    def prepare(self):
        """계산 중 배치가 바뀌면 남은 것은 건너뛰고 최신 배치부터 본다."""
        while True:
            with self.lock:
                hung = self.hanging
                tool = next((t for t in hung if t not in self.paths), None)
                if len(hung) < 2 or not tool:
                    self.busy = False
                    return
            try:
                result = blocking(tool, hung)
            except PlaceError as why:
                result = why
            except Exception as why:
                self.desk.say("info", f"가림을 미리 계산하지 못함: {why}")
                result = []
            with self.lock:
                if hung is self.hanging:
                    self.paths[tool] = result

    def change(self, work, *values, **options):
        with self.lock:
            if not self.now["ok"]:
                raise PlaceError(self.now["note"])
            answer = work(*values, **options)
        self.look()
        return answer

    def same(self, seen):
        """다른 노트북이나 로봇이 그사이 바꾼 기록을 덮어쓰지 않는다."""
        with self.lock:
            if not self.now["ok"]:
                raise PlaceError(self.now["note"])
            changed = mark(self.places.state()) != seen
        if changed:
            self.look()
            raise PlaceError("그사이 다른 곳에서 걸이판 기록이 바뀌어 저장하지 않았어요. 지금 기록을 보고 다시 골라 주세요.")

    def names(self, tool):
        table = {h["id"]: h["no"] for h in self.now.get("hooks", [])}
        return sorted(table[i] for i in self.now.get("homes", {}).get(tool, []) if i in table)

    # 화면에서 누른 것 -----------------------------------------------------------
    def home(self, tool, hooks):
        self.change(self.places.set_home if self.places else None, tool, [str(h) for h in hooks])
        self.desk.say("info", f"자리: {tool} {hooks}")

    def hung(self, tool, hooks, front=False):
        self.change(self.places.hung if self.places else None, tool, [str(h) for h in hooks], "사람", front=front)
        self.desk.say("info", f"걸린 공구를 사람이 고침: {tool} {hooks}")

    def lies(self, tool):
        self.change(self.places.lies if self.places else None, tool, "책상", "사람")
        self.desk.say("info", f"책상에 있다고 사람이 고침: {tool}")

    def stands(self, tool):
        if tool not in [c["tool"] for c in self.now.get("stand", [])]:
            raise PlaceError("꽂이에 정해진 칸이 없는 공구예요.")
        self.change(self.places.lies, tool, STAND, "사람")
        self.desk.say("info", f"꽂이에 있다고 사람이 고침: {tool}")

    def able(self):
        """로봇이 가져다줄 수 있는 공구들. 화면의 공구 버튼은 이것만 보인다."""
        if self.places is None:
            return list(NAMES)
        board = self.places.board
        return [t for t in NAMES if board.sizes.get(t, {"way": "fork"})["way"] != "fork" or stores.upright(board, t)]

    def gone(self, tool):
        self.change(self.places.lost if self.places else None, tool, [])
        self.desk.say("info", f"위치 기록을 사람이 지움: {tool}")

    def empty(self, hook):
        self.change(self.places.empty if self.places else None, hook)
        self.desk.say("info", f"비어 있다고 사람이 고침: {hook}")

    def number(self, hook, no):
        self.change(self.places.renumber if self.places else None, hook, no)
        self.desk.say("info", f"후크 번호를 {no}번으로 바꿈: {hook}")

    # 말과 글 --------------------------------------------------------------------
    def hear(self, how, text, names):
        """걸이에 관한 말이면 처리하고 True. names는 {별명: 공구 집합}을 주는 함수"""
        if self.places is None:
            return False
        text = WAKE.sub("", text).strip() or text                # "하이 가제툴, 정리해 줘"
        asked, stops = self.next_turn()
        state = self.now
        whole = re.sub(r"[\W_]", "", text)
        if asked and time.monotonic() < asked[0] and whole in YES | NO and (whole in NO or not re.search("[?？]", text)):
            _, kind, what = asked
            if whole in NO or kind not in ("return", "place") and whole not in PLAIN:
                self.desk.turn(how, text, "ask", "그대로 둘게요.")
            elif kind == "return":
                self.hang(how, text, what, stops)
            elif kind == "place":
                self.place(how, text, stops, *what)
            elif kind == "hooks":
                self.keep_hooks(how, text, stops, *what)
            elif kind == "base":
                self.base(how, text, stops, what)
            elif kind == "deliver":
                self.deliver(how, text, stops, *what)
            else:
                self.record(how, text, stops, *what)
            return True
        last = self.last[1] if time.monotonic() < self.last[0] else ""
        if last and not asked and whole in NO:
            self.last = (0.0, "")
            self.desk.say_command(how, text, "cancel", "")
            return True
        aliases = names()
        got = rack_words.understand(text, aliases, {h["no"] for h in state.get("hooks", [])})
        if got:
            if got[0] in ("hung", "lies", "stands", "gone", "empty", "front"):
                self.record(how, text, stops, *got)
            else:
                self.whole(how, text, stops, *got)
            return True
        got = understand(text, aliases, {h["no"] for h in state.get("hooks", [])}, last)
        if got is None:
            if not state["ok"]:
                return False
            request = parse(text, {"".join(k.split()): v for k, v in aliases.items()})
            if not request.action.startswith("deliver"):
                return False
            return self.deliver(how, text, stops, request.action, request.tool)
        if not state["ok"]:
            self.desk.turn(how, text, "error", state["note"])
            return True
        kind, tool, nos = got
        if kind == "ask":
            self.desk.turn(how, text, "ask", tool)
            return True
        if kind == "return":
            self.hang(how, text, tool, stops, nos)
            return True
        try:
            self.home(tool, stores.widen(state, self.places.board, tool, nos))
            self.desk.turn(how, text, "command", f"앞으로 {named(tool, '은는')} {told(self.names(tool))}에 걸게요.", kind, tool)
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why), kind, tool)
        return True

    def record(self, how, text, stops, kind, what, confirmed=None):
        try:
            if not self.now["ok"]:
                raise PlaceError(self.now["note"])
            state = {**self.places.state(), "stand": self.now.get("stand", [])} if confirmed else self.now
            note, same, args = rack_words.fact(state, kind, what)
            if self.stopped(how, text, stops):
                return
            if same:
                self.desk.turn(how, text, "command", f"이미 {note} 기록돼 있어요.")
                return
            if not confirmed:
                self.ask(stops, "record", (kind, what, args))
                self.desk.turn(how, text, "ask", f"{note} 기록할까요?")
                return
            if args != confirmed:
                raise PlaceError("후크가 바뀌었어요. 다시 말해 주세요.")
            if kind == "front":
                self.change(self.places.blocks, *args, "front", "사람")
            elif kind == "empty":
                self.empty(args[0])
            else:
                {"hung": self.hung, "lies": self.lies, "stands": self.stands, "gone": self.gone}[kind](*args)
            self.desk.turn(how, text, "command", f"{note} 기록했어요.")
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why))

    def deliver(self, how, text, stops, action, tool, confirmed=None):
        """사람이 알려 준 순서와 지금 걸린 곳으로 계산한 가림을 함께 본다."""
        try:
            if stores.upright(self.places.board, tool):      # 정해진 칸에서 뽑으므로 걸이판 기록을 보지 않는다
                return self.search(how, text, stops, action, tool)
            try:
                plan = self.places.take_plan(tool)
            except NoRecord:
                return self.search(how, text, stops, action, tool, "위치 기록이 없어")
            state = self.places.state()
            if self.stopped(how, text, stops):
                return True
            if not plan[-1]["from"]:
                if plan[-1].get("recheck"):                  # 책상에서 본 지 오래됐다. 그새 걸었을 수 있다
                    return self.search(how, text, stops, action, tool, "책상에 있던 것이 오래된 기록이라")
                raise PlaceError(f"{named(tool, '은는')} 이미 책상에 있어요.")
            hung = rack_words.hanging(state)
            fronts = {step["tool"] for step in plan[:-1]}
            if any(len(h["tools"]) > 1 and any(t["tool"] == tool for t in h["tools"]) for h in state["hooks"]):
                raise PlaceError("같은 후크에 겹쳐 걸린 공구는 직접 치워 주세요.")
            if len(fronts) > 1:
                raise PlaceError("앞을 가리는 공구가 둘 이상이에요. " + take_words(plan))
            if len(hung) > 1:
                paths = self.paths.get(tool) if hung == self.hanging else None
                if paths is None:
                    raise PlaceError("공구가 가리는지 확인 중이에요. 잠시 뒤 다시 말해 주세요.")
                if isinstance(paths, PlaceError):
                    raise paths
                fronts.update(paths)
            if len(fronts) > 1 or any(b["back"] in fronts for b in state.get("blocks", [])):
                raise PlaceError("앞을 가리는 공구가 둘 이상이에요. 직접 치워 주세요.")
            if any(not step["from"] for step in plan[:-1]):
                raise PlaceError("책상에 있는 앞 공구는 직접 치워 주세요.")
            if confirmed:
                if fronts != {confirmed} or confirmed not in hung or tool not in hung:
                    raise PlaceError("앞 공구가 바뀌었어요. 다시 말해 주세요.")
                if not self.stopped(how, text, stops):
                    self.desk.say_command(how, text, action, tool)
            elif fronts:
                front = fronts.pop()
                where = {"deliver": "가운데", "deliver_left": "왼쪽", "deliver_right": "오른쪽"}[action]
                side = "왼쪽" if where == "오른쪽" else "오른쪽"
                self.ask(stops, "deliver", (action, tool, front))
                self.desk.turn(how, text, "ask", f"{named(front, '이가')} {named(tool, '을를')} 가리고 있어요. "
                               f"{named(front, '을를')} 책상 {side}에 먼저 놓고 {named(tool, '을를')} {where}에 드릴까요?")
            else:
                return self.stopped(how, text, stops)
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why), "", tool)
        return True

    def search(self, how, text, stops, action, tool, why=""):
        """기록으로는 어디 있는지 모른다. 로봇에 보내 걸이판에서 찾거나 꽂이에서 뽑게 한다. 찾지 않는 tool_task는 까닭을 말하고 거절한다."""
        upright = stores.upright(self.places.board, tool)
        if not upright and self.places.board.sizes.get(tool, {"way": "fork"})["way"] == "fork":
            raise PlaceError(f"{named(tool, '은는')} 아직 걸이판에서 빼지 못해요.")
        if self.stopped(how, text, stops):
            return True
        self.desk.link.send(action, tool)                    # 그 사이 취소했으면 PlaceError
        link = getattr(self.desk, "desk", self.desk).link
        ready = getattr(link, "ready", None)
        off = ready and ready(action) is False or getattr(link, "listeners", lambda: 1)() == 0
        later = " 연습용이라 로봇은 움직이지 않아요." if self.desk.mode == "fake" else \
            " 그런데 작업 노드의 상태가 오지 않아요. 꺼져 있으면 로봇은 움직이지 않아요." if off else ""
        self.desk.turn(how, text, "command", (f"꽂이에서 {named(tool, '을를')} 뽑아 올게요." if upright else f"{why} 걸이판에서 {named(tool, '을를')} 찾아볼게요.") + later, action, tool)
        return True

    def hang(self, how, text, tool, stops, nos=()):
        """걸라는 명령을 보낸다. 말한 번호(nos)는 이번에만 쓴다. 실제로 움직이는 것은 로봇 쪽 작업 노드다."""
        try:
            state, board, at = self.places.state(), self.places.board, []
            why = stores.refusal(board, tool)
            if why:
                raise PlaceError(why)
            upright = stores.upright(board, tool)
            new = not upright and not nos and not state["homes"].get(tool) and tool not in rack_words.hanging(state)
            if upright:
                nos = []                                     # 말한 번호가 있어도 정해진 칸에 꽂는다
            elif nos:
                at = stores.place(state, board, tool, nos)
            elif new:
                at = next(iter(stores.free(state, board, tool)), None)
                if not at:
                    raise PlaceError(f"{named(tool, '은는')} 정한 자리가 없고, 걸 수 있는 빈 후크도 없어요.")
            if not upright:
                nos = stores.numbers(state, at) if at else self.places.ready(tool)
            if self.stopped(how, text, stops):
                return
            self.desk.link.send("return", tool, *([at] if at else []))
            self.last = time.monotonic() + WAIT, tool
            desk = getattr(self.desk, "desk", self.desk)
            ready = getattr(desk.link, "ready", None)
            later = "연습용이라 로봇은 움직이지 않아요." if self.desk.mode == "fake" else \
                "그런데 작업 노드의 상태가 오지 않아요. 꺼져 있으면 로봇은 움직이지 않아요." if ready and ready("return") is False else "로봇이 움직이니 떨어져 주세요."
            self.desk.turn(how, text, "command", f"{stores.words(tool, nos, stores.said(text), stores.how(board, tool), new)} {later}", "return", tool)
            self.desk.say("info", f"{how}: {text} -> return {tool} {nos}")
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why), "return", tool)

    def sweep(self, how, text, stops):
        """책상의 공구를 모두 정리하라고 보낸다. 이름 없는 return이고, 무엇을 어디에 걸지는 로봇 쪽 give_task가 사진을 보고 정한다."""
        try:
            if self.stopped(how, text, stops):
                return
            self.desk.link.send("return", "")
            ready = getattr(getattr(self.desk, "desk", self.desk).link, "ready", None)
            later = " 연습용이라 로봇은 움직이지 않아요." if self.desk.mode == "fake" else \
                " 그런데 작업 노드의 상태가 오지 않아요. 꺼져 있으면 로봇은 움직이지 않아요." if ready and ready("return") is False else ""
            self.desk.turn(how, text, "command", "책상을 찍어 보고 공구를 하나씩 정리할게요." + later)
            self.desk.say("info", f"{how}: {text} -> 책상 정리")
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why))

    def place(self, how, text, stops, tool, ids):
        """자리 없는 공구에 물어본 빈 후크를 자리로 정하고 건다. 그 사이 바뀌었으면 정하지 않는다."""
        try:
            state = self.places.state()
            steps = rack_words.tidy(state, self.places.board, state["homes"])
            if not any(s["tool"] == tool and s["to"] == ids and s.get("new") and not s["why"] for s in steps):
                raise PlaceError("걸이판이 바뀌었어요. 다시 말해 주세요.")
            if self.stopped(how, text, stops):
                return
            self.home(tool, ids)
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why), "return", tool)
            return
        self.hang(how, text, tool, stops)

    def base(self, how, text, stops, asked):
        """물어본 그대로일 때만 지금 걸린 곳을 기준 배치로 쓴다."""
        try:
            if rack_words.baseline(self.places.state(), self.places.board) != asked:
                raise PlaceError("걸이판이 바뀌었어요. 다시 말해 주세요.")
            if self.stopped(how, text, stops):
                return
            self.change(self.places.set_homes, *asked)
            self.desk.say("info", f"기준 배치: {asked[0]}, 자리 지움: {asked[1]}")
            self.desk.turn(how, text, "command", "지금 배치를 기준으로 정했어요. \"정리해 줘\"라고 하면 여기에 맞춰요.", "look", "", [])
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why))

    def ask_hooks(self, how, text, stops):
        """방금 본 후크가 목록과 다르면 바꿀 것을 보여 주고 묻는다. 같거나 본 지 오래됐으면 False"""
        look = self.places.looked()
        if not look or time.time() - look["at"] > FRESH:
            return False
        board, state = self.places.board, self.places.state()
        found = hook_update.seen(board, state, look)
        if not found:
            return False
        items, gone, new = found
        under = [NAMES[t] for t in look["hidden"] if t in NAMES]
        if under:
            raise PlaceError(f"{', '.join(under)}에 가려 후크 자리를 알 수 없어요. 그 공구를 빼고 \"걸이대 확인해 봐\"부터 다시 해 주세요.")
        no = {h["id"]: h["no"] for h in state["hooks"]}
        spot = lambda ids: ", ".join("{}행 {}-{}열".format(*re.findall(r"\d+", i)) for i in ids)
        said = [f"뺄 것은 {spot(gone)}이에요."] if gone else []
        said += [f"넣을 것은 {spot(new)}이고, 휜 후크로 적을게요."] if new else []
        blind = sorted(no[i] for i in look["hidden"] if i in no and i not in gone)
        said += [f"{told(blind)}은 가려서 못 봤으니 그대로 둘게요."] if blind else []
        if self.stopped(how, text, stops):
            return True
        self.desk.turn(how, text, "ask", f"후크가 목록과 달라요. {' '.join(said)} 번호는 왼쪽 위부터 1번으로 다시 매겨요. 이대로 바꿀까요?", "look", "", [])
        self.ask(stops, "hooks", (board.version, items))
        return True

    def keep_hooks(self, how, text, stops, version, items):
        """물어본 후크 목록을 파일과 DB에 저장한다. 로봇 PC는 다음 명령을 시작할 때 따라 맞춘다."""
        try:
            if self.stopped(how, text, stops):
                return
            note = self.edit_hooks(version, items, in_order=True)
            if note or not self.now["ok"]:
                raise PlaceError(note or "DB를 맞추지 못했어요.")
            spots = ", ".join(f"{h['no']}번 {h['row']}행 {h['cols'][0]}-{h['cols'][1]}열" for h in sorted(self.now["hooks"], key=lambda h: h["no"]))
            self.desk.say("info", f"후크 목록 저장: {spots}")
            self.desk.turn(how, text, "command", f"후크 {len(self.now['hooks'])}개를 저장했어요. {spots}. 공구 자리는 \"앞으로 망치는 1번에 걸어\"처럼 정해 주세요.", "look", "", [])
        except PlaceError as why:
            self.desk.turn(how, text, "error", str(why))

    def ask_base(self, how, text, stops, answer):
        """저장한 뒤 정리 기준으로도 삼을지 묻는다."""
        try:
            plan = rack_words.baseline(self.now, self.places.board)
        except PlaceError as why:
            self.desk.turn(how, text, "command", f"{answer} {why}", "look", "", [])
            return
        if not any(plan):
            self.desk.turn(how, text, "command", answer + " 기준 배치와 같아요.", "look", "", [])
            return
        if self.stopped(how, text, stops):
            return
        lose = f" {', '.join(NAMES.get(t, t) for t in plan[1])} 자리는 지워져요." if plan[1] else ""
        self.desk.turn(how, text, "ask", f"{answer} 이 배치를 정리할 때의 기준으로 삼을까요?{lose}", "look", "", [])
        self.ask(stops, "base", plan)

    def whole(self, how, text, stops, kind, what):
        """걸이판 전체를 보거나 저장하거나 정리해 달라는 말. 마지막 값은 화면에서 짚어 줄 후크들이다."""
        state, turn = self.now, self.desk.turn
        if kind == "ask" or not state["ok"]:
            turn(how, text, "ask" if state["ok"] else "error", what if state["ok"] else state["note"])
            return
        desk = getattr(self.desk, "desk", self.desk)       # ShelfDesk.link는 명령을 보낼 때 쓰는 대리자다
        caution = getattr(desk.link, "caution", None)
        note = caution(what if kind == "where" else "") if caution else ""
        if note and kind != "save":
            turn(how, text, "ask", note)
            return
        try:
            if kind == "check":
                if not self.stopped(how, text, stops):
                    self.desk.say_command(how, text, "check", "")
            elif kind == "save" and self.ask_hooks(how, text, stops):
                return
            elif kind == "save":
                self.change(self.places.save, "사람")
                answer = note or (rack_words.everything(self.now) if self.now["ok"] else self.now["note"])
                answer = "지금 상태를 저장했어요. " + answer
                if note or not self.now["ok"]:
                    turn(how, text, "command", answer, "look", "", [])
                else:
                    self.ask_base(how, text, stops, answer)
            elif kind == "look":
                turn(how, text, "command", rack_words.look(state, what), "look", "", [h["id"] for h in state["hooks"] if h["no"] in what])
            elif kind == "list":
                turn(how, text, "command", rack_words.everything(state), "look", "", [])
            elif kind == "stand":
                turn(how, text, "command", rack_words.standing(state), "look", "", [])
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
                if what == "home" and SWEEP.search(re.sub(r"\s", "", text)):
                    self.sweep(how, text, stops)
                    return
                target = state["homes"]
                if what == "saved":
                    target = {}
                    for i, h in saved["hooks"].items():
                        for tool in h["tools"]:
                            target.setdefault(tool, []).append(i)
                steps = rack_words.tidy(state, self.places.board, target)
                answer, tool = rack_words.tidy_words(state, steps)
                step = next((s for s in steps if s["tool"] == tool), {"to": []})
                if self.stopped(how, text, stops):
                    return
                turn(how, text, "ask" if tool else "command", answer, "look", tool, step["to"])
                if tool:
                    self.ask(stops, "place", (tool, step["to"])) if step.get("new") else self.ask(stops, "return", tool)
        except PlaceError as why:
            turn(how, text, "error", str(why))
