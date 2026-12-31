"""voice_command로 공구를 빼거나 건다. Enter 확인은 tool_task를 켠 터미널에서 한다."""
import argparse
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.logging import get_logger
from rclpy.utilities import remove_ros_args

from gt_control.common import grip, settings
from gt_control.rack import board_take
from gt_control.rack.board_return import Return, step_option
from gt_control.rack.board_look import Look
from gt_control.rack.board_take import SPOT
from gt_control.common.photo_eyes import NoEyes, ToolEyes
from gt_control.common.robot import Stop
from gt_interfaces.msg import VoiceCommand
from gt_task.places import EMPTY, FULL, NAMES, SCENE, PlaceError, Places, named
from gt_task.task_state import TaskState, question
from gt_voice import tools

log = get_logger("tool_task")
# 로봇을 마주 본 사람의 왼쪽이 +x다
SPOTS = {"deliver": SPOT, "deliver_left": (SPOT[0] + 100, *SPOT[1:]), "deliver_right": (SPOT[0] - 100, *SPOT[1:])}
WHERE = {SPOT: "책상 가운데", SPOTS["deliver_left"]: "책상 왼쪽", SPOTS["deliver_right"]: "책상 오른쪽"}
HEARD = 1.0                 # 이동이 끝난 뒤에도 정지의 답을 이만큼(초) 더 기다려 본다
CHANGED = "확인하는 사이에 걸린 곳이 바뀌었습니다. 다시 말해 주세요."


def around(state, tool):
    """(걸려 있는 다른 공구들, 움직이기 전에 사람이 확인할 후크들의 설명). 모르는 물건이 있으면 PlaceError"""
    hung, unsure = {}, []
    for h in state["hooks"]:
        if h["state"] == FULL and not h["tools"]:
            raise PlaceError(f"{h['no']}번 후크에 모르는 물건이 있어 부딪히는지 계산할 수 없습니다.")
        if h["state"] not in (FULL, EMPTY):              # 스캔이 확인하지 못하면 예전 기록이 남아 있을 수 있다
            unsure.append(f"{h['no']}번 " + (", ".join(NAMES.get(t["tool"], t["tool"]) for t in h["tools"]) or "비어 있음"))
        for t in h["tools"]:
            if t["tool"] != tool:
                hung.setdefault(t["tool"], []).append(h["id"])
    return list(hung.items()), unsure


def hooks(places, tool, state=None, at=()):
    """걸 때: (목적지, 이미 걸린 공구들, 확인할 것들). 번호는 바뀔 수 있어 후크는 id로 넘긴다."""
    numbers = places.ready(tool, at) if at else places.ready(tool)
    if state is None:
        state = places.state()
    ids = list(at) or state["homes"].get(tool, [])
    by = {h["id"]: h for h in state["hooks"]}
    if not ids or set(numbers) != {by[i]["no"] for i in ids}:
        raise PlaceError("공구 자리나 후크 번호가 바뀌었습니다. 다시 확인해 주세요.")
    hung, unsure = around(state, tool)
    if any(by[i]["tools"] or by[i]["state"] == FULL for i in ids):
        raise PlaceError("걸 자리에 물건이 있습니다.")
    return ids, hung, unsure


def pickup(state, step):
    """뺄 때: (걸린 후크들, 다른 공구들, 확인할 것들)"""
    tool, ids = step["tool"], step["from"]
    if not ids:
        raise PlaceError(f"{named(tool, '은는')} 이미 책상에 있습니다.")
    now = {h["id"] for h in state["hooks"] for t in h["tools"] if t["tool"] == tool}
    if now != set(ids):
        raise PlaceError(CHANGED)
    hung, unsure = around(state, tool)
    for other, other_ids in hung:
        if now.intersection(other_ids):
            raise PlaceError(f"{named(other, '과와')} 같은 후크에 겹쳐 있어 뺄 수 없습니다.")
    if step.get("recheck"):
        nos = ", ".join(str(h["no"]) for h in state["hooks"] if h["id"] in ids)
        unsure.append(f"{nos}번에 {NAMES.get(tool, tool)}")
    return ids, hung, unsure


def taking(places, tool, placed=(), state=None):
    """앞 공구를 치운 뒤에는 목표 하나만 남아야 한다."""
    *front, step = places.take_plan(tool)
    if state is None:
        state = places.state()
    if front or step["tool"] != tool or any(b["back"] == tool for b in state.get("blocks", [])):
        raise PlaceError(CHANGED)
    ids, hung, unsure = pickup(state, step)
    for name, _ in placed:
        if name in dict(hung) or not any(t["tool"] == name and t["place"] in ("책상", "table") for t in state.get("lying", [])):
            raise PlaceError(CHANGED)
    return ids, hung, unsure


def on_desk(state, spots):
    """책상의 공구를 (이 노드가 놓아 자리를 아는 것 [(공구, 자리)], 자리를 모르는 것 [공구])으로 나눈다."""
    rows = [t for t in state.get("lying", []) if t["place"] in ("책상", "table")]
    known = [(t["tool"], spots[t["tool"]]) for t in rows if t["tool"] in spots and t.get("by", "tool_task") == "tool_task"]
    return known, [t["tool"] for t in rows if t["tool"] not in dict(known)]


def taken(spot, desk):
    name = next(t for t, s in desk if s == spot)
    return f'{WHERE[spot]}에 {named(name, "이가")} 있어요. 치웠으면 "{NAMES.get(name, name)} 치웠어"라고 말해 주세요.'


def free_delivery(places, cfg, tool, spot, state, desk):
    """(놓을 자리, 목표, 먼저 치울 것). 가운데에 이미 놓았으면 왼쪽, 오른쪽을 본다. 쪽을 말했으면 옮기지 않는다."""
    used = {s for _, s in desk}
    choices = [s for s in (list(WHERE) if spot == SPOT else [spot]) if s not in used]
    if not choices:
        raise PlaceError(taken(spot, desk))
    for i, at in enumerate(choices, 1):
        try:
            return at, *delivery(places, cfg, tool, at, state, desk)
        except Stop:                             # 옆 공구에 닿는 자리면 다음 자리를 본다
            if i == len(choices):
                raise


def delivery(places, cfg, tool, spot, state, desk=()):
    """앞 공구를 옆에 놓은 뒤 목표를 뺄 길까지 미리 본다. desk는 이미 책상에 놓인 (공구, 자리)들이다."""
    lying = {"placed": list(desk)} if desk else {}
    *front, step = places.take_plan(tool)
    if step["tool"] != tool:
        raise PlaceError(CHANGED)
    if len(front) > 1:
        raise PlaceError("앞을 가리는 공구가 둘 이상입니다.")
    if front and set(front[0]["from"]).intersection(step["from"]):
        other = front[0]["tool"]
        raise PlaceError(f"{NAMES.get(other, other)}에 가려 있습니다. 같은 후크에 겹쳐 있어 뺄 수 없습니다.")
    target = pickup(state, step)
    ids, hung, _ = target
    blocks = state.get("blocks", [])
    names = {f["tool"] for f in front}
    if any(b["back"] == tool and b["front"] not in names for b in blocks):
        raise PlaceError(CHANGED)
    names.update(board_take.blocking(cfg, tool, ids, SCENE, hung, spot, **lying))
    if not names:
        return target, None
    if len(names) > 1:
        raise PlaceError("앞을 가리는 공구가 둘 이상입니다.")
    name = names.pop()
    if not front:
        front = places.take_plan(name)
    if len(front) != 1 or any(b["back"] == name for b in blocks):
        raise PlaceError("앞을 가리는 공구가 둘 이상입니다.")
    if front[0]["tool"] != name:
        raise PlaceError(CHANGED)
    first = pickup(state, front[0])
    side = SPOTS["deliver_left"] if spot == SPOTS["deliver_right"] else SPOTS["deliver_right"]
    used = {s for _, s in desk}
    if side in used:                             # 남은 한 곳을 본다
        other = next(s for s in WHERE if s not in (spot, side))
        if other in used:
            raise PlaceError(taken(side, desk))
        side = other
    if board_take.blocking(cfg, name, first[0], SCENE, first[1], side, **lying):
        raise PlaceError("앞 공구도 가려 있어 먼저 뺄 수 없습니다.")
    others = [(t, h) for t, h in hung if t != name]
    if board_take.blocking(cfg, tool, ids, SCENE, others, spot, placed=[*desk, (name, side)]):
        raise PlaceError(f"{named(name, '을를')} 옆에 놓아도 {named(tool, '이가')} 가려 있습니다.")
    return target, (name, first, side)


def plan_text(state, tool, target, spot, first):
    numbers = {h["id"]: h["no"] for h in state["hooks"]}

    def route(name, data, desk):
        hooks = ", ".join(str(numbers[i]) for i in data[0]) + "번 후크"
        where = f"{WHERE[desk]}(x {desk[0]}, y {desk[1]})" if desk else "책상"
        start, end = (hooks, where) if desk else (where, hooks)
        return f"{NAMES.get(name, name)}: {start} → {end}"

    goal = route(tool, target, spot)
    return f"먼저 {route(*first)} / 다음 {goal}" if first else goal


class Guard:
    """음성 명령으로 움직일 때 취소를 살핀다. board_return, board_take의 동작 앞에 끼운다."""
    unsure = ()               # 확인하지 못한 것. 움직이기 전에 사람에게 묻는다
    moving = False
    unheard = False           # 마지막 정지에 답이 없었다. 밀린 정지가 다음 이동을 멈출 수 있다
    engaged = False           # 공구를 쥐었거나 후크 사이에 있다. 이때 실패하면 사람이 풀어 줘야 한다

    def tell(self, kind, text):
        pass                                    # ToolTask가 작업을 맡길 때 연결한다

    def look(self, note):
        self.tell("확인 중", note)
        return super().look(note)

    def check_cancel(self):
        if self.cancel.is_set():
            raise Stop("정지 요청으로 중단했습니다.")
        if hasattr(self, "ros") and self.ros.node.get_node_names().count("gt_control") > 1:
            raise Stop("다른 gt_control 노드가 켜졌습니다.")

    def check_stop(self):
        self.check_cancel()
        getattr(super(), "check_stop", lambda: None)()     # 자 고정(Scan)에는 없다

    def check_quit(self):
        getattr(super(), "check_quit", lambda: None)()
        if self.cancel.is_set():
            raise Stop("정지 요청으로 중단했습니다.")

    def show(self, *args):
        self.check_cancel()                       # 이동 중이면 watch가 Stop을 받아 로봇을 멈춘다
        return super().show(*args)

    def watch(self, start, left, limit, note):
        self.tell("이동 중", note.removeprefix("이동: ").replace("홈포즈", "처음 자세"))
        return super().watch(start, left, limit, note)

    def halt(self):
        """다른 스레드에서 부른다. 화면이나 로봇 응답을 기다리지 않고 바로 멈춘다.
        이동 명령이 정지보다 늦게 닿을 수 있어 이동이 끝난 것을 볼 때까지 되풀이한다.
        드라이버는 정지를 받은 순서대로 처리한다. 마지막 정지의 답을 받으면 앞서 답이 없던 것도 밀려 있지 않다."""
        end = None
        while self.moving or self.unheard:
            if not self.moving:
                end = end or time.monotonic() + HEARD
                if time.monotonic() > end:
                    return
            try:
                self.robot.halt()
                self.unheard = False
            except Exception as error:          # 답이 없어도 멈출 때까지 다시 보낸다
                self.unheard = True
                log.error(f"정지 명령에 답이 없어 다시 보냅니다: {error!r}")
            time.sleep(0.05)

    def unanswered(self):
        """이동이 끝난 뒤 부른다. 이상으로 멈추며 보낸 정지에 답이 없었으면 다시 보내 본다."""
        if getattr(getattr(self, "robot", None), "unheard", False) is True:
            self.unheard = True
            self.halt()
        return self.unheard

    def fingers(self, width):
        self.check_stop()
        self.tell("이동 중", "공구 잡기" if self.closing(width) else "손가락 벌리기")
        return super().fingers(width)

    def ask(self, text, note):
        if not self.confirm:
            raise Stop(f"사람의 확인이 필요합니다. {note}")
        if self.unsure:
            told, self.unsure = "; ".join(self.unsure), ()
            if self.ask(f"  움직이기 전에 확인하세요({told}). 실제로도 그러면 Enter, 다르면 q: ", "후크를 확인하세요"):
                raise Stop("기록과 달라 그만뒀습니다. 화면에서 걸린 공구를 먼저 고치거나 놓을 자리를 비워 주세요.")
        self.tell("확인 대기", question(text, note))
        answer = super().ask(text, note)
        self.check_cancel()
        self.tell("확인 중", "다음 동작을 확인하고 있어요.")
        return answer


class VoiceReturn(Guard, Return):
    hanging = False

    def setup(self, name, numbers, scene, hung=()):
        super().setup(name, numbers, scene, hung)
        if self.tool["way"] == "fork":           # 집는 힘과 방법이 다르다. 말로 거는 길은 실기로 확인하지 않았다
            raise Stop(f"{named(name, '은는')} 아직 말로 걸지 못해요. 손으로 걸어 주세요.")
        self.table_grip()
        if self.hole and self.eyes is None:      # 사람이 사진을 보지 않으므로 이름은 YOLO가 확인한다. 없으면 묻는다
            try:
                self.eyes = ToolEyes()
            except NoEyes as why:
                if not self.confirm:
                    raise Stop(f"{why}. 사람의 확인 없이는 공구를 가려낼 수 없습니다.") from why
                log.warning(f"{why}. 찾은 공구가 맞는지 사람에게 묻습니다.")

    def closing(self, width):
        return width <= self.found.grasp.close_to

    def sending(self, width):
        return dict(engaged=True) if self.closing(width) else {}

    def fingers(self, width):
        got, gripped = super().fingers(width)
        if width > self.found.grasp.close_to and not self.hanging and not gripped and got >= width - 5:
            self.engaged = False                # 못 잡아서 다시 벌렸다
        return got, gripped

    def hang_up(self):
        self.hanging = True                     # 놓은 뒤에도 홈포즈로 돌아올 때까지는 후크 사이에 있다
        super().hang_up()
        self.engaged = False

    def close(self):
        try:
            if self.eyes:
                self.eyes.close()
            if hasattr(self, "rg"):
                self.rg.client.close()
        finally:
            super().close()


class VoiceTake(Guard, Look):
    pull = True              # Look.run이 측정 후 Take.run까지 이어 간다
    where = "걸이"            # 공구가 있는 곳: 걸이, 손, 책상. 도중에 멈추면 이것으로 DB를 고친다

    def inspect(self, measure):
        self.tell("확인 중", "걸린 공구의 위치와 잡을 곳을 재고 있어요.")
        if not super().inspect(measure):
            return False
        self.check_cancel()
        if self.read_state() != self.planned_state:
            raise PlaceError(CHANGED)
        self.check_cancel()
        self.tell("확인 중", "잰 위치로 공구를 빼는 길을 확인하고 있어요.")
        return True

    def closing(self, width):
        return width < self.expected

    def sending(self, width):
        return dict(where="손") if self.closing(width) else {}

    def follow(self, path, note):
        self.engaged = True                     # 곧게 가는 첫 이동부터 손이 후크 사이에 있다
        super().follow(path, note)

    def open_hand(self):
        super().open_hand()
        if self.where == "손":
            self.where = "책상"

    def run(self):
        done = super().run()
        if done is True:
            self.engaged = False
        return done


class ToolTask:
    def __init__(self, node, step=False):
        self.go = not step
        node.declare_parameter("confirm", True)
        self.node, self.cancel = node, threading.Event()
        self.spots = {}                         # 이 노드가 책상에 놓은 {공구: 자리}. DB에는 책상이라고만 남는다
        self.pool, self.job, self.move, self.halter, self.stuck = ThreadPoolExecutor(1), None, None, None, ""
        self.lock = threading.Lock()                # 정지 스레드를 띄우는 일과 작업이 끝나는 일이 엇갈리지 않게 한다
        self.state = TaskState(node)
        node.create_subscription(VoiceCommand, "voice_command", self.put, 10)

    takes = ("return",)              # 전달(SPOTS) 말고 받는 명령

    def put(self, msg):
        action = msg.action
        if action in ("hold", "release") and action not in self.takes:      # ruler_task가 받는다
            return
        if self.job and not self.job.done():
            if action in ("stop", "cancel"):
                self.halt()
                log.info(f"{action} 명령을 받았습니다.")
                self.state.notice(stopping=True)
            else:
                self.state.notice()
                log.warning(f"다른 작업 중이라 {action} 명령을 받지 않았습니다.")
        elif action not in self.takes and action not in SPOTS:
            return
        elif self.stuck:
            log.warning(f"명령을 받지 않습니다. {self.stuck}")
        else:
            self.confirm = self.node.get_parameter("confirm").value
            self.cancel.clear()
            self.halter = None
            if self.state.runs:
                self.state.runs.start(action, msg.tool)
            self.state.tell("확인 중", self.opening(msg))
            self.job = self.pool.submit(self.work, action, msg.tool, list(getattr(msg, "hooks", ())))

    def opening(self, msg):
        return f"{named(msg.tool or '공구', '을를')} 옮길 자리와 길을 확인하고 있어요."

    def renew(self):
        """등록하거나 고친 공구의 이름과 치수를 다시 읽는다. 작업 도중에 치수가 바뀌면 안 되므로 움직이기 전에만 부른다."""
        try:
            tools.refresh()
        except Exception as why:                    # 못 읽어도 알고 있던 값으로 일한다
            log.warning(f"공구를 다시 읽지 못해 알고 있던 값을 씁니다: {why!r}")

    def halt(self):
        self.cancel.set()
        with self.lock:
            if self.move and not (self.halter and self.halter.is_alive()):
                self.halter = threading.Thread(target=self.move.halt, daemon=True)
                self.halter.start()

    def drop(self, places, tool, ids, where):
        """공구를 쥐었거나 후크 사이에서 실패했다. 사람이 풀 때까지 새 명령을 받지 않는다."""
        self.stuck = f"{tool} 옮기기가 도중에 멈췄습니다. " + (
            "공구는 아직 걸려 있습니다. " if where == "걸이" else "공구를 빼고 ") + "팔을 홈포즈로 옮긴 뒤, 화면의 걸이판 기록이 실제와 같은지 보고 tool_task를 다시 켜세요."
        log.error(self.stuck)
        place = {"걸이": "아직 걸려 있어요.", "책상": "책상에 놓았어요.", "손": "위치를 확인해 주세요."}
        self.result("잠김", f"{named(tool or '공구', '을를')} 옮기다 멈췄어요. {place[where]} "
                        "새 명령을 받지 않아요. 담당자를 불러 주세요.")
        try:
            if where == "손":
                places.lost(tool, ids)
            elif where == "책상":
                self.put_down(places, tool)
        except PlaceError as why:
            log.error(f"{tool} 위치를 기록하지 못했습니다: {why}")

    def put_down(self, places, tool):
        places.lies(tool, "책상", "tool_task", left=EMPTY)      # 직접 뺐으므로 그 후크는 비었다

    def record(self, work, tool, told):
        """홈포즈까지 왔으면 그 뒤에 취소했어도 끝난 것이다. 옮긴 줄 모르고 또 가면 부딪힌다."""
        try:
            work()
            log.info(f"{tool} {told}")
        except Exception as why:
            self.stuck = f"{tool} 옮기기는 끝났지만 DB에 남기지 못했습니다. 화면에서 걸린 공구를 고친 뒤 tool_task를 다시 켜세요."
            log.error(f"{self.stuck} ({why})")
            self.result("잠김", f"{named(tool or '공구', '을를')} 옮겼지만 위치를 저장하지 못했어요. 담당자에게 걸이판 기록 확인을 부탁해 주세요.")

    def result(self, kind, text):
        self.state.tell(kind, self.prefix + text)

    def move_one(self, places, cfg, tool, data, spot, state, placed=(), first="", begun=False):
        ids, hung, unsure = data
        if unsure and not self.confirm:
            raise Stop("사람의 확인이 필요합니다. " + ", ".join(unsure))
        self.check_start()
        with closing((VoiceTake if spot else VoiceReturn)(cfg)) as move:
            move.tell = self.state.tell
            move.go, move.confirm = self.go, self.confirm
            move.begun, move.plan_text = begun, self.plan
            move.cancel, move.unsure = self.cancel, unsure
            if spot:
                move.read_state, move.planned_state = places.state, state
                move.remote = board_take.no_window()
                if placed:
                    move.setup(tool, ids, SCENE, hung, spot, placed=placed)
                else:
                    move.setup(tool, ids, SCENE, hung, spot)
            else:
                move.setup(tool, ids, SCENE, hung)
            with self.lock:
                self.move = move
            try:
                move.check_stop()
                self.started = True
                if move.run() is not True:
                    self.quit_early = True
                    raise Stop("터미널에서 그만뒀습니다.")
            finally:
                with self.lock:
                    self.move, halter = None, self.halter
                if halter:                      # 정지를 보내는 중에 ROS를 닫지 않는다. 답은 한 번에 2초까지 기다린다
                    halter.join(HEARD + 5)
                if first and move.where == "책상":
                    self.prefix = first
                if spot and move.where == "책상":
                    self.spots[tool] = spot
                if move.engaged:
                    if not spot and move.hanging:
                        self.prefix = "후크에 걸렸는지는 확인하지 못했어요. "
                    self.drop(places, tool, ids, move.where if spot else "손")
                elif move.unanswered():
                    self.stuck = "로봇이 정지 명령에 답하지 않았습니다. 드라이버를 확인한 뒤 tool_task를 다시 켜세요."
                    log.error(self.stuck)
                    self.result("잠김", "로봇이 멈춤 명령에 답하지 않았어요. 새 명령을 받지 않아요. 담당자를 불러 주세요.")
            self.prefix = first or self.prefix
            self.state.tell("확인 중", "공구 위치를 기록하고 있어요.")
            if spot:                            # 연결을 닫다가 실패해도 남도록 먼저 적는다
                self.spots[tool] = spot
                self.record(lambda: self.put_down(places, tool), tool, f"책상에 놓기 완료: {spot}")
            else:
                if move.seen:                   # --step에서 사람이 걸린 것을 보고 Enter를 눌렀다
                    return self.record(lambda: places.hung(tool, ids, "tool_task"), tool, f"걸기 완료: {ids}")
                self.prefix = f"{named(tool, '이가')} 후크에 걸렸는지는 확인하지 못했어요. "
                self.record(lambda: places.hung_unseen(tool, ids, "tool_task"), tool, f"후크에 걸렸는지는 확인하지 못했습니다: {ids}")

    def check_start(self):
        if "gt_control" in self.node.get_node_names():
            raise Stop("다른 gt_control 노드가 로봇을 사용 중입니다.")
        if self.cancel.is_set():
            raise Stop("시작 전에 취소했습니다.")

    def work(self, action, tool, at=()):
        spot = SPOTS.get(action)
        self.started = self.quit_early = False
        self.prefix = ""
        self.renew()
        try:
            with grip.robot_lock():
                self.check_start()
                places, cfg = Places(), settings.load()
                placed = []
                state = deepcopy(places.state())
                desk, loose = on_desk(state, self.spots) if spot else ([], [])
                if spot:
                    spot, target, first = free_delivery(places, cfg, tool, spot, state, desk)
                    if loose:                    # 사람이 놓았거나 노드를 다시 켜서 어디 있는지 모른다
                        target[2].append(f"책상의 {', '.join(NAMES.get(t, t) for t in loose)}: 놓을 자리에 없음")
                else:
                    target, first = hooks(places, tool, state, at), None
                if places.state() != state:
                    raise PlaceError(CHANGED)
                self.plan = plan_text(state, tool, target, spot, first) + ". 팔 둘레와 놓을 자리를 비워 주세요."
                log.info(self.plan)
                self.state.tell("확인 중", self.plan)
                if first:
                    name, data, side = first
                    questions = set(target[2])
                    data[2].extend(q for q in target[2] if q not in data[2])
                    note = f"{named(name, '은는')} {WHERE[side]}에 놓았어요. "
                    self.move_one(places, cfg, name, data, side, state, desk, first=note)
                    if self.stuck:
                        return
                    self.check_start()
                    placed.append((name, side))
                    self.result("확인 중", "걸이판을 다시 확인하고 있어요.")
                    ids, hung, _ = target
                    expected = {t: set(h) for t, h in hung if t != name}
                    state = deepcopy(places.state())
                    if set(on_desk(state, self.spots)[1]) - set(loose):      # 옮기는 사이 사람이 책상에 더 놓았다
                        raise PlaceError(CHANGED)
                    target = taking(places, tool, placed, state)
                    now, others, unsure = target
                    if not set(unsure) <= questions:
                        raise PlaceError(CHANGED)
                    unsure.clear()
                    if set(ids) != set(now) or expected != {t: set(h) for t, h in others}:
                        raise PlaceError(CHANGED)
                    if board_take.blocking(cfg, tool, now, SCENE, others, spot, placed=[*desk, *placed]) or places.state() != state:
                        raise PlaceError(CHANGED)
                self.move_one(places, cfg, tool, target, spot, state, [*desk, *placed], begun=bool(placed))
            if not self.stuck:
                if spot:
                    self.result("완료", f"{named(tool, '을를')} {WHERE[spot]}에 놓고 처음 자세로 돌아왔어요.")
                else:
                    self.result("완료", "처음 자세로 돌아왔어요.")
        except (PlaceError, Stop, grip.GripError) as why:
            log.warning(f"{tool} {'빼기' if spot else '반납'} 중단: {why}")
            if self.cancel.is_set() or self.quit_early:
                self.result("취소", "요청을 취소했어요.")
            else:
                reason = "걸이판 기록을 읽지 못했어요." if str(why).startswith("DB") else str(why)
                self.result("중단" if self.started else "거절", reason)
        except Exception as error:
            self.result("중단", "작업 중 오류가 났어요. 담당자를 불러 주세요.")
            log.error(f"{tool} {'빼기' if spot else '반납'} 오류: {error!r}")

    def close(self):
        self.halt()
        self.pool.shutdown()
        self.state.close()


def cli():
    parser = argparse.ArgumentParser(prog="tool_task", allow_abbrev=False)
    step_option(parser)
    args = parser.parse_args(remove_ros_args()[1:])
    # Return의 Ros()가 기본 컨텍스트를 열고 닫는다. 명령을 받는 쪽은 따로 계속 돌린다.
    with Context() as context, SingleThreadedExecutor(context=context) as executor:
        node = rclpy.create_node("tool_task", context=context)
        task = ToolTask(node, args.step)
        executor.add_node(node)
        done = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: done.set())
        try:
            log.info("공구를 빼거나 거는 명령을 기다립니다. 정지는 q 또는 ㅂ와 Enter입니다.")
            while not done.is_set():
                executor.spin_once(timeout_sec=0.1)
        finally:
            task.close()
            node.destroy_node()


if __name__ == "__main__":
    cli()
