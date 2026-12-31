"""말이나 글로 받은 공구를 걸이판에서 찾아 빼서, 홈포즈에서 사람이 당기면 놓는다. '정리해'라고 하면 책상의 공구를 다 걸고, 드라이버와 쇠줄은 꽂이에 꽂는다. 실제 로봇이 움직인다.

tool_task 대신 켠다. 둘을 같이 켜면 로봇이 명령을 두 번 받는다. 로봇 잠금은 작업할 때 스스로 잡으니 robot-run을 붙이지 않는다.
무엇을 줄지는 Neo4j의 별명과 작업으로 정하고, 어디 있는지는 사진으로 찾는다. DB는 읽기만 하고, --record를 붙여야 자리를 적는다.

  give_task                     켜 두고 계속 시킨다. 이 터미널에 글로 치거나, listen이나 화면에 말한다
  give_task --say "망치 줘"      마이크 없이 이 말 하나만 하고 끝낸다. "정리해", "망치 걸어줘"도 된다
"""
import argparse
import re
import select
import signal
import sys
import threading
from contextlib import closing, contextmanager

import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.logging import get_logger
from rclpy.utilities import remove_ros_args

from gt_control.common import grip, settings
from gt_control.pick import tool_give
from gt_control.rack import board_take, hang
from gt_control.rack.board_give import Give
from gt_control.rack.board_return import step_option
from gt_control.rack.hang_run import scene_dir
from gt_control.common.robot import Stop
from gt_control.common.scene_scan import QUICK
from gt_control.common.tool_shoot import HOME, HOME_WRIST, Web
from gt_interfaces.msg import VoiceCommand
from gt_task import hook_update, rack_words, side_jobs, stand, stores, tidy
from gt_task.no_enter import NoEnter
from gt_task.places import EMPTY, NAMES, SCENE, Board, PlaceError, Places, named, understand
from gt_task.runs import RunLog
from gt_task.tool_task import SPOTS, ToolTask
from gt_task.tools import new_tool
from gt_task.tools.tool_store import StoreError
from gt_voice.command import SAVE, answer, parse, side_job
from gt_voice.tool_db import ToolDB, ToolDBError

log = get_logger("give_task")
HAND = "작업자 손"
# 공구를 건네고 거는 일이 아닌 것들(side_jobs). {명령: 하는 일}
SIDE = {"hold": "자 누르기", "catch": "든 자 잡기", "register": "새 공구 재기", "nut": "너트에 맞추기"}
RESET = "공구를 빼고 팔을 홈포즈로 옮긴 뒤 give_task를 다시 켜세요."


class Refused(Stop):
    """알아들었지만 할 수 없는 말. 다른 뜻으로 다시 풀지 않는다."""


class VoiceGive(NoEnter, Give):
    where = "걸이"            # 걸이, 손(그리퍼), 작업자 손

    def found(self, ids):
        pass                                    # GiveTask가 DB에 적을 때 연결한다

    def closing(self, width):
        return width < self.expected

    def find_hooks(self, name, scene):
        self.tell("확인 중", f"{named(name, '을를')} 걸이판에서 찾고 있어요.")
        if not super().find_hooks(name, scene):
            return False
        self.check_cancel()
        self.found(["r{}c{}-{}".format(*re.findall(r"\d+", h[0])) for h in self.hooks])
        return True

    def follow(self, path, note):
        self.engaged = True                     # 곧게 가는 첫 이동부터 손이 후크 사이에 있다
        super().follow(path, note)

    def fingers(self, width):
        if self.closing(width):
            self.where = "손"
        return super().fingers(width)

    def open_hand(self):
        if self.held is not None:
            self.tell("확인 대기", "손을 떼고 잠시 기다린 뒤, 공구를 잡고 옆으로 살짝 당겨 주세요.")
        super().open_hand()

    def finish(self, q):
        self.where, self.engaged = HAND, False  # 여기서부터는 빈손이다
        super().finish(q)


class GiveTask(ToolTask):
    """명령을 받고 멈추는 일은 ToolTask의 것을 쓰고, 옮기는 일만 바꾼다."""
    tug, quiet = tool_give.PULL, False
    quick = 1.0
    takes = "return", "check", "hold", "catch", "register", "nut"
    draft = None              # 재고 나서 "응"을 기다리는 새 공구(new_tool.Draft)
    doing, ended, later = ("", []), False, None      # 거는 공구와 자리, 다 마쳤는지, 멈춘 뒤에 할 명령
    record_db = False         # 팀이 함께 쓰는 DB라 켜기 전에는 읽기만 한다

    def __init__(self, *args):
        self.turn = threading.RLock()        # 멈춤, 종료, 새 명령과 resume이 엇갈려 멈춘 작업이 되살아나지 않게 한다
        super().__init__(*args)

    def put(self, msg):
        if msg.action == "tidy":                                 # 이름 없는 return은 책상의 것을 다 걸라는 뜻이다
            msg = VoiceCommand(action="return", tool="")
        with self.turn:
            busy = self.job and not self.job.done()
            if msg.action != "register":
                self.draft = None                                # 다른 일을 시켰으면 등록하려던 것은 잊는다
            if msg.action in ("release", "cancel") and busy and self.let_go(msg.action):
                return
            if msg.action == "release":
                self.nothing_held(busy)
                return
            if msg.action in ("stop", "cancel"):
                self.later = None
            elif not busy:
                self.doing = "", []
            elif msg.action == "return" and msg.hooks and msg.tool == self.doing[0]:
                self.switch(msg)
                return
            super().put(msg)

    def opening(self, msg):
        return f"{SIDE[msg.action]} 준비를 하고 있어요." if msg.action in SIDE else super().opening(msg)

    def let_go(self, action):
        """누르거나 쥔 자를 놓게 한다. 누르기 전의 "놔줘"도 받아 두지만, 그때의 "취소"는 멈추라는 말이다."""
        with self.lock:
            move = self.move
        if self.cancel.is_set() or not (getattr(move, "holding", False) or action == "release" and getattr(move, "early", False)):
            return False
        log.info("놓으라는 말을 받았습니다.")
        move.release()
        return True

    def nothing_held(self, busy):
        if busy:
            self.state.notice()
        elif "gt_control" not in self.node.get_node_names():     # ruler_task가 누르고 있으면 그쪽이 놓는다
            self.state.tell("거절", "지금 누르거나 잡고 있는 자가 없어요.")

    def switch(self, msg):
        """거는 중에 "아니, 5번에 걸어"라고 했다. 집기 전이면 멈추고 다시 시작한다. 집은 뒤에는 멈추면 잠기므로 하던 대로 한다."""
        if self.cancel.is_set():                                 # 이미 멈추는 중이다. 자리를 바꾸려고 멈췄을 때만 새 자리로 고친다
            self.state.notice(stopping=True)
            if self.later:
                self.later = msg
            else:
                log.warning("멈추는 중이라 자리를 바꾸지 않습니다. 멈춘 뒤에 다시 말해 주세요.")
            return
        with self.lock:
            held = self.move is not None and self.move.engaged
        if held or list(msg.hooks) == self.doing[1]:
            self.state.notice()
            log.warning("이미 공구를 집어 자리를 바꾸지 않습니다." if held else "이미 그 자리에 걸고 있습니다.")
            return
        self.later = msg
        self.halt()
        self.state.notice(stopping=True)
        self.job.add_done_callback(self.resume)

    def resume(self, _):
        with self.turn:
            msg, self.later = self.later, None
            if msg and not self.stuck and not self.ended:
                super().put(msg)

    def close(self):
        with self.turn:
            self.later = None
        super().close()                      # resume이 turn을 기다릴 수 있어 놓고 나서 작업이 끝나기를 기다린다

    @contextmanager
    def using(self, move):
        """움직이는 동안 '멈춰'가 이 move로 가게 한다. 공구를 쥔 채 멈췄으면 잠근다."""
        with self.lock:
            self.move = move
        try:
            move.check_stop()
            self.started = True
            yield move
        finally:
            with self.lock:
                self.move, halter = None, self.halter
            if halter:                          # 정지를 보내는 중에 ROS를 닫지 않는다
                halter.join(6)
            if move.engaged:
                self.locked(getattr(move, "caught_by", "공구를 옮기다 멈췄어요."))
            elif move.unanswered():
                self.locked("로봇이 멈춤 명령에 답하지 않았어요.")

    def work(self, action, tool, at=()):
        self.started, self.prefix = False, ""
        self.doing, self.ended = (tool, list(at)) if action == "return" else ("", []), False
        self.renew()
        if action in SIDE:
            return self.side(action, tool)
        name = NAMES.get(tool, tool)
        try:
            scene, away = scene_dir(), action not in SPOTS
            upright = stores.stands(scene, tool)                 # 후크가 아니라 꽂이에 두는 공구
            if not upright and (tool or not away) and hang.load(scene)[1].get(tool, {"way": "fork"})["way"] == "fork":      # 치수가 없거나 빼는 길이 없다
                raise Stop(stores.refusal(tidy.Board(scene), tool) if away else f"{named(tool or '공구', '은는')} 아직 걸이판에서 빼지 못해요.")
            with grip.robot_lock():
                self.check_start()
                places, cfg = Places(), settings.load()
                places.state()                                   # DB에 못 적을 상태면 움직이기 전에 안다
                if hook_update.follow(places, scene):            # 웹에서 저장한 후크 자리로 피할 곳과 걸 곳을 계산한다
                    log.info("웹에서 저장한 후크 목록으로 hooks.json을 맞췄습니다.")
                    places = Places()
                if action == "check":
                    self.state.tell("확인 중", "걸이판을 보러 갈 준비를 하고 있어요.")
                    said = tidy.Tidying(self, cfg, scene, places).check()
                    log.info(said)
                elif away:
                    work = tidy.Tidying(self, cfg, scene, places)
                    said = *work.run(tool, at), work.stood
                    self.ended = True
                    log.info(f"건 것 {said[0]}, 못 한 것 {said[1]}, 확인 못 한 것 {said[2]}, 꽂은 것 {said[3]}")
                elif upright:
                    self.pull(places, cfg, tool, scene)
                else:
                    self.give(places, cfg, tool, scene)
            if not self.stuck:
                self.result("완료", said if action == "check" else tidy.report(*said) if away else f"{named(tool, '을를')} 건넸어요.")
        except Exception as error:
            self.failed(f"{name} {action}", error)

    def failed(self, what, why):
        """작업이 끝까지 가지 못한 까닭을 알린다."""
        if not isinstance(why, (PlaceError, Stop, StoreError, grip.GripError)):
            self.result("중단", "작업 중 오류가 났어요. 담당자를 불러 주세요.")
            log.error(f"{what} 오류: {why!r}")
            return
        log.warning(f"{what} 중단: {why}")
        if self.cancel.is_set():
            self.result("취소", "요청을 취소했어요.")
        else:
            reason = "공구 DB에 연결하지 못했어요." if str(why).startswith("DB") and not isinstance(why, StoreError) else str(why)
            self.result("중단" if self.started else "거절", reason)

    def side(self, action, words):
        """자 누르기, 든 자 잡기, 새 공구 등록, 너트에 맞추기"""
        draft, self.draft = self.draft, None
        try:
            if action == "register" and words and draft and draft.fresh():      # "새 공구"라고 했으면(빈 글) 다시 잰다
                said = self.register(draft, words)               # 이미 잰 것에 답한 말이다. 로봇은 움직이지 않는다
            elif words == SAVE:                                  # 다시 재러 움직이면 안 된다
                raise Stop('등록하려던 공구를 잊었어요. "새 공구 등록해 줘"라고 다시 말해 주세요.')
            else:
                if not self.quiet and action != "register":      # 이 셋은 단계마다 묻는 길이 없다. 묻지 않고 움직이느니 하지 않는다
                    raise Stop("움직이기 전에 묻도록 켜 두어서 이 일은 하지 않아요. --ask와 --step 없이 켜 주세요.")
                with grip.robot_lock():
                    self.check_start()
                    said = getattr(self, f"do_{action}")(words)
            if not self.stuck:
                self.result("완료", said)
        except Exception as why:
            self.failed(SIDE[action], why)

    def do_hold(self, _):
        with closing(side_jobs.VoiceHold()) as move:
            self.steer(move)
            with self.using(move):
                move.run()
        return "자를 놓고 돌아왔어요."

    def do_catch(self, _):
        with closing(side_jobs.VoiceCatch()) as move:
            self.steer(move)
            with self.using(move):
                move.run()
        return "자를 돌려드리고 돌아왔어요."

    def do_nut(self, _):
        with closing(side_jobs.VoiceNut()) as move:
            self.steer(move)
            with self.using(move):
                move.run()
        return "너트 구멍 위에 맞췄어요."

    def do_register(self, words):
        with closing(side_jobs.VoiceGrab(settings.load())) as move:
            self.steer(move)
            move.setup()
            with self.using(move):
                move.run(1)
            if self.stuck:
                return ""
            if not move.saved or not move.result:
                raise Stop("공구를 끝까지 재지 못했어요. 다시 놓고 말해 주세요.")
            folder, seen = move.saved, move.seen
        draft = new_tool.draft(folder, seen)
        try:
            draft.tell(words)
        except StoreError as why:                                # 잰 것은 두고 이름만 다시 묻는다
            self.draft = draft
            return str(why)
        self.draft = draft
        return draft.question()

    def register(self, draft, words):
        """재고 나서 들은 말. 모자란 것이 있으면 다시 묻고, 다 있으면 저장한다."""
        words = "|" if words == SAVE else words
        try:
            draft.tell(words)
        except StoreError:
            self.draft = draft
            raise
        if words != "|" or draft.missing():                      # 새로 들은 것은 저장하기 전에 되짚어 묻는다
            self.draft = draft
            return draft.question()
        if not self.record_db:
            raise Stop("저장하지 않는 상태로 켜져 있어 등록하지 않았어요.")
        return draft.save()

    def steer(self, move):
        """멈춤과 알림, 묻는 방식을 이 작업의 것으로 맞춘다. Hold의 go는 함수라 단계마다 묻는 설정(go)은 넘기지 않는다."""
        move.tell, move.cancel, move.confirm, move.quiet = self.state.tell, self.cancel, self.confirm, self.quiet

    def give(self, places, cfg, tool, scene):
        ids = []

        def found(at):
            ids[:] = at
            self.note(lambda: places.hung(tool, at, "give_task"), "찾은 자리")
        with closing(VoiceGive(cfg)) as move:
            move.tell, move.cancel, move.found = self.state.tell, self.cancel, found
            move.go, move.confirm, move.tug = self.go, self.confirm, self.tug
            move.quiet, move.quick = self.quiet, self.quick
            move.remote, move.only_look = board_take.no_window(), False
            try:
                with self.using(move):
                    if move.find_and_run(tool, scene) is not True:
                        raise Stop("터미널에서 그만뒀습니다.")
            finally:
                if move.where == HAND:          # 뒤에 멈췄어도 건넨 것은 건넨 것이다
                    self.moved(tool, ids, HAND)
                    self.note(lambda: places.lies(tool, HAND, "give_task", left=EMPTY), "건넨 것")
                elif move.engaged and move.where == "손":
                    self.note(lambda: places.lost(tool, ids), "공구를 쥔 채 멈춘 것")

    def pull(self, places, cfg, tool, scene):
        """꽂이에서 뽑아 건넨다. 자리는 공구마다 정해져 있고, 이름은 사진으로 확인하지 않는다."""
        with closing(stand.VoicePull(cfg)) as move:
            move.tell, move.cancel, move.confirm = self.state.tell, self.cancel, self.confirm
            move.go, move.quiet, move.quick, move.pull = self.go, self.quiet, self.quick, self.tug
            move.home_first = True
            move.setup(scene)
            if board_take.no_window():
                move.web = Web(move.ros.node)
            try:
                with self.using(move):
                    if move.run(tool) is not True:
                        raise Stop("터미널에서 그만뒀습니다.")
            finally:
                if move.gave:                   # 뒤에 멈췄어도 건넨 것은 건넨 것이다
                    self.moved(tool, "꽂이", HAND)
                    self.note(lambda: places.lies(tool, HAND, "give_task", left=EMPTY), "건넨 것")
                elif move.engaged:
                    self.note(lambda: places.lost(tool, []), "공구를 쥔 채 멈춘 것")

    def moved(self, *args):
        if self.state.runs:
            self.state.runs.moved(*args)

    def locked(self, why):
        """공구를 쥐었거나 후크 사이에서 멈췄다. 사람이 풀 때까지 새 명령을 받지 않는다."""
        self.stuck = f"{why} {RESET}"
        log.error(self.stuck)
        self.result("잠김", f"{why} 새 명령을 받지 않아요. 담당자를 불러 주세요.")

    def note(self, write, what):
        """DB에 적는 일은 모두 여기를 지난다. 자리는 매번 사진으로 다시 찾으므로 못 적어도 하던 일은 마친다."""
        if not self.record_db:
            return
        try:
            write()
        except PlaceError as why:
            log.warning(f"{what}을 DB에 적지 못했습니다: {why}")


NOISE = re.compile("쉿|쉬|자|어+|음+|응|네|야|저기|그럼|이제|삐+")      # 마이크가 말 앞에 붙여 적는 소리


def heard(text, recent="", tell=lambda words: None):
    """글 한 줄을 명령으로 바꾼다. 되물어야 하면 Stop. recent는 방금 걸라고 한 공구, tell은 어디에 걸지 알리는 말을 받는다"""
    *before, last = [p for p in (re.sub(r"[\W_]", "", part) for part in re.split(r"[.,!?]", text)) if p] or [""]
    # "쉿! 정리해"처럼 앞에 붙은 감탄사는 버린다. 아는 말만 버려야 "아니, 정리해"나 "망치, 정리해"가 전부 걸기로 바뀌지 않는다
    whole = "".join([p for p in before if not NOISE.fullmatch(p)] + [last])
    asks = "?" if re.search(r"[?？][\W_]*$", text) else ""        # "정리해?"는 묻는 말이다
    if job := side_job(text):
        log.info(f"\"{text}\" → {SIDE[job[0]]}")
        return VoiceCommand(action=job[0], tool=job[1])
    fixed = parse(text, {})                                      # 자를 누르고 놓는 말에는 공구 이름이 필요 없다. DB가 꺼져도 알아듣는다
    if fixed.action in ("hold", "release"):
        log.info(f"\"{text}\" → {fixed.action}")
        return VoiceCommand(action=fixed.action, tool="")
    if rack_words.checking(whole + asks):
        log.info(f"\"{text}\" → 걸이판 보고 오기")
        return VoiceCommand(action="check", tool="")
    desk = whole.replace("바닥", "책상")                         # 공구가 놓인 데를 바닥이라고도 부른다
    if not asks and len(desk) <= 40 and (rack_words._TIDY.fullmatch(desk) or rack_words._CLEAR.fullmatch(desk)):
        log.info(f"\"{text}\" → 책상의 공구 다 걸기")
        return VoiceCommand(action="tidy", tool="")
    try:
        aliases = ToolDB().tool_aliases()
        away = understand(text, aliases, numbers(), recent)
        if away and away[0] == "return":
            return hang_there(text, *away[1:], tell)
        if away and away[0] == "home":
            raise Refused("자리를 정하는 말은 사용자 화면에서 해 주세요.")
        if away and away[0] == "ask":
            raise Stop(away[1])
        said = parse(text, aliases)
    except ToolDBError as e:
        raise Stop(f"Neo4j에서 공구 이름을 읽지 못했습니다. NEO4J_PASSWORD와 DB를 확인하세요. {e}") from e
    if not said.action:
        raise Stop(said.ask or "못 알아들었습니다.")
    log.info(f"\"{text}\" → {said.action}, {NAMES.get(said.tool, said.tool)}")
    return VoiceCommand(action=said.action, tool=said.tool or "")


def numbers():
    """지금 있는 후크의 번호들. DB가 안 되면 파일의 순서로 센다"""
    try:
        return {h["no"] for h in Places().state()["hooks"]}
    except PlaceError:
        return set(range(1, len(Board(SCENE).order) + 1))


def hang_there(text, tool, nos, tell=lambda words: None):
    """번호를 말했으면 걸 후크까지 정해 보낸다. 비었는지는 기록이 아니라 로봇이 찍은 사진으로 본다."""
    board = Board(SCENE)
    if not nos or stores.upright(board, tool):
        why = stores.refusal(board, tool)
        if why:
            raise Refused(why)
        words = stores.words(tool, [], stores.said(text), stores.how(board, tool))
        log.info(f"\"{text}\" → {words}")
        tell(words)
        return VoiceCommand(action="return", tool=tool)
    try:
        places = Places()
        state, board = places.state(), places.board
        why = stores.refusal(board, tool)
        if why:
            raise Refused(why)
        ids = stores.widen(state, board, tool, nos)
        words = stores.words(tool, stores.numbers(state, ids), stores.said(text))
        log.info(f"\"{text}\" → {words}")
        tell(words)
        return VoiceCommand(action="return", tool=tool, hooks=ids)
    except PlaceError as why:
        raise Refused(str(why)) from why


def quick(text):
    value = float(text)
    if not 1.0 <= value <= 2.5:
        raise argparse.ArgumentTypeError("1에서 2.5 사이로 적으세요")
    return value


def typed(task):
    """쉬는 동안 터미널에 친 한 줄을 명령으로 넘긴다. 일하는 동안의 글은 작업이 Enter와 q로 읽는다. 끝내라고 하면 False"""
    if task.job and not task.job.done() or not sys.stdin.isatty() or not select.select([sys.stdin], [], [], 0)[0]:
        return True
    line = sys.stdin.readline()
    if not line or line.strip().lower() in ("q", "ㅂ"):
        return False
    if any("\ud800" <= c <= "\udfff" for c in line):                # 한글을 지우다 깨진 글
        log.warning("글자가 깨졌습니다. 다시 쳐 주세요.")
    elif line.strip():
        task.renew()                                                 # 방금 등록한 공구도 알아듣는다. 여기는 쉬는 동안에만 온다
        try:
            sure = task.draft and answer(line)                   # "등록할까요?"의 대답
            task.put(VoiceCommand(action=sure[0], tool=sure[1]) if sure else heard(line.strip()))
        except Stop as why:
            log.info(str(why))
    return True


def main():
    parser = argparse.ArgumentParser(prog="give_task", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    step_option(parser)
    parser.add_argument("--say", metavar="말", help='이 말 하나만 하고 끝낸다. 예: "망치 줘"')
    parser.add_argument("--tug", type=tool_give.parse_pull, default=tool_give.PULL, help="놓을 때까지 당기는 힘(N)")
    parser.add_argument("--ask", action="store_true", help="움직이기 전에 Enter로 확인받는다. 없으면 알리고 바로 움직인다")
    parser.add_argument("--quick", type=quick, default=QUICK, metavar="배", help="빈 곳을 크게 돌 때의 속도(1~2.5배, 처음 값 2.5). 집기와 걸기는 그대로다")
    parser.add_argument("--record", action="store_true", help="찾은 자리와 옮긴 결과를 Neo4j에 적는다. 없으면 읽기만 한다")
    args = parser.parse_args(remove_ros_args()[1:])
    first = heard(args.say) if args.say else None
    board_take.FRONT = np.inf                                # board_give와 같다. 사람 쪽으로 나가는 한계(y 400)를 끈다. 켜 두면 두 몽키(6, 8번)는 빼서 건넬 길이 없다(계산). 작업 중에는 사람이 떨어져 있어야 한다
    with Context() as context, SingleThreadedExecutor(context=context) as executor:
        node = rclpy.create_node("give_task", context=context)
        task = GiveTask(node, args.step)
        task.record_db, task.quick = args.record, args.quick
        task.state.runs = RunLog("give_task")
        task.tug, task.quiet = args.tug, not (args.ask or args.step)
        executor.add_node(node)
        if HOME_WRIST < 0:
            log.warning(f"새 홈으로 켰습니다: 관절 {list(HOME)}. 처음 움직일 때 손목이 반 바퀴 뒤집힙니다.")
        done = threading.Event()

        def end(*_):
            task.later = None                                    # close()까지 가는 사이에 새 자리로 다시 시작하지 않는다
            done.set()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, end)
        try:
            busy = False
            if "tool_task" in node.get_node_names():
                raise Stop("tool_task가 켜져 있습니다. 끄고 다시 실행하세요.")
            if first:
                task.put(first)
            else:
                log.info("무엇을 할까요? 치고 Enter를 누르세요(예: 정리해, 망치 줘). 끝내기 q")
            while not done.is_set() and not (first and (task.job is None or task.job.done())):
                executor.spin_once(timeout_sec=0.1)
                if first:
                    continue
                busy, was = bool(task.job and not task.job.done()), busy
                if was and not busy:
                    log.info("끝내기 q" if task.stuck else "다음은 무엇을 할까요? (끝내기 q)")
                if not typed(task):
                    break
        finally:
            task.close()
            node.destroy_node()


def cli():
    try:
        main()
    except Stop as why:
        log.error(str(why))
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
