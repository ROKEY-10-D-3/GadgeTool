"""voice_command의 return으로 공구를 건다. Enter 확인은 tool_task를 켠 터미널에서 한다."""
import select
import signal
import sys
import termios
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.logging import get_logger

from gt_control import grip, settings
from gt_control.board_return import Return
from gt_control.robot import Stop
from gt_interfaces.msg import VoiceCommand
from gt_task.places import EMPTY, FULL, NAMES, SCENE, PlaceError, Places

log = get_logger("tool_task")


def hooks(places, tool):
    """(목적지, 이미 걸린 공구들, 확인하지 못한 후크의 설명들). 번호는 바뀔 수 있어 후크는 id로 넘긴다."""
    numbers = places.ready(tool)
    state = places.state()
    ids = state["homes"].get(tool, [])
    by = {h["id"]: h for h in state["hooks"]}
    if not ids or set(numbers) != {by[i]["no"] for i in ids}:
        raise PlaceError("공구 자리나 후크 번호가 바뀌었습니다. 다시 확인해 주세요.")
    hung, unsure = {}, []
    for i, h in by.items():
        if h["state"] == FULL and not h["tools"]:
            raise PlaceError(f"{h['no']}번 후크에 모르는 물건이 있어 부딪히는지 계산할 수 없습니다.")
        if h["state"] not in (FULL, EMPTY):              # 스캔이 확인하지 못하면 예전 기록이 남아 있을 수 있다
            unsure.append(f"{h['no']}번 " + (", ".join(NAMES.get(t["tool"], t["tool"]) for t in h["tools"]) or "비어 있음"))
        if i in ids and (h["tools"] or h["state"] == FULL):
            raise PlaceError("걸 자리에 물건이 있습니다.")
        for t in h["tools"]:
            if t["tool"] != tool:
                hung.setdefault(t["tool"], []).append(i)
    return ids, list(hung.items()), unsure


class VoiceReturn(Return):
    unsure = ()               # 확인하지 못한 후크. 움직이기 전에 사람에게 묻는다
    moving = hanging = False
    engaged = False           # 공구를 쥐었거나 후크 사이에 있다. 이때 실패하면 사람이 풀어 줘야 한다

    def check_stop(self):
        if self.cancel.is_set():
            raise Stop("정지 요청으로 반납을 중단했습니다.")
        if self.ros.node.get_node_names().count("gt_control") > 1:
            raise Stop("다른 gt_control 노드가 켜졌습니다.")

    def show(self, *args):
        self.check_stop()                       # 이동 중이면 watch가 Stop을 받아 로봇을 멈춘다
        return super().show(*args)

    def watch(self, start, *args):
        def go():
            self.moving = True                  # 확인보다 먼저 켜야, 확인한 직후의 취소도 halt가 멈춘다
            self.check_stop()                   # 힘과 위치를 읽는 사이에 취소했으면 출발하지 않는다
            start()
        try:
            return super().watch(go, *args)
        finally:
            self.moving = False

    def halt(self):
        """다른 스레드에서 부른다. 화면이나 로봇 응답을 기다리지 않고 바로 멈춘다.
        이동 명령이 정지보다 늦게 닿을 수 있어 이동이 끝난 것을 볼 때까지 되풀이한다."""
        while self.moving:
            self.robot.halt()
            time.sleep(0.05)

    def connect_gripper(self):
        super().connect_gripper()
        move = self.rg.move

        def go(width, force):
            self.check_stop()                   # 준비를 확인하는 사이에 취소했으면 보내지 않는다
            if width <= self.found.grasp.close_to:
                self.engaged = True             # 답을 못 받아도 쥐었다고 본다
            move(width, force)
        self.rg.move = go

    def fingers(self, width):
        self.check_stop()
        got, gripped = super().fingers(width)
        if width > self.found.grasp.close_to and not self.hanging and got >= width - 5:
            self.engaged = False                # 못 잡아서 다시 벌렸다
        return got, gripped

    def hang_up(self):
        self.hanging = True                     # 놓은 뒤에도 홈포즈로 돌아올 때까지는 후크 사이에 있다
        super().hang_up()
        self.engaged = False

    def ask(self, text, note):
        if self.unsure:
            told, self.unsure = "; ".join(self.unsure), ()
            if self.ask(f"  확인하지 못한 후크가 있습니다({told}). 실제로도 그러면 Enter, 다르면 q: ", "후크를 확인하세요"):
                raise Stop("후크가 기록과 달라 그만뒀습니다. 화면에서 걸린 공구를 먼저 고쳐 주세요.")
        if not sys.stdin.isatty():
            raise Stop("Enter로 확인할 터미널이 없습니다.")
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
        log.info(text)
        while True:
            self.show(note)
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                self.check_stop()
                if not line:                    # EOF를 Enter로 보지 않는다
                    raise Stop("터미널 입력이 끊겼습니다.")
                return line.strip().lower()

    def close(self):
        try:
            if hasattr(self, "rg"):
                self.rg.client.close()
        finally:
            super().close()


class ToolTask:
    def __init__(self, node):
        self.node, self.cancel = node, threading.Event()
        self.pool, self.job, self.move, self.halter, self.stuck = ThreadPoolExecutor(1), None, None, None, ""
        node.create_subscription(VoiceCommand, "voice_command", self.put, 10)

    def put(self, msg):
        action = msg.action
        if action in ("hold", "release"):
            return
        if self.job and not self.job.done():
            if action in ("stop", "cancel"):
                self.cancel.set()
                log.info(f"{action} 명령을 받았습니다.")
                move = self.move                    # 확인하는 사이에 작업이 끝나면 None이 된다
                if move and not self.halter:
                    halter = threading.Thread(target=self.halt, args=(move,), daemon=True)
                    halter.start()
                    self.halter = halter            # 시작한 뒤에 넣어야 작업 쪽에서 기다릴 수 있다
            else:
                log.warning(f"반납 작업 중이라 {action} 명령을 받지 않았습니다.")
        elif action == "deliver":
            log.warning("걸이에서 공구를 빼는 동작이 아직 없어 전달할 수 없습니다.")
        elif action == "return" and self.stuck:
            log.warning(f"명령을 받지 않습니다. {self.stuck}")
        elif action == "return":
            self.cancel.clear()
            self.halter = None
            self.job = self.pool.submit(self.work, msg.tool)

    def halt(self, move):
        try:
            move.halt()
        except Exception as error:              # watch가 다시 멈춘다
            log.error(f"바로 정지하지 못했습니다: {error!r}")

    def drop(self, places, tool, ids):
        """공구를 쥐었거나 후크 사이에서 실패했다. 사람이 풀 때까지 새 명령을 받지 않는다."""
        self.stuck = f"{tool} 걸기가 도중에 멈췄습니다. 공구를 빼고 팔을 홈포즈로 옮긴 뒤 tool_task를 다시 켜세요."
        log.error(self.stuck)
        try:
            places.lost(tool, ids)
        except PlaceError as why:
            log.error(f"{tool} 위치를 모른다고 기록하지 못했습니다: {why}")

    def record(self, places, tool, ids):
        """홈포즈까지 왔으면 그 뒤에 취소했어도 걸린 것이다. 걸린 줄 모르고 같은 후크로 또 가면 부딪힌다."""
        try:
            places.hung(tool, ids, "tool_task")
            log.info(f"{tool} 걸기 완료: {ids}")
        except Exception as why:
            self.stuck = f"{tool} 걸기는 끝났지만 DB에 남기지 못했습니다. 화면에서 걸린 공구를 고친 뒤 tool_task를 다시 켜세요."
            log.error(f"{self.stuck} ({why})")

    def work(self, tool):
        try:
            places = Places()
            ids, hung, unsure = hooks(places, tool)
            with grip.robot_lock():
                if "gt_control" in self.node.get_node_names():
                    raise Stop("다른 gt_control 노드가 로봇을 사용 중입니다.")
                if self.cancel.is_set():
                    raise Stop("시작 전에 취소했습니다.")
                with closing(VoiceReturn(settings.load())) as move:
                    move.cancel, move.unsure = self.cancel, unsure
                    move.setup(tool, ids, SCENE, hung)
                    self.move = move
                    try:
                        move.check_stop()
                        if move.run() is not True:
                            raise Stop("터미널에서 반납을 그만뒀습니다.")
                    finally:
                        self.move = None
                        halter = self.halter
                        if halter:                      # 정지를 보내는 중에 ROS를 닫지 않는다
                            halter.join(3)
                        if move.engaged:
                            self.drop(places, tool, ids)
                    self.record(places, tool, ids)      # 연결을 닫다가 실패해도 남도록 먼저 적는다
        except (PlaceError, Stop, grip.GripError) as why:
            log.warning(f"{tool} 반납 중단: {why}")
        except Exception as error:
            log.error(f"{tool} 반납 오류: {error!r}")

    def close(self):
        self.cancel.set()
        move = self.move
        if move and not self.halter:
            self.halt(move)
        self.pool.shutdown()


def cli():
    # Return의 Ros()가 기본 컨텍스트를 열고 닫는다. 명령을 받는 쪽은 따로 계속 돌린다.
    with Context() as context, SingleThreadedExecutor(context=context) as executor:
        node = rclpy.create_node("tool_task", context=context)
        task = ToolTask(node)
        executor.add_node(node)
        done = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: done.set())
        try:
            log.info("공구 반납 명령을 기다립니다. 단계마다 이 터미널에서 Enter로 확인하세요.")
            while not done.is_set():
                executor.spin_once(timeout_sec=0.1)
        finally:
            task.close()
            node.destroy_node()


if __name__ == "__main__":
    cli()
