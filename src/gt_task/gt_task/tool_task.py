"""voice_command의 return으로 공구를 건다. Enter 확인은 tool_task를 켠 터미널에서 한다."""
import select
import signal
import sys
import termios
import threading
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
from gt_task.places import FULL, SCENE, PlaceError, Places

log = get_logger("tool_task")


def hooks(places, tool):
    """ready의 번호가 아직 같은 자리인지 확인하고, 목적지와 이미 걸린 공구를 모두 id로 넘긴다."""
    numbers = places.ready(tool)
    state = places.state()
    ids = state["homes"].get(tool, [])
    by = {h["id"]: h for h in state["hooks"]}
    if not ids or set(numbers) != {by[i]["no"] for i in ids}:
        raise PlaceError("공구 자리나 후크 번호가 바뀌었습니다. 다시 확인해 주세요.")
    hung = {}
    for i, h in by.items():
        if i in ids and (h["tools"] or h["state"] == FULL):
            raise PlaceError("걸 자리에 물건이 있습니다.")
        for t in h["tools"]:
            if t["tool"] != tool:
                hung.setdefault(t["tool"], []).append(i)
    return ids, list(hung.items())


class VoiceReturn(Return):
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
            self.check_stop()                   # 힘과 위치를 읽는 사이에 취소했으면 출발하지 않는다
            start()
        return super().watch(go, *args)

    def fingers(self, width):
        self.check_stop()
        return super().fingers(width)

    def ask(self, text, note):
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
        self.pool, self.job = ThreadPoolExecutor(1), None
        node.create_subscription(VoiceCommand, "voice_command", self.put, 10)

    def put(self, msg):
        action = msg.action
        if action in ("hold", "release"):
            return
        if self.job and not self.job.done():
            if action in ("stop", "cancel"):
                self.cancel.set()
                log.info(f"{action} 명령을 받았습니다.")
            else:
                log.warning(f"반납 작업 중이라 {action} 명령을 받지 않았습니다.")
        elif action == "deliver":
            log.warning("걸이에서 공구를 빼는 동작이 아직 없어 전달할 수 없습니다.")
        elif action == "return":
            self.cancel.clear()
            self.job = self.pool.submit(self.work, msg.tool)

    def work(self, tool):
        try:
            places = Places()
            ids, hung = hooks(places, tool)
            with grip.robot_lock():
                if "gt_control" in self.node.get_node_names():
                    raise Stop("다른 gt_control 노드가 로봇을 사용 중입니다.")
                if self.cancel.is_set():
                    raise Stop("시작 전에 취소했습니다.")
                with closing(VoiceReturn(settings.load())) as move:
                    move.cancel = self.cancel
                    move.setup(tool, ids, SCENE, hung)
                    move.check_stop()
                    if move.run() is not True:
                        raise Stop("터미널에서 반납을 그만뒀습니다.")
                if self.cancel.is_set():
                    raise Stop("반납이 취소되어 기록하지 않았습니다.")
                try:
                    places.hung(tool, ids, "tool_task")
                except PlaceError as why:
                    log.error(f"{tool} 걸고 돌아왔지만 DB 기록을 확인하지 못했습니다: {why}")
                    return
                log.info(f"{tool} 걸기 완료: {ids}")
        except (PlaceError, Stop, grip.GripError) as why:
            log.warning(f"{tool} 반납 중단: {why}")
        except Exception as error:
            log.error(f"{tool} 반납 오류: {error!r}")

    def close(self):
        self.cancel.set()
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
