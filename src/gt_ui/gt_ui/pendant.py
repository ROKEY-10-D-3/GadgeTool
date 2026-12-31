"""누르는 동안만 움직이게 한다. 손을 떼거나, 화면의 신호가 끊기거나, 누가 멈춤을 누르면 정지를 보낸다."""
import threading
import time

from gt_control.common.robot import STATE_NAMES

from gt_ui.moves import Refused, joint_goal, joint_path, line_goal, speeds

SILENCE = 0.4                  # 누르고 있다는 신호가 이만큼(초) 없으면 멈춘다. 화면은 0.1초마다 보낸다
SETTLE = 0.5                   # 움직이기 시작했는지 보기 전에 기다리는 시간(초)


class Pendant:
    def __init__(self, robot, points, table, say=lambda level, text: None, clock=time.monotonic):
        self.robot, self.points, self.table, self.say, self.clock = robot, points, table, say, clock
        self.lock = threading.Lock()
        self.owner, self.label, self.hold = None, "", False
        self.beat_at = self.start_at = 0.0
        self.stops = 0                                       # 멈춤을 누른 횟수. 시작 명령과 엇갈렸는지 본다

    # 움직이기 -----------------------------------------------------------------
    def start(self, owner, order):
        """order: kind(joint, base, tool, point), axis, way, step, name, speed"""
        if not self.lock.acquire(blocking=False):
            raise Refused("앞의 명령을 처리하고 있습니다.")
        try:
            if self.owner is not None:
                raise Refused("다른 버튼으로 움직이는 중입니다.")
            stops = self.stops
            now = self.robot.read()
            self.check(now)
            go, label = self.plan(order, now)
            self.robot.prepare()
            if stops != self.stops:
                raise Refused("멈춤을 눌러 움직이지 않았습니다.")
            self.owner, self.label, self.hold = owner, label, order.get("step") is None
            try:
                go()
            except Exception:
                self.halt("명령이 실패해 정지를 보냈습니다.")
                raise
            self.beat_at = self.start_at = self.clock()
            if stops != self.stops:                          # 시작하는 사이에 누른 멈춤이 먼저 닿았을 수 있다
                self.owner = None
                self.robot.stop()
                raise Refused("멈춤을 눌러 멈췄습니다.")
            self.say("info", f"움직임: {label}")
        finally:
            self.lock.release()

    def check(self, now):
        if now["state"] != 1:
            raise Refused(f"로봇 상태가 '{STATE_NAMES.get(now['state'], now['state'])}'이라 움직일 수 없습니다.")
        if self.robot.busy():
            raise Refused("로봇이 이미 움직이는 중입니다.")
        other = self.robot.other_program()
        if other:
            raise Refused(f"다른 프로그램({other})이 로봇을 쓰고 있습니다. 그 프로그램을 끝낸 뒤 움직이세요.")

    def plan(self, order, now):
        line, joint, turn = speeds(order.get("speed", 20))
        kind = order.get("kind")
        if kind == "point":
            point = self.points.get(order.get("name"))
            goal, whole = joint_path(now["posj"], point["posj"], self.table)
            if not whole:
                raise Refused("가는 길에 책상에 닿을 수 있습니다. 팔을 올린 뒤 다시 누르세요.")
            return lambda: self.robot.start_joint(goal, joint), f"저장한 위치 '{point['name']}'로"
        axis, way, step = order.get("axis"), order.get("way"), order.get("step")
        if type(axis) is not int or not 0 <= axis < 6 or way not in (1, -1):
            raise Refused("잘못된 움직임입니다.")
        sign = "+" if way > 0 else "-"
        if kind == "joint":
            goal = joint_goal(now["posj"], axis, way, step, self.table)
            return lambda: self.robot.start_joint(goal, joint), f"J{axis + 1} {sign}"
        if kind in ("base", "tool"):
            goal = line_goal(now["posx"], now["posj"], kind, axis, way, step, self.table)
            name = ("X", "Y", "Z", "RX", "RY", "RZ")[axis]
            return (lambda: self.robot.start_line(goal, line, turn),
                    f"{'로봇' if kind == 'base' else '손끝'} 기준 {name} {sign}")
        raise Refused("잘못된 움직임입니다.")

    # 멈추기 -------------------------------------------------------------------
    def beat(self, owner):
        if owner == self.owner:
            self.beat_at = self.clock()

    def release(self, owner):
        """버튼에서 손을 뗐다. 조금씩 움직이기는 끝까지 간다."""
        if owner == self.owner and self.hold:
            self.halt()

    def leave(self, owner):
        """화면이 닫혔거나 연결이 끊겼다."""
        if owner == self.owner:
            self.halt("화면 연결이 끊겨 멈췄습니다.")

    def halt(self, why=""):
        """누가 움직이게 했든 멈춘다. 정지가 로봇에 전달되었는지 돌려준다."""
        self.stops += 1
        self.owner = None
        done = self.robot.stop()
        if not done:
            self.say("error", "정지 명령이 로봇에 전달되지 않았습니다. 비상정지 버튼을 누르세요.")
        elif why:
            self.say("warn", why)
        return done

    def watch(self):
        """짧은 간격으로 부른다. 신호가 끊겼으면 멈춘다. 로봇에 묻지 않으므로 늦어지지 않는다."""
        if self.owner is not None and self.hold and not self.lock.locked() \
                and self.clock() - self.beat_at > SILENCE:
            self.halt("화면의 신호가 끊겨 멈췄습니다.")

    def settle(self):
        """목표에 닿아 스스로 멈췄으면 다음 명령을 받게 한다."""
        owner = self.owner
        if owner is None or self.lock.locked() or self.clock() - self.start_at < SETTLE:
            return
        started = self.start_at
        if not self.robot.busy() and self.owner == owner and self.start_at == started:
            self.owner = None

    @property
    def moving(self):
        return self.label if self.owner is not None else ""
