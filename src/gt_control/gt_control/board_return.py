#!/usr/bin/env python3
"""
책상에 누운 망치나 렌치를 카메라로 찾아 집고, 걸이판의 후크에 건다. 시나리오 04 제자리 반납. (두산 M0609 + RG2 + D435I)

  ros2 run gt_control board_return check hammer 2 3     찾아서 걸 때까지의 길을 계산해 보여 준다. 로봇은 움직이지 않는다
  ros2 run gt_control board_return run hammer 2 3       집어서 건다. 처음 한 번 Enter를 기다린다
  ros2 run gt_control board_return check wrench 8 --scene layout1     렌치는 구멍을 후크 하나에 끼운다. 1차 배치(docs/scene/layout1)의 8번, 망치(5+6번) 아래
  ros2 run gt_control board_return check wrench 8 --scene layout1 --lowest 4 --clear 1     받침 없이 책상에 누운 렌치(7mm)
  이미 걸려 있는 공구는 --hung wrench 1처럼 모두 적는다. --roi, --web은 tool_pick과 같다

찾기와 집기는 tool_pick, 거는 길은 hang이 계산한다. 번호는 걸이판을 마주 봤을 때 왼쪽부터 센 후크다.
  1. 볼 자리에서 공구를 찾는다. 망치는 넓은 끝을 머리로 보고, 머리 밑면에서 GRIP만큼 떨어진 손잡이를 잡는다.
     렌치는 등록한 지름(hooks.json의 hole)에 가까운 구멍을 찾고, 구멍 가운데에서 grip만큼 떨어진 손잡이를 잡는다.
  2. 집기부터 걸고 돌아오기까지 모두 되는 팔 자세를 고른다. 없으면 집지 않는다.
  3. 똑바로 내려가 잡고 올라온다 → 후크 앞 → 막대를 따라 밀어 넣기 → 내려 걸기 → 벌리고 뒤로 빠지기 → 홈포즈
걸이판 쪽은 카메라 지도 밖이라 계산만 믿고 간다. 실제로 걸렸는지는 알 수 없다.
공구를 든 뒤에는 카메라로 막힘을 보지 않는다(든 공구가 물체로 보인다). 힘(20N)과 손가락 폭은 계속 본다.
"""
import argparse
import os
import select
import signal
import sys
from functools import partial

import numpy as np
from rclpy.logging import get_logger

from gt_control import grip, hang, settings
from gt_control.grasp import grip_height
from gt_control.hang_run import choose, hung_option, read_hung, scene_dir
from gt_control.photo_eyes import NoEyes, ToolEyes
from gt_control.robot import Stop
from gt_control.ruler_hover import start
from gt_control.scene_scan import SPEED, Blocked as Obstacle
from gt_control.space import between
from gt_control.tool_pick import ABOVE, ROI, Blocked, Pick, look_pose, same_tool
from gt_control.tool_shoot import HOME, Web
from gt_vision.grasp import SQUEEZE

log = get_logger("board_return")
GRIP = 55.0                   # 머리 밑면에서 잡을 곳까지. 46보다 가까우면 놓을 때 벌린 손가락이 후크에 닿는다
TALL = 30.0                   # 머리 끝에서 머리 밑면까지. hang.solid의 머리와 같은 값
UP = 10.0                     # 계산보다 이만큼 높게 들어가 놓는다. 모의실험에서 후크가 맵보다 5mm 높아도 걸린 값이다
LINE = 20.0                   # 후크 앞에서 곧게 움직이는 속도(mm/초)
QUIT = ("q", "ㅂ")
OTHER = 8.0                   # 잡은 폭이 등록한 폭과 이보다 다르면 다른 공구다. 망치 손잡이를 16과 22mm로 잰 적이 있다
SURE = 0.5                    # YOLO 점수가 이보다 높아야 그 공구로 본다. docs/tool_model.md의 시험과 같은 값


def step_option(parser):
    parser.add_argument("--step", action="store_true", help="단계마다 Enter로 확인")
    parser.add_argument("--go", action="store_true", help=argparse.SUPPRESS)


class Return(Pick):
    eyes = None               # YOLO. 없으면 구멍 크기만 보고 고른다
    from_head = TALL + GRIP
    up, camera_up, steps, lean, reached = None, True, None, 0.0, False   # up: 사람이 정한 높임값. None이면 공구에 맞춘다

    go, begun = True, False      # go면 처음 한 번만 묻고 이어서 간다. 이동 중 q로 멈추는 것과 검사는 그대로다

    confirm = True
    plan_text = ""
    seen = False              # 걸린 것을 사람이 보고 Enter를 눌렀는지

    def ready_for(self, name, q, prompt=None):
        if not self.begun and self.plan_text:
            prompt = f"  {self.plan_text} Enter = 시작, q = 취소: "
        if not self.confirm or self.go and self.begun:
            log.info(name)
        elif self.ask(prompt or f"  Enter = {name}, q = 여기서 멈춤: ", name) != "":
            if self.held is not None:
                log.warning("공구를 쥔 채 멈췄습니다.")
            return False
        self.begun = True
        if not np.abs(self.robot.posj() - q).max() <= 0.5:
            raise Stop(f"{name}: 기다리는 동안 팔이 움직였습니다.")
        self.check_held()
        self.check_stop()
        return True

    def read_key(self):
        line = sys.stdin.readline()
        if not line or not line.endswith("\n"):
            raise Stop("터미널 입력이 끊겼습니다.")
        return line.strip().lower()

    def check_quit(self):
        if sys.stdin.isatty():
            while select.select([sys.stdin], [], [], 0)[0]:
                if self.read_key() in QUIT:
                    raise Stop("터미널에서 정지를 요청했습니다.")

    def check_stop(self):
        self.check_quit()

    def ask(self, text, note):
        if not self.confirm:
            raise Stop(f"사람의 확인이 필요합니다. {note}")
        if not sys.stdin.isatty():
            raise Stop("Enter로 확인할 터미널이 없습니다.")
        self.check_stop()      # 미리 누른 Enter만 버리고 정지는 놓치지 않는다
        log.info(text)
        while True:
            self.show(note)
            if select.select([sys.stdin], [], [], 0)[0]:
                return self.read_key()

    def watch(self, start, left, limit, note):
        def go():
            self.moving = True
            self.check_stop()  # 힘과 깊이를 읽는 사이에 들어온 정지
            self.send(start)

        def remaining():
            self.check_quit()
            return left()

        try:
            super().watch(go, remaining, limit, note)
        except Obstacle:
            self.check_stop()
            raise
        finally:
            self.moving = False
        self.check_stop()      # 마지막 busy()를 기다리는 동안 들어온 정지

    def send(self, command, *args):
        self.check_quit()
        return command(*args)

    def sending(self, width):
        return {}              # 음성 명령은 실제로 보낸 뒤에만 쥔 것으로 본다

    def empty_hand(self):
        self.rg.check_ready()
        width = self.rg.width()
        if self.held is not None or self.rg.status() & grip.GRIPPED or not 0 <= width <= grip.MAX_WIDTH:
            raise Stop("시작할 때 그리퍼가 비어 있는지 확인하세요.")
        return width

    def connect_gripper(self):
        super().connect_gripper()
        # 요청을 다 만든 뒤, 순응 제어는 내부 busy() 응답까지 받은 뒤에 다시 본다.
        for name, (client, _) in self.robot.clients.items():
            if name in ("motion/move_joint", "motion/move_line", "motion/move_spline_joint", "force/task_compliance_ctrl"):
                client.call_async = partial(self.send, client.call_async)
        move = self.rg.move

        def go(width, force):
            self.check_stop()       # 그리퍼 준비를 확인하는 사이에 정지했으면 보내지 않는다
            changes = self.sending(width)
            self.check_quit()
            try:
                move(width, force)
            finally:
                vars(self).update(changes)   # 전송하고 답을 못 받아도 쥐었다고 본다
        self.rg.move = go

    def setup(self, name, numbers, scene, hung=()):
        self.tool, self.hooks, self.rack, self.others, margin = choose(name, numbers, scene, hung)
        self.kind = name.removesuffix("_small")              # YOLO는 크기를 가리지 않고 wrench로 부른다
        self.high = self.up                                  # 머리는 후크 위로 넘기지만, 구멍은 높이면 아래쪽이 후크 끝에 부딪힌다
        if self.high is None:
            self.high = 0.0 if self.tool["way"] == "hole" else UP
        if self.tool["way"] == "hole":                       # 렌치: 구멍 가운데가 거는 점이다
            self.from_head, self.hole = None, {"size": self.tool["hole"], "grip": self.tool["grip"], "thick": self.tool["thick"]}
        elif self.tool["way"] == "head":                     # 망치: 머리 밑면이 거는 점이다
            self.from_head, self.hole = TALL + GRIP, None
        else:
            raise Stop(f"{name}: 거는 방법({self.tool['way']})을 모릅니다. 망치(head)와 렌치(hole)만 됩니다.")
        log.info(f"{name}: 좌우로 ±{margin:.1f}mm까지 빗나가도 걸립니다.")

    def table_grip(self):
        """등록 치수로 집을 높이를 본다. 얇은 렌치만 바닥 여유를 줄인다."""
        self.clear, self.min_rise = Return.clear, Return.min_rise
        width = self.tool["width"]
        args = self.cfg["table_z"], self.cfg["table_width"], width, max(width - SQUEEZE, 0.0), self.tool["thick"]
        got = grip_height(*args)
        if self.hole and got is None:
            self.clear, self.min_rise = 1.0, 4.0
            got = grip_height(*args, clear=self.clear)
        return got

    def aim(self, dep, q):
        """6번 관절이 덜 도는, 카메라가 아래로 가는 팔 자세부터 찾고, 없으면 위로 가는 것을 찾는다."""
        self.reached = False
        self.regions = self.yolo()
        for self.lean, self.camera_up in [(a, up) for a in hang.leans(self.tool, self.hooks) for up in (False, True)]:
            self.steps = None
            try:
                super().aim(dep, q)
                if self.found.hole:
                    x, y, d = self.found.hole
                    log.info(f"구멍: x {x:.0f}, y {y:.0f}, 지름 {d:.1f}mm (등록 {self.hole['size']:.1f}mm)")
                if self.lean != hang.leans(self.tool, self.hooks)[0]:
                    log.warning(f"기울기를 {self.lean:.0f}도로 낮췄습니다. 더 기울이면 팔이 닿지 않습니다.")
                return
            except Blocked:
                raise
            except Stop as e:
                why = e
                if not self.reached:                         # 공구를 못 찾은 것이라 기울기를 바꿔도 같다
                    break
        raise why

    def yolo(self):
        """지금 사진에서 YOLO가 거는 공구라고 본 윤곽들. 구멍에 거는 공구에만 쓴다. YOLO가 없으면 None"""
        if not self.hole or self.eyes is None or self.bgr is None:
            return None
        try:
            seen = self.eyes.see(self.bgr)
        except NoEyes as e:
            log.warning(f"{e}. 이제 구멍 크기만 보고 고릅니다.")
            self.eyes.close()
            self.eyes = None
            return None
        log.info("YOLO: " + (", ".join(f"{name} {conf:.2f}" for name, conf, _ in seen) or "아무것도 못 찾음"))
        mine = [p for name, conf, p in seen if name == self.kind and conf >= SURE and len(p) >= 3]
        if not mine:
            raise Stop(f"YOLO가 {self.kind}를 찾지 못했습니다. 공구가 상자 안에 다 보이게 놓아 주세요.")
        return mine

    def fits(self, above, down):
        """이 팔 자세로 집은 공구를 걸고 홈포즈까지 돌아올 수 있는지"""
        self.reached = True
        g, table = self.found.grasp, self.table
        way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
        tool = {**self.tool, "width": g.width}
        if self.found.hole:                                  # 렌치: 구멍 가운데
            under = np.array(self.found.hole[:2])
        else:                                                # 망치: 머리 끝에서 TALL 들어간 머리 밑면
            under = np.array(g.point) + way * (g.ratio * g.length - TALL)
        mid = self.found.floor + (self.found.top - tool["thick"] / 2 if self.found.hole else tool["thick"] / 2)   # 렌치는 받침에 얹혀 있을 수 있어 윗면에서 잰다
        return self.can_hang(above, down, [*under, mid], tool)

    def can_hang(self, above, down, spot, tool):
        table = self.table
        held, camera_up, _ = hang.carry(down, spot, tool)
        if camera_up != self.camera_up:
            return False
        real = dict(held)
        held["grip"] -= self.high                              # 머리가 실제보다 낮다고 보고 그만큼 높이 든다
        steps, how = hang.plan(held, self.hooks, self.rack, table, now=above, flips=(camera_up,), others=self.others, lean=self.lean)
        if steps is None:
            log.info(f"이 자세로는 걸 수 없습니다: {how}")
            return False
        if not self.roomy(real, steps, above, camera_up):
            log.info("이 자세로는 높여 든 공구가 옮기는 길에 닿습니다.")
            return False
        back, wide = between(steps[-1].q, HOME), tool["width"] + hang.OPEN
        hung = [*self.others, hang.hung(held, self.hooks, self.rack)]
        if any(hang.cramped(p, wide, self.rack, table, hang.rods(self.rack), hung) for p in back):
            log.info("이 자세로는 걸고 돌아올 때 여유가 없습니다.")
            return False
        self.steps, self.back, self.wide, self.down = steps, back, wide, down
        log.info(f"걸기: {how}")
        return True

    def roomy(self, tool, steps, above, flip):
        """계획은 머리가 up만큼 낮다고 보고 세웠다. 실제 공구의 자리로도 걸이판, 후크, 책상에서 떨어져 있는지 본다."""
        P, r = hang.solid(tool)
        low = min(hang.TOOL_CLOSE, hang.low_start(above, tool, flip, self.table))
        every, rest = hang.rods(self.rack), hang.rods(self.rack, [h[0] for h in self.hooks])
        for s in steps:
            T = hang.held(s.q, tool, flip)
            if s.name == "후크 앞으로":
                if min(hang.tool_gap(T, tool, self.rack, every, self.others)) < hang.TOOL_CLOSE or (P @ T[2, :3] + T[2, 3]).min() - r - self.table < low:
                    return False
            elif s.name != "놓고 빠지기":
                board, side = hang.tool_gap(T, tool, self.rack, rest, self.others)
                if board < hang.SPARE - 0.5 or side < hang.BESIDE:
                    return False
        return True

    def left(self, goal):
        def far():
            self.check_held()
            return float(np.abs(self.robot.posj() - goal).max()) * 5, 0.0
        return far

    def joint_to(self, goal, note):
        turn = float(np.abs(self.robot.posj() - goal).max())
        self.watch(lambda: self.robot.start_joint(goal, SPEED), self.left(goal), turn / SPEED * 2 + 8, note)

    def follow(self, path, note):
        """계산한 관절각을 차례로 지난다."""
        path = np.array(path)
        if np.abs(self.robot.posj() - path[0]).max() > 0.5:
            raise Stop(f"{note}: 출발할 자리가 계산과 다릅니다.")
        hand = np.array([hang.forward(p)[-1][:3, 3] for p in path])
        seconds = max(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum() / LINE, np.abs(np.diff(path, axis=0)).sum(0).max() / SPEED) + 1.0
        self.watch(lambda: self.robot.start_spline(path[1:], seconds), self.left(path[-1]), seconds * 2 + 8, note)

    def part(self, *names):
        return [s.q for s in self.steps if s.name in names]

    def step(self, name, q):
        if not self.ready_for(name, q):
            raise Stop(f"{name} 전에 멈췄습니다.")

    def pick_up(self):
        """집어서 들어 올린다. 못 잡았으면 벌리고 올라온 뒤 Stop."""
        self.travel(self.path, "이동: 공구 위로")
        self.step("손가락 벌리기", self.path[-1])
        self.empty_hand()
        open_to = self.found.grasp.open_to
        width, got = self.fingers(open_to)
        if got or not abs(width - open_to) <= 5:
            raise Stop(f"손가락이 {open_to:.0f}mm로 벌어지지 않았습니다(지금 {width:.0f}mm).")
        self.step("내려가기", self.path[-1])
        self.line(self.z, "이동: 내려가기")
        self.step("잡기", self.down)
        width, gripped = self.fingers(self.found.grasp.close_to)
        if not self.caught(width, gripped):
            self.let_go(open_to)
            raise Stop(f"잡지 못했습니다(오므린 폭 {width:.1f}mm). 다시 실행하세요.")
        if abs(width - self.tool["width"]) > OTHER:
            self.let_go(open_to)
            raise Stop(f"잡은 폭이 {width:.1f}mm라 {self.tool['width']:.0f}mm인 공구가 아닙니다. 놓고 올라왔습니다.")
        log.info(f"잡았습니다: 폭 {width:.1f}mm")
        self.held = width
        self.step("들어 올리기", self.down)
        self.line(self.z + ABOVE, "이동: 들어 올리기")

    def let_go(self, open_to):
        """벌리고 올라온다. 다 벌어지지 않았으면 공구를 문 채 들지 않게 그 자리에 멈춘다."""
        width, got = self.fingers(open_to)
        if got or not abs(width - open_to) <= 5:
            raise Stop(f"손가락이 다 벌어지지 않아 그 자리에 멈췄습니다(지금 {width:.0f}mm).")
        self.line(self.z + ABOVE, "이동: 올라가기")

    def hang_up(self):
        front = self.part("후크 앞으로")
        if np.abs(self.robot.posj() - front[0]).max() > 0.5:
            raise Stop("들어 올린 자세가 계산과 다릅니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
        turn = np.abs(front[-1] - front[0])
        log.info(f"다음은 후크 앞으로 갑니다. 가장 많이 도는 관절은 J{int(turn.argmax()) + 1} {turn.max():.0f}도입니다. 길에 사람과 물건이 없는지 보세요.")
        if not self.ready_for("후크 앞으로", front[0]):
            raise Stop("공구를 든 채 멈췄습니다. 손으로 받은 뒤 gripopen으로 여세요.")
        self.joint_to(front[-1], "이동: 후크 앞으로")
        look = ("후크의 꺾인 끝이 구멍 한가운데를 향하는지 보세요." if self.hole else "머리 밑면이 두 후크보다 높고, 손잡이가 후크 사이에 있는지 보세요.")
        if not self.ready_for("걸기", front[-1], f"  {look} 맞으면 Enter = 걸기, q = 멈춤: "):
            raise Stop("걸지 않고 멈췄습니다. 공구를 든 채입니다. 낮으면 --up을 늘리고, 높으면 줄여 다시 하세요.")
        last = front[-1:]
        for name, note in (("밀어 넣기", "이동: 막대를 따라 밀어 넣기"), ("내려 걸기", "이동: 내려 걸기"), ("놓고 빠지기", "이동: 뒤로 빠지기")):
            path = last + self.part(name)
            if name == "내려 걸기":
                self.step(name, last[0])
            self.follow(path, note)
            last = path[-1:]
            if name == "내려 걸기":
                self.step("손가락 벌리기", last[0])
                self.held = None   # 벌리기 시작하면 폭을 읽기 전까지는 쥐고 있는지 모른다
                width, got = self.fingers(self.wide)
                if got or not (0 <= width <= grip.MAX_WIDTH and abs(width - self.wide) <= 5):
                    raise Stop(f"손가락이 다 벌어지지 않았습니다(지금 {width:.0f}mm). 공구를 문 채 빠지지 않게 멈췄습니다.")
                log.warning(f"손가락을 벌렸습니다(폭 {width:.1f}mm). 후크에 걸렸는지는 확인하지 못했습니다.")
                if not self.ready_for("뒤로 빠지기", last[0], "  공구가 걸렸는지 보세요. Enter = 뒤로 빠지기, q = 멈춤: "):
                    raise Stop("후크 앞에서 멈췄습니다. 직접교시로 빼 주세요.")
                self.seen = self.confirm and not self.go
        self.step("홈포즈로", self.back[0])
        self.joint_to(self.back[-1], "이동: 홈포즈로")

    def search(self, dep, q):
        """다시 찍어 같은 공구인지 보고 새 지도로 길을 다시 검사한다."""
        while True:
            self.aim(dep, q)
            named = not self.hole or self.eyes is not None
            if not self.go and self.confirm or not named:   # 구멍 크기만으로는 비슷한 공구를 못 가린다
                said = "  파란 막대가 잡을 곳, 빨간 화살표가 머리 쪽입니다. Enter = 맞음, r = 다시 찾기, q = 끝내기: "
                answer = self.ask(said, "잡을 곳을 보세요")
                if answer == "r":
                    self.show_roi(self.roi)
                    _, dep, q = self.look("공구 찾는 중")
                    continue
                if answer:
                    return False
            if not self.go and not self.ready_for("공구 위로", q):
                return False
            before = self.found
            _, dep, q = self.look("그대로인지 확인하는 중")
            self.aim(dep, q)
            if named and self.hole and self.eyes is None:
                continue   # 다시 찍는 사이 YOLO가 꺼졌으면 사람에게 묻는다
            if not same_tool(before, self.found):
                raise Stop("찾은 뒤에 공구가 움직였습니다.")
            return True

    def check(self):
        self.connect_gripper()
        self.begin()
        self.bgr = self.shots[0][0]
        found = self.search(*self.shots[0][1:])
        log.info("확인만 했습니다. 로봇은 움직이지 않았습니다." if found else "걸 수 있는지 확인하지 않고 끝냈습니다.")

    def run(self):
        """걸고 홈포즈까지 돌아왔을 때만 True. 사람이 그만두면 False, 이상이 있으면 Stop."""
        self.connect_gripper()
        self.empty_hand()
        back = self.begin()
        if not self.ready_for("둘레를 비우고 홈포즈로", back[0]):
            return False
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        if not self.ready_for("볼 자리로", HOME):
            return False
        self.back_to(look_pose(), "이동: 볼 자리로")
        _, dep, q = self.look("공구 찾는 중")
        if not self.search(dep, q):
            return False
        self.pick_up()
        self.hang_up()
        log.info("다 끝났습니다. 홈포즈에 있습니다.")
        return True


def main():
    parser = argparse.ArgumentParser(prog="board_return", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="+", type=int)
    hung_option(parser)
    step_option(parser)
    parser.add_argument("--up", type=float, help=f"계산보다 높게 들어가는 거리(mm). 기본은 망치 {UP:.0f}, 렌치 0")
    parser.add_argument("--lowest", type=float, default=Pick.min_rise, help=f"책상에서 이만큼(mm) 솟은 것을 공구로 본다. 기본 {Pick.min_rise:.0f}. 받침 없이 렌치(7mm)를 찾으려면 4")
    parser.add_argument("--clear", type=float, default=Pick.clear, help=f"공구를 놓쳤을 때 손끝과 책상 사이(mm). 기본 {Pick.clear:.0f}")
    parser.add_argument("--scene", default=scene_dir(), type=scene_dir, help="scene.json과 hooks.json이 있는 폴더, 또는 layout1처럼 docs/scene 안의 배치 이름")
    parser.add_argument("--roi", type=lambda s: tuple(int(v) for v in s.split(",")), default=None)
    parser.add_argument("--web", action="store_true")
    a = parser.parse_args()
    if a.up is not None and not 0 <= a.up <= 15 or not 0.5 <= a.clear <= 10 or not 3 <= a.lowest <= Pick.min_rise:
        parser.error(f"--up은 0~15, --clear는 0.5~10, --lowest는 3~{Pick.min_rise:.0f}입니다")
    roi = a.roi or ROI
    if len(roi) != 4 or min(roi) < 0 or roi[2] < 50 or roi[3] < 50 or roi[0] + roi[2] > 1280 or roi[1] + roi[3] > 720:
        parser.error("--roi는 1280x720 화면 안의 x,y,너비,높이입니다")
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    p = Return(settings.load())
    p.go = not a.step
    p.roi, p.widen = roi, a.roi is None
    p.up, p.clear, p.min_rise = a.up, a.clear, a.lowest
    try:
        p.setup(a.tool, a.hooks, a.scene, read_hung(parser, a))
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web(p.ros.node)
        if p.hole:
            try:
                p.eyes = ToolEyes()
            except NoEyes as e:
                log.warning(f"YOLO 없이 합니다({e}). 구멍 크기만 보고 고릅니다.")
        p.check() if a.what == "check" else p.run()
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        if p.eyes:
            p.eyes.close()
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
