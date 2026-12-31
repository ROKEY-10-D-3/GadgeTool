#!/usr/bin/env python3
"""
책상에 누운 망치나 렌치를 카메라로 찾아 집고, 걸이판의 후크에 건다. 시나리오 04 제자리 반납. (두산 M0609 + RG2 + D435I)

  ros2 run gt_control board_return check hammer 2 3     찾아서 걸 때까지의 길을 계산해 보여 준다. 로봇은 움직이지 않는다
  ros2 run gt_control board_return run hammer 2 3       집어서 건다. 3초 알리고 바로 홈포즈부터 간다
  ros2 run gt_control board_return check wrench 8 --scene layout1     렌치는 구멍을 후크 하나에 끼운다. 1차 배치(docs/scene/layout1)의 8번, 망치(5+6번) 아래
  ros2 run gt_control board_return check wrench 8 --scene layout1 --lowest 4     받침 없이 책상에 누운 렌치(7mm)
  ros2 run gt_control board_return run monkey_wrench 8 --scene layout1 --hung hammer 5 6     몽키(PLAY TOOL)의 물방울 구멍. 전에 맞춘 자리(hooks.json의 nudge)에 묻지 않고 바로 끼운다
  맨 끝에 --tune을 붙이면 후크 앞에서 두 번 멈춰 1mm씩 맞춘다. 다른 후크에 처음 걸 때 쓴다. 맞춘 자리가 없는 물방울 구멍 공구는 늘 이렇게 한다
  ros2 run gt_control board_return check long_nose 8 --hung hammer 5 6     롱노즈는 한쪽 손잡이를 잡고, 벌어진 손잡이 사이를 후크에 얹는다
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
import json
import os
import select
import signal
import sys
import time
from functools import partial

import numpy as np
from rclpy.logging import get_logger

from gt_control.common import grip, settings
from gt_control.rack import hang
from gt_control.common.auto_calib import joints_for
from gt_control.common.grasp import grip_height
from gt_control.rack.hang_run import choose, hung_option, read_hung, scene_dir
from gt_control.common.photo_eyes import NoEyes, ToolEyes
from gt_control.common.posture import candidates, follow, problem
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.scene_scan import QUICK, SPEED, Blocked as Obstacle, pace
from gt_control.common.space import between
from gt_control.pick.tool_hole import find_drop
from gt_control.pick.tool_pick import ABOVE, EMPTY, LOWEST, ROI, WHOLE, Blocked, Dropped, Pick, look_pose, low_look, same_tool
from gt_control.pick.tool_ring import RISE, find_blue
from gt_control.common.tool_shoot import HOME, TCP_LENGTH, TIP, Web
from gt_vision.grasp import SQUEEZE
from gt_voice import tool_repo, tools

log = get_logger("board_return")
GRIP = 55.0                   # 머리 밑면에서 잡을 곳까지. 46보다 가까우면 놓을 때 벌린 손가락이 후크에 닿는다
TALL = 30.0                   # 머리 끝에서 머리 밑면까지. hang.solid의 머리와 같은 값
UP = 10.0                     # 계산보다 이만큼 높게 들어가 놓는다. 모의실험에서 후크가 맵보다 5mm 높아도 걸린 값이다
LINE = 20.0                   # 후크 앞에서 곧게 움직이는 속도(mm/초)
SLOW = 8.0                    # 물방울 구멍을 맞추고 끼울 때의 속도(mm/초)
NEAR = 3.0                    # 물방울 구멍은 후크 끝에서 적어도 이만큼(mm) 앞에서 한 번 더 멈춘다
NEAR_LOOK = (380.0, 450.0)    # 구멍을 다시 볼 때 카메라에서 공구 윗면까지(mm). 깊이는 28cm보다 가까우면 비어 나온다
TIGHT = "drop", "ring"        # 구멍이 작아 사람이 후크마다 한 번 맞춰야 하는 공구(검은 몽키, 파란 몽키)
FAR = 5.0                     # 사람이 처음 자리(hooks.json의 nudge)에서 옮길 수 있는 거리(mm). 이보다 크면 찾기나 후크 자리가 틀린 것이다
NUDGE = {"8": (0, 1), "2": (0, -1), "4": (-1, 0), "6": (1, 0)}      # 1mm씩: (오른쪽, 위)
QUIT = ("q", "ㅂ")
OTHER = 8.0                   # 잡은 폭이 등록한 폭과 이보다 다르면 다른 공구다. 망치 손잡이를 16과 22mm로 잰 적이 있다
SURE = 0.5                    # YOLO 점수가 이보다 높아야 그 공구로 본다. docs/tool_model.md의 시험과 같은 값


def step_option(parser):
    parser.add_argument("--step", action="store_true", help="단계마다 Enter로 확인")
    parser.add_argument("--go", action="store_true", help=argparse.SUPPRESS)


class Return(Pick):
    chosen = *Pick.chosen, "steps", "back", "wide", "down", "after"
    tool, nonstop = {}, False
    watch_path = False        # 가는 길 카메라 감시를 끈다. 길은 늘 비워 둔다(12-30 사용자 결정). 팔이 크게 돌 때 헛멈춤이 있었다. 힘 감시(20N)는 그대로다
    tuning = False            # 물방울 구멍을 후크 앞에서 1mm씩 맞출지. --tune이나 --step
    close_look = False        # 집기 전에, 집을 손 방향 그대로 공구 바로 위에서 다시 찍어 구멍을 잰다
    fitted = None             # 이번에 맞춰 끼운 거리 [오른쪽, 위](mm)
    closer = False            # 지금 사진이 그 가까운 사진인지
    worked = None             # 바로 앞에서 길이 나온 (기울기, 카메라 방향, 후크)
    eyes = None               # YOLO. 없으면 구멍 크기만 보고 고른다
    from_head = TALL + GRIP
    up, camera_up, steps, lean, reached = None, True, None, 0.0, False   # up: 사람이 정한 높임값. None이면 공구에 맞춘다

    go, begun = True, False      # go면 처음 한 번만 묻고 이어서 간다. 이동 중 q로 멈추는 것과 검사는 그대로다

    confirm = True
    plan_text = ""
    seen = False              # 걸린 것을 사람이 보고 Enter를 눌렀는지
    rests = (HOME,)           # 걸고 나서 갈 자리들. 앞의 것부터 길을 본다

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
        line = line.strip().lower()
        return "q" if any(k in line for k in QUIT) else line      # 한글을 지우다 깨진 글자가 섞여도 멈춤으로 본다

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
        self.tool, self.hooks, self.rack, self.others, self.margin = choose(name, numbers, scene, hung)
        self.kind = name.removesuffix("_small")              # YOLO는 크기를 가리지 않고 wrench로 부른다
        self.high = self.up                                  # 머리는 후크 위로 넘기지만, 구멍은 높이면 아래쪽이 후크 끝에 부딪힌다
        if self.high is None:
            self.high = UP if self.tool["way"] == "head" else 0.0
        self.pliers = self.tool["way"] == "fork"
        if self.tool["way"] == "hole":                       # 렌치: 구멍 가운데가 거는 점이다
            self.from_head, self.hole = None, {"size": self.tool["hole"], "grip": self.tool["grip"], "thick": self.tool["thick"]}
        elif self.tool["way"] == "head":                     # 망치: 머리 밑면이 거는 점이다
            self.from_head, self.hole = TALL + GRIP, None
        elif self.tool["way"] == "fork":                     # 롱노즈: 두 손잡이가 갈라진 곳이 거는 점이다
            self.from_head, self.hole = None, None
        else:
            raise Stop(f"{name}: 거는 방법({self.tool['way']})을 모릅니다. 망치(head), 렌치(hole), 롱노즈(fork)만 됩니다.")
        if self.tool.get("nudge_hook", self.hooks[0][0]) != self.hooks[0][0]:
            self.tool = {k: v for k, v in self.tool.items() if k != "nudge"}      # 맞춘 자리는 그 후크에서만 쓴다
        self.nonstop = "nudge" in self.tool and not self.tuning
        log.info(f"{name}: 좌우로 ±{self.margin:.1f}mm까지 빗나가도 걸립니다.")

    def table_grip(self):
        """등록 치수로 집을 높이를 본다. 7mm 렌치처럼 얇은 공구는 덜 솟은 것도 공구로 본다."""
        width, thick = self.tool["width"], self.tool["thick"]
        self.clear, self.min_rise = self.tool.get("clear", Return.clear), 4.0 if self.hole and thick <= LOWEST else Return.min_rise
        return grip_height(self.cfg["table_z"], self.cfg["table_width"], width, max(width - SQUEEZE, 0.0), thick, clear=self.clear)

    def aim(self, dep, q):
        """집으러 가기부터 걸고 돌아오기까지 되는 길을 찾는다. 걸었을 때 카메라가 위로 가는 길부터 찾고, 훨씬 덜 도는 길이 있으면 바꾼다(easiest).
        12-30에는 사용자 요청으로 위로 가는 길이 있으면 늘 그것을 썼다(dbd7497). 12-31에 손목이 불필요하게 많이 돈다고 해서 견주게 했다.
        팔을 뒤로 넘기는 자세는 크게 돌므로, 기울기를 낮추거나 카메라를 아래로 해도 안 될 때만 쓴다."""
        self.reached = self.skipped = False
        self.regions = self.yolo()
        tries = [(a, up, front) for front in (True, False) for up in (True, False) for a in hang.leans(self.tool, self.hooks)]
        tries.sort(key=lambda t: (*t, self.numbers_now()) != self.worked)      # 다시 찍어 확인할 때는 됐던 것부터 본다
        for self.lean, self.camera_up, self.front_only in tries:
            self.steps = None
            try:
                super().aim(dep, q)
                if self.found.hole:
                    x, y, d = self.found.hole
                    log.info(f"구멍: x {x:.0f}, y {y:.0f}, 지름 {d:.1f}mm (등록 {self.hole['size']:.1f}mm)")
                if self.found.seat:
                    log.info(f"후크가 지날 손잡이 사이: {self.found.seat.gap:.0f}mm")
                if not self.looking():
                    self.easiest(q)
                if self.lean != hang.leans(self.tool, self.hooks)[0]:
                    log.warning(f"기울기를 {self.lean:.0f}도로 낮췄습니다. 더 기울이면 팔이 닿지 않습니다.")
                self.worked = self.lean, self.camera_up, self.front_only, self.numbers_now()
                return
            except Blocked:
                raise
            except Stop as e:
                why = e
                if not (self.reached or self.skipped):                         # 공구를 못 찾은 것이라 기울기를 바꿔도 같다
                    break
        raise why

    def easiest(self, q):
        """찾은 길보다 관절이 뚜렷하게 덜 도는 길이 있으면 바꾼다. 집는 자세마다 카메라가 위인 것과 아래인 것을 모두 본다.
        검사는 처음 길을 찾을 때와 같다: 걸기(fits)와 집으러 가는 길(open_way)이 모두 되어야 한다."""
        names = "path", "steps", "back", "wide", "down", "after", "lean", "camera_up"
        turned = lambda: hang.turned([*self.path, *(s.q for s in self.steps), *self.back])
        first = turned()
        old = {k: getattr(self, k) for k in names}
        best, kept = first, old
        g, angles = self.found.grasp, hang.leans(self.tool, self.hooks)
        ways = candidates(*g.point, g.close_deg, self.table, q, (0,), self.z - TIP - self.table, ABOVE)
        for _, name, above, down, why in ways:
            path = between(q, above)
            if why or self.front_only and "어깨 뒤" in name or hang.turned(path) >= best or not self.open_way(path):
                continue
            for self.camera_up in (True, False):
                for self.lean in angles[:angles.index(old["lean"]) + 1]:      # 덜 돌려고 기울기를 더 낮추지는 않는다
                    try:
                        if not self.fits(above, down):
                            continue
                    except Stop:
                        continue
                    self.path = path
                    if turned() < best:
                        best, kept = turned(), {k: getattr(self, k) for k in names}
                    break
        if not hang.easier(best, first):
            kept = old
        for k, v in kept.items():
            setattr(self, k, v)
        if kept is not old:
            log.info(f"관절이 덜 도는 길로 바꿨습니다: 합계 {first:.0f}도 → {best:.0f}도, 카메라 {'위' if old['camera_up'] else '아래'} → {'위' if self.camera_up else '아래'}")

    def looking(self):
        """카메라가 위여야 하는 때. 후크 앞에서 화면을 보며 맞추거나(아래면 후크가 화면 밖이다), 전에 맞춘 거리(nudge)를 쓸 때다.
        nudge에는 카메라와 손 사이의 오차가 들어 있어, 손을 반 바퀴 돌리면 어긋나는 쪽이 반대가 된다."""
        return self.tool.get("shape") in TIGHT or not self.go

    def numbers_now(self):
        return tuple(h[0] for h in self.hooks)

    def align(self, text, note):
        """후크 앞에서 맞출지 묻는다. nonstop이면 묻지 않고 그대로 간다."""
        if self.nonstop:
            log.info(f"{note}: 전에 맞춘 자리입니다. 묻지 않고 이어 갑니다.")
            return ""
        return self.ask(text, note)

    def find(self, dep, q):
        if self.tool.get("shape") not in TIGHT:
            found = super().find(dep, q)                     # 카메라가 폭을 넓게 재도 등록한 폭보다 확실히 더 오므린다
            tight = max(self.tool["width"] - SQUEEZE, 0.0)
            return found._replace(grasp=found.grasp._replace(close_to=min(found.grasp.close_to, tight)))
        if self.regions is None:                             # 물방울 구멍과 고리는 YOLO 윤곽에서만 찾는다
            raise Stop(f"{self.kind}는 YOLO가 있어야 찾습니다. yolo-detection 컨테이너가 켜져 있는지 보세요.")
        seek = find_blue if self.tool["shape"] == "ring" else find_drop
        roi = WHOLE if self.widen else self.roi              # YOLO가 자리를 알려 주므로, 사람이 상자를 정하지 않았으면 화면 전체를 본다
        return seek(self.regions, self.bgr, dep, self.K, self.camera(q), self.table, roi, self.tool)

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
        g = self.found.grasp
        if self.found.seat:
            return self.fits_fork(above, down)
        way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
        tool = {**self.tool, "width": g.width}
        if self.found.hole:                                  # 렌치: 구멍 가운데
            under = np.array(self.found.hole[:2])
        else:                                                # 망치: 머리 끝에서 TALL 들어간 머리 밑면
            under = np.array(g.point) + way * (g.ratio * g.length - TALL)
        top = RISE if tool.get("shape") == "ring" else self.found.top      # 파란 몽키는 잡는 목이 아니라 고리의 높이다
        mid = self.found.floor + (top - tool["thick"] / 2 if self.found.hole else tool["thick"] / 2)   # 렌치는 받침에 얹혀 있을 수 있어 윗면에서 잰다
        return self.can_hang(above, down, [*under, mid], tool)

    def settle(self, held, down):
        """걸 자리를 옆으로 치우치게 할 때 고친 공구. 기본은 그대로다."""
        return held

    def ease_down(self, q):
        """놓기 전에 더 내려갈 때, 내려간 뒤 q로 되돌아올 길. 기본은 내려가지 않는다."""
        return []

    def can_hang(self, above, down, spot, tool):
        held, camera_up, _ = hang.carry(down, spot, tool)
        if camera_up != self.camera_up:
            return False
        held = self.settle(held, down)
        real = dict(held)
        held["grip"] -= self.high                              # 머리가 실제보다 낮다고 보고 그만큼 높이 든다
        return self.whole(held, real, above, down, camera_up)

    def whole(self, held, real, above, down, camera_up):
        """걸고 홈포즈까지 돌아오는 길을 찾아 둔다. held는 높여 들 공구, real은 실제 공구"""
        table = self.table
        steps, how = hang.plan(held, self.hooks, self.rack, table, now=above, flips=(camera_up,), others=self.others, lean=self.lean)
        if steps is None:
            log.info(f"이 자세로는 걸 수 없습니다: {how}")
            return False
        if not self.roomy(real, steps, above, camera_up):
            log.info("이 자세로는 높여 든 공구가 옮기는 길에 닿습니다.")
            return False
        wide, hung = real["width"] + hang.OPEN, [*self.others, hang.hung(held, self.hooks, self.rack)]
        back = self.way_back(steps[-1].q, wide, hung)
        if back is None:
            log.info("이 자세로는 걸고 돌아올 때 여유가 없습니다.")
            return False
        self.steps, self.back, self.wide, self.down, self.after = steps, back, wide, down, hung
        log.info(f"걸기: {how}")
        return True

    def fits_fork(self, above, down):
        """한쪽 손잡이를 이 팔 자세로 집었을 때 벌어진 손잡이 사이를 후크에 얹을 수 있는지"""
        g = self.found.grasp
        tool = {**self.tool, "width": g.width, "grip": float(np.linalg.norm(np.subtract(g.point, self.found.seat.point)))}
        held, camera_up = hang.carry_fork(down, self.found.seat, self.found.floor + tool["thick"] / 2, tool)
        if camera_up != self.camera_up:
            return False
        fit = hang.fit(held, self.hooks)
        if not fit.ok:
            raise Stop(f"손잡이 사이가 좁아 후크를 넣을 여유가 모자랍니다({fit.why}mm).")
        up = {**held, "hold": held["hold"].copy()}
        up["hold"][1, 3] += self.high                          # --up만큼 높이 들어가서 놓는다
        return self.whole(up, held, above, down, camera_up)

    def way_back(self, q, wide, hung, rests=None):
        """걸고 빠진 자리 q에서 rests 가운데 길이 나오는 첫 자리까지의 관절각들. 모두 여유가 모자라면 None"""
        rods = hang.rods(self.rack)
        for rest in self.rests if rests is None else rests:
            back = between(q, rest)
            if not any(hang.cramped(p, wide, self.rack, self.table, rods, hung) for p in back):
                return back
        return None

    def leave_rack(self, q):
        """걸고 빠진 자리 q에서 계산해 둔 자리로 간다."""
        name = "홈포즈로" if np.allclose(self.back[-1], HOME) else "다음 볼 자리로"
        self.step(name, q)
        self.joint_to(self.back[-1], "이동: " + name)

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
        q = self.robot.posj()
        speed = pace(q, goal, self.quick)
        self.watch(lambda: self.robot.start_joint(goal, speed), self.left(goal), float(np.abs(q - goal).max()) / speed * 2 + 8, note)

    def follow(self, path, note, speed=LINE):
        """계산한 관절각을 차례로 지난다."""
        path = np.array(path)
        if np.abs(self.robot.posj() - path[0]).max() > 0.5:
            raise Stop(f"{note}: 출발할 자리가 계산과 다릅니다.")
        hand = np.array([hang.forward(p)[-1][:3, 3] for p in path])
        seconds = max(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum() / speed, np.abs(np.diff(path, axis=0)).sum(0).max() / SPEED) + 1.0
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
        try:
            self.line(self.z + ABOVE, "이동: 들어 올리기")
        except Dropped as e:
            self.put_down(open_to)
            raise Stop(f"잡지 못했습니다(들다가 미끄러짐). {e}") from e

    def put_down(self, open_to):
        """들어 올리다 미끄러졌을 때. 아직 책상 바로 위라, 손가락에 걸친 채면 도로 내려가 놓고 빈손으로 올라온다."""
        status, end = self.rg.wait(), time.monotonic() + 3.0
        while self.robot.busy():
            if time.monotonic() > end:
                raise Stop("공구를 놓쳤는데 팔이 멈추지 않습니다. 비상정지 버튼을 누르세요.")
            time.sleep(0.05)
        width, self.held = self.rg.width(), None
        if status & grip.GRIPPED and width > EMPTY:
            self.line(min(self.z + 5, self.robot.posx()[2]), "이동: 도로 내려놓기")
        self.let_go(open_to)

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
        if self.tool.get("shape") in TIGHT:
            return self.slide_on()
        look = ("후크의 꺾인 끝이 구멍 한가운데를 향하는지 보세요." if self.hole else
                "후크 끝이 두 손잡이 사이 한가운데에 있고, 스프링보다 아래인지 보세요." if self.pliers else
                "머리 밑면이 두 후크보다 높고, 손잡이가 후크 사이에 있는지 보세요.")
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
                back = self.ease_down(last[0])
                self.open_up(back[0] if len(back) else last[0])
                if len(back):
                    self.follow(back, "이동: 빈손으로 올라가기")
        self.leave_rack(self.back[0])

    def open_up(self, q):
        """후크에 얹은 공구를 놓는다."""
        self.step("손가락 벌리기", q)
        self.held = None   # 벌리기 시작하면 폭을 읽기 전까지는 쥐고 있는지 모른다
        width, got = self.fingers(self.wide)
        if got or not (0 <= width <= grip.MAX_WIDTH and abs(width - self.wide) <= 5):
            raise Stop(f"손가락이 다 벌어지지 않았습니다(지금 {width:.0f}mm). 공구를 문 채 빠지지 않게 멈췄습니다.")
        log.warning(f"손가락을 벌렸습니다(폭 {width:.1f}mm). 후크에 걸렸는지는 확인하지 못했습니다.")
        if not self.ready_for("뒤로 빠지기", q, "  공구가 걸렸는지 보세요. Enter = 뒤로 빠지기, q = 멈춤: "):
            raise Stop("후크 앞에서 멈췄습니다. 직접교시로 빼 주세요.")
        self.seen = self.confirm and not self.go

    def slide_on(self):
        """물방울 구멍: 후크 앞과 후크 끝 바로 앞에서 사람이 1mm씩 맞춘 뒤 천천히 끼운다."""
        names = [s.name for s in self.steps]
        todo = self.steps[names.index("후크 앞"):]
        names = names[names.index("후크 앞"):]
        down, away = names.index("내려 걸기"), names.index("놓고 빠지기")
        tip = self.hooks[0][1] + self.rack.n * hang.REACH + self.rack.u * hang.RISE
        reach = hang.ROD / 2 + self.tool["thick"] / 2 + NEAR
        close = next((k for k, s in enumerate(todo[:down]) if np.linalg.norm(s.tool[:3, 3] - tip) < reach), 0) - 1
        if close < 2:
            raise Stop("후크 끝 앞에서 다시 맞출 자리가 없습니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
        off, line = np.zeros(2), np.array([s.q for s in todo])
        start = np.array(self.tool.get("nudge", (0, 0)), float)  # 전에 사람이 맞춘 만큼 먼저 옮겨 놓고 묻는다
        if start.any():
            new = self.shifted(todo, start)
            path = None if new is None else self.straight(line[0], new[0])
            if path is None:
                if self.nonstop:
                    raise Stop("전에 맞춘 만큼 옮길 여유가 없습니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
                log.warning("전에 맞춘 만큼 옮길 여유가 없어 계산한 자리에서 시작합니다.")
            else:
                self.follow(path, "이동: 전에 맞춘 자리로", SLOW)
                off, line = start, new
        off, line = self.tune(todo, line, 0, off, "후크 앞")
        self.follow(line[:close + 1], "이동: 후크 끝 바로 앞으로", SLOW)
        off, line = self.tune(todo, line, close, off, "후크 끝 바로 앞")
        log.info(f"맞춘 거리: 오른쪽 {off[0]:+.0f}, 위 {off[1]:+.0f}mm")
        self.fitted = [int(v) for v in np.rint(off)]
        self.follow(line[close:down], "이동: 막대를 따라 끼우기", SLOW)
        low = self.straight(line[down - 1], line[away - 1])      # 짧아서 계획에는 자세가 하나뿐이다. 로봇은 둘 이상을 받는다
        if low is None:
            raise Stop("내려 거는 길이 끊깁니다. 공구가 후크에 끼워진 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
        self.follow(low, "이동: 내려 걸기", SLOW)
        self.open_up(line[away - 1])
        self.follow(line[away - 1:], "이동: 뒤로 빠지기")
        self.leave_rack(line[-1])

    def tune(self, todo, line, k, off, where):
        """todo[k]에서 멈춰 서서 사람이 적는 대로 1mm씩 옮긴다. (옮긴 거리의 합, 그만큼 옮긴 길)"""
        while True:
            said = self.align(f"  {where}입니다. 구멍 한가운데가 후크 끝을 향하는지 보세요. {self.margin:.1f}mm만 빗나가도 후크에 부딪힙니다.\n"
                            "  8 위, 2 아래, 4 왼쪽, 6 오른쪽 (걸이판을 마주 본 방향, 1mm씩. 66은 2mm). "
                            f"지금 오른쪽 {off[0]:+.0f}, 위 {off[1]:+.0f}mm. Enter = 맞음, q = 멈춤: ", where)
            if said in QUIT:
                raise Stop("걸지 않고 멈췄습니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
            if not said:
                return off, line
            if set(said) - set(NUDGE):
                log.info("8, 2, 4, 6과 Enter, q만 됩니다. 움직이지 않았습니다.")
                continue
            want = off + np.sum([NUDGE[c] for c in said], 0)
            if np.abs(want - self.tool.get("nudge", (0, 0))).max() > FAR:
                log.info(f"처음 자리에서 {FAR:.0f}mm 넘게는 옮기지 않습니다. 이만큼 어긋났으면 q로 멈추고 공구를 다시 잡으세요.")
                continue
            if (want == off).all():
                continue
            new = self.shifted(todo, want)
            path = None if new is None else self.straight(line[k], new[k])
            if path is None:
                log.info("그쪽으로는 팔이나 공구의 여유가 모자라 옮기지 않았습니다.")
                continue
            self.follow(path, "이동: 맞추기", SLOW)
            off, line = want, new

    def straight(self, a, b):
        """손 방향을 그대로 두고 a에서 b까지 곧게 가는 관절각들. 이어지지 않으면 None"""
        poses, goal = [hang.forward(a)[-1] for _ in range(3)], hang.forward(b)[-1][:3, 3]
        for F, t in zip(poses, (1 / 3, 2 / 3, 1)):
            F[:3, 3] += (goal - F[:3, 3]) * t
        path = follow(a, poses)
        return None if path is None or np.abs(path[-1] - b).max() > 0.2 else path

    def shifted(self, todo, off):
        """걸이판을 따라 off(오른쪽, 위)만큼 옮긴 길의 관절각들. 팔이 안 닿거나 여유가 모자라면 None"""
        move, width = self.rack.r * off[0] + self.rack.u * off[1], self.found.grasp.width
        poses = [hang.forward(s.q)[-1] for s in todo]
        for F in poses:
            F[:3, 3] += move
        line = follow(todo[0].q, poses)
        if line is None or (np.abs(line) > hang.RANGE - hang.ROOM).any():
            return None
        line, tool = np.array(line[1:]), {**self.tool, "width": width}
        every, rest = hang.rods(self.rack), hang.rods(self.rack, [h[0] for h in self.hooks])
        for s, q in zip(todo, line):
            if problem(hang.wrap(q), self.table) or hang.gap(q, self.rack, every, self.others) < hang.CLOSE:
                return None
            if s.name != "놓고 빠지기":
                T = s.tool.copy()
                T[:3, 3] += move
                board, side = hang.tool_gap(T, tool, self.rack, rest, self.others)
                if board < hang.SPARE - 0.5 or side < hang.BESIDE:
                    return None
            for wide in {width} if s.name in ("후크 앞", "밀어 넣기") else {width, self.wide}:
                board, side = hang.finger_gap(q, wide, self.rack, every, self.others)
                if board < 0 or side < hang.BESIDE:
                    return None
        if self.way_back(line[-1], self.wide, self.after, self.back[-1:]) is None:      # 옮긴 자리에서도 같은 데로 갈 수 있어야 한다
            return None
        return line

    def open_way(self, path):
        """길은 사람이 늘 비워 둔다(12-30 사용자 결정). 사진에 잠깐 잡힌 것으로 멈추지 않고, 걸이판, 걸린 공구, 책상, 제 몸과의 거리만 본다."""
        if not self.home_first:
            return super().open_way(path)
        wide = self.found.grasp.open_to if self.found else self.rg.width()      # 아직 찾기 전이면 지금 벌어진 폭
        rods = hang.rods(self.rack)
        return not any(hang.cramped(q, wide, self.rack, self.table, rods, self.others) for q in path[1:])

    def look_near(self):
        """집을 손 방향 그대로 공구 바로 위에서 찍는다. 카메라와 손 사이의 오차가 공구가 놓인 방향과 상관없이 늘 같아져, 한 번 맞춘 nudge가 계속 맞는다."""
        f, above = self.found, self.path[-1]
        grip, C = np.eye(4), self.camera(above)
        grip[2, 3] = TCP_LENGTH
        for far in NEAR_LOOK:
            C[:3, 3] = [*f.middle, f.floor + f.top] - C[:3, 2] * far
            q = joints_for(C @ np.linalg.inv(self.X) @ np.linalg.inv(grip), above)
            if q is None or (np.abs(q) > hang.RANGE - hang.ROOM).any() or problem(hang.wrap(q), self.table):
                continue
            way = between(self.robot.posj(), q)
            if not self.open_way(way):
                continue
            self.travel(way, "이동: 공구 바로 위로")
            self.closer, self.roi, self.widen = True, WHOLE, False
            return self.look("가까이서 구멍 보는 중")
        raise Stop("공구 바로 위에서 구멍을 볼 자리가 없습니다. 공구를 책상 가운데 쪽으로 옮겨 주세요.")

    def search(self, dep, q):
        """다시 찍어 같은 공구인지 보고 새 지도로 길을 다시 검사한다."""
        while True:
            self.aim(dep, q)
            named = not self.hole or self.eyes is not None
            if not self.go and self.confirm or not named:   # 구멍 크기만으로는 비슷한 공구를 못 가린다
                said = "  파란 막대가 잡을 곳, 빨간 화살표가 머리 쪽입니다. Enter = 맞음, r = 다시 찾기, q = 끝내기: "
                answer = self.ask(said, "잡을 곳을 보세요")
                if answer == "r":
                    _, dep, q = self.look("공구 찾는 중")
                    continue
                if answer:
                    return False
            if not self.go and not self.ready_for("공구 위로", q):
                return False
            before = self.found
            _, dep, q = self.look_near() if self.close_look and not self.closer else self.look("그대로인지 확인하는 중")
            self.aim(dep, q)
            if self.closer and self.found.hole and before.hole:
                log.info(f"가까이서 본 구멍은 처음 사진과 {np.hypot(*np.subtract(self.found.hole[:2], before.hole[:2])):.1f}mm 다릅니다.")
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
        self.go_home(self.empty_hand())
        back = self.begin()
        if not self.ready_for("둘레를 비우고 홈포즈로", back[0]):
            return False
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        watching = low_look() if self.pliers else look_pose()
        if not np.allclose(watching, HOME):
            if not self.ready_for("볼 자리로", HOME):
                return False
            self.back_to(watching, "이동: 볼 자리로")
        _, dep, q = self.look("공구 찾는 중")
        if not self.search(dep, q):
            return False
        self.pick_up()
        self.hang_up()
        log.info("다 끝났습니다. 홈포즈에 있습니다.")
        return True


def remember(scene, tool, hook, off):
    """사람이 맞춰 끼운 거리를 MongoDB의 공구 문서에 적는다. 다음부터 그 후크에는 묻지 않고 끼운다.
    MongoDB에 없는 공구와 치수 파일을 따로 둔 폴더는 tools.json에 적는다."""
    data, path = hang.written(scene)
    values = dict(nudge=off, nudge_hook=hook, nudge_close=True)
    done = f"맞춘 자리를 저장했습니다: {tool}, {hook}, 오른쪽 {off[0]:+d}, 위 {off[1]:+d}mm. 다음부터는 묻지 않고 겁니다."
    if path and os.path.realpath(path) == hang.SIZES and tool in tools.registered():
        try:
            if not tool_repo.set_hang(tool, values):
                raise tool_repo.RepoError("걸기 치수가 있는 공구 문서가 없습니다.")
            tools.refresh(force=True)
            log.info(done)
        except tool_repo.RepoError as why:
            log.error(f"맞춘 자리를 저장하지 못했습니다. {why} 다음에 다시 맞추지 않으려면 적어 두세요: {json.dumps(values, ensure_ascii=False)}")
        return
    if tool not in data or os.path.basename(path) != "tools.json":
        log.warning(f"맞춘 거리를 적을 곳이 없습니다: {path}")
        return
    data[tool].update(values)
    new = path + ".new"
    with open(new, "w") as f:                                # 쓰다가 꺼져도 원래 파일이 남는다
        f.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(new, path)
    log.info(done)


def main():
    parser = argparse.ArgumentParser(prog="board_return", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="+", type=int)
    hung_option(parser)
    step_option(parser)
    parser.add_argument("--up", type=float, help=f"계산보다 높게 들어가는 거리(mm). 기본은 망치 {UP:.0f}, 렌치와 롱노즈 0")
    parser.add_argument("--tune", action="store_true", help="물방울 구멍 공구를 후크 앞에서 두 번 멈춰 1mm씩 맞춘다. 없으면 전에 맞춘 자리에 바로 끼운다")
    parser.add_argument("--lowest", type=float, default=Pick.min_rise, help=f"책상에서 이만큼(mm) 솟은 것을 공구로 본다. 기본 {Pick.min_rise:.0f}. 받침 없이 렌치(7mm)를 찾으려면 4")
    parser.add_argument("--clear", type=float, default=Pick.clear, help=f"공구를 놓쳤을 때 손끝과 책상 사이(mm). 기본 {Pick.clear:g}")
    parser.add_argument("--force", type=grip.parse_force, default=Pick.force, help=f"쥐는 힘(N), 3~40. 기본 {Pick.force}. 든 공구가 처지면 올린다")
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
    if hasattr(sys.stdin, "reconfigure"):                    # 한글을 지우다 깨진 글자가 와도 꺼지지 않게 한다
        sys.stdin.reconfigure(errors="replace")
    p = Return(settings.load())
    p.go, p.tuning = not a.step, a.tune or a.step
    p.home_first, p.quick = a.what == "run", QUICK
    p.begun = p.home_first and p.go                          # 3초 알리고 움직이므로 시작할 때 Enter를 또 받지 않는다
    p.roi, p.widen = roi, a.roi is None
    p.up, p.clear, p.min_rise, p.force = a.up, a.clear, a.lowest, a.force
    try:
        p.setup(a.tool, a.hooks, a.scene, read_hung(parser, a))
        p.close_look = a.what == "run" and p.tool.get("shape") in TIGHT and (a.tune or bool(p.tool.get("nudge_close")))
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web(p.ros.node)
        if p.hole:
            try:
                p.eyes = ToolEyes()
            except NoEyes as e:
                log.warning(f"YOLO 없이 합니다({e}). 구멍 크기만 보고 고릅니다.")
        if a.what == "check":
            p.check()
        elif p.run() and a.tune and p.fitted:
            remember(a.scene, a.tool, p.hooks[0][0], p.fitted)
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
