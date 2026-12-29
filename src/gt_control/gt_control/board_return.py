#!/usr/bin/env python3
"""
책상에 누운 망치나 렌치를 카메라로 찾아 집고, 걸이판의 후크에 건다. 시나리오 04 제자리 반납. (두산 M0609 + RG2 + D435I)

  ros2 run gt_control board_return check hammer 2 3     찾아서 걸 때까지의 길을 계산해 보여 준다. 로봇은 움직이지 않는다
  ros2 run gt_control board_return run hammer 2 3       집어서 건다. 단계마다 Enter를 기다린다
  ros2 run gt_control board_return check wrench 8 --scene layout1     렌치는 구멍을 후크 하나에 끼운다. 1차 배치(docs/scene/layout1)의 8번, 망치(5+6번) 아래
  ros2 run gt_control board_return check wrench 8 --scene layout1 --lowest 4 --clear 1     받침 없이 책상에 누운 렌치(7mm)
  ros2 run gt_control board_return check long_nose 8 --hung hammer 5 6     롱노즈는 한쪽 손잡이를 잡고, 벌어진 손잡이 사이를 후크에 얹는다
  이미 걸려 있는 공구는 --hung wrench 1처럼 모두 적는다. --roi, --web은 tool_pick과 같다

찾기와 집기는 tool_pick, 거는 길은 hang이 계산한다. 번호는 걸이판을 마주 봤을 때 왼쪽부터 센 후크다.
  1. 볼 자리에서 공구를 찾는다. 망치는 넓은 끝을 머리로 보고, 머리 밑면에서 GRIP만큼 떨어진 손잡이를 잡는다.
     렌치는 등록한 지름(hooks.json의 hole)에 가까운 구멍을 찾고, 구멍 가운데에서 grip만큼 떨어진 손잡이를 잡는다.
  2. 집기부터 걸고 돌아오기까지 모두 되는 팔 자세를 고른다. 없으면 집지 않는다.
  3. 똑바로 내려가 잡고 올라온다 → 후크 앞 → 막대를 따라 밀어 넣기 → 내려 걸기 → 벌리고 뒤로 빠지기 → 홈포즈
걸이판 쪽은 카메라 지도 밖이라 계산만 믿고 간다. 사람이 보고 Enter를 누른다.
공구를 든 뒤에는 카메라로 막힘을 보지 않는다(든 공구가 물체로 보인다). 힘(20N)과 손가락 폭은 계속 본다.
"""
import argparse
import os
import signal
import sys

import numpy as np
from rclpy.logging import get_logger

from gt_control import grip, hang, settings
from gt_control.hang_run import choose, hung_option, read_hung, scene_dir
from gt_control.photo_eyes import NoEyes, ToolEyes
from gt_control.robot import Stop
from gt_control.ruler_hover import start
from gt_control.scene_scan import SPEED
from gt_control.space import between
from gt_control.tool_pick import ABOVE, ROI, Blocked, Pick, look_pose, same_tool
from gt_control.tool_shoot import HOME, Web

log = get_logger("board_return")
GRIP = 55.0                   # 머리 밑면에서 잡을 곳까지. 46보다 가까우면 놓을 때 벌린 손가락이 후크에 닿는다
TALL = 30.0                   # 머리 끝에서 머리 밑면까지. hang.solid의 머리와 같은 값
UP = 10.0                     # 계산보다 이만큼 높게 들어가 놓는다. 모의실험에서 후크가 맵보다 5mm 높아도 걸린 값이다
LINE = 20.0                   # 후크 앞에서 곧게 움직이는 속도(mm/초)
QUIT = ("q", "ㅂ")
SURE = 0.5                    # YOLO 점수가 이보다 높아야 그 공구로 본다. docs/tool_model.md의 시험과 같은 값


class Return(Pick):
    chosen = *Pick.chosen, "steps", "back", "wide"
    eyes = None               # YOLO. 없으면 구멍 크기만 보고 고른다
    from_head = TALL + GRIP
    up, camera_up, steps, lean, reached = None, True, None, 0.0, False   # up: 사람이 정한 높임값. None이면 공구에 맞춘다

    def setup(self, name, numbers, scene, hung=()):
        self.tool, self.hooks, self.rack, self.others, margin = choose(name, numbers, scene, hung)
        self.kind = name.removesuffix("_small")              # YOLO는 크기를 가리지 않고 wrench로 부른다
        self.high = self.up                                  # 머리는 후크 위로 넘기지만, 구멍은 높이면 아래쪽이 후크 끝에 부딪힌다
        if self.high is None:
            self.high = UP if self.tool["way"] == "head" else 0.0
        if self.tool["way"] == "hole":                       # 렌치: 구멍 가운데가 거는 점이다
            self.from_head, self.hole = None, {"size": self.tool["hole"], "grip": self.tool["grip"], "thick": self.tool["thick"]}
        elif self.tool["way"] == "head":                     # 망치: 머리 밑면이 거는 점이다
            self.from_head, self.hole = TALL + GRIP, None
        elif self.tool["way"] == "fork":                     # 롱노즈: 두 손잡이가 갈라진 곳이 거는 점이다
            self.from_head, self.hole, self.pliers = None, None, True
        else:
            raise Stop(f"{name}: 거는 방법({self.tool['way']})을 모릅니다. 망치(head), 렌치(hole), 롱노즈(fork)만 됩니다.")
        log.info(f"{name}: 좌우로 ±{margin:.1f}mm까지 빗나가도 걸립니다.")

    def aim(self, dep, q):
        """카메라가 위로 가게 걸 수 있는 팔 자세부터 찾고, 없으면 아래로 가는 것을 찾는다."""
        self.reached = False
        self.regions = self.yolo()
        for self.lean, self.camera_up in [(a, up) for a in hang.leans(self.tool, self.hooks) for up in (True, False)]:
            self.steps = None
            try:
                super().aim(dep, q)
                if self.found.hole:
                    x, y, d = self.found.hole
                    log.info(f"구멍: x {x:.0f}, y {y:.0f}, 지름 {d:.1f}mm (등록 {self.hole['size']:.1f}mm)")
                if self.found.seat:
                    log.info(f"후크가 지날 손잡이 사이: {self.found.seat.gap:.0f}mm")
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
        if self.found.seat:
            return self.fits_fork(above, down)
        way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
        tool = {**self.tool, "width": g.width}
        if self.found.hole:                                  # 렌치: 구멍 가운데
            under = np.array(self.found.hole[:2])
        else:                                                # 망치: 머리 끝에서 TALL 들어간 머리 밑면
            under = np.array(g.point) + way * (g.ratio * g.length - TALL)
        mid = self.found.floor + (self.found.top - tool["thick"] / 2 if self.found.hole else tool["thick"] / 2)   # 렌치는 받침에 얹혀 있을 수 있어 윗면에서 잰다
        held, camera_up, _ = hang.carry(down, [*under, mid], tool)
        if camera_up != self.camera_up:
            return False
        real = dict(held)
        held["grip"] -= self.high                              # 머리가 실제보다 낮다고 보고 그만큼 높이 든다
        return self.whole(held, real, above, camera_up)

    def whole(self, held, real, above, camera_up):
        """걸고 홈포즈까지 돌아오는 길을 찾아 둔다. held는 높여 들 공구, real은 실제 공구"""
        g, table = self.found.grasp, self.table
        steps, how = hang.plan(held, self.hooks, self.rack, table, now=above, flips=(camera_up,), others=self.others, lean=self.lean)
        if steps is None:
            log.info(f"이 자세로는 걸 수 없습니다: {how}")
            return False
        if not self.roomy(real, steps, above, camera_up):
            log.info("이 자세로는 높여 든 공구가 옮기는 길에 닿습니다.")
            return False
        back, wide = between(steps[-1].q, HOME), g.width + hang.OPEN
        hung = [*self.others, hang.hung(held, self.hooks, self.rack)]
        if any(hang.cramped(p, wide, self.rack, table, hang.rods(self.rack), hung) for p in back):
            log.info("이 자세로는 걸고 돌아올 때 여유가 없습니다.")
            return False
        self.steps, self.back, self.wide = steps, back, wide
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
        return self.whole(up, held, above, camera_up)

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

    def ask(self, text, note, draw=None):
        """q나 ㅂ가 섞였으면 멈춤으로 보고, 모르는 글자면 다시 묻는다. 잘못 친 글자를 Enter로 여겨 움직이면 안 된다."""
        while True:
            answer = super().ask(text, note, draw)
            if any(k in answer for k in QUIT):
                return "q"
            if answer in ("", "r"):
                return answer
            log.info("알아듣지 못한 글자입니다. Enter, r, q만 됩니다.")

    def part(self, *names):
        return [s.q for s in self.steps if s.name in names]

    def pick_up(self):
        """집어서 들어 올린다. 못 잡았으면 벌리고 올라온 뒤 Stop."""
        self.travel(self.path, "이동: 공구 위로")
        open_to = self.found.grasp.open_to
        width, _ = self.fingers(open_to)
        if abs(width - open_to) > 5:
            raise Stop(f"손가락이 {open_to:.0f}mm로 벌어지지 않았습니다(지금 {width:.0f}mm).")
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(self.found.grasp.close_to)
        if not self.caught(width, gripped):
            self.fingers(open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            raise Stop(f"잡지 못했습니다(오므린 폭 {width:.1f}mm). 다시 실행하세요.")
        log.info(f"잡았습니다: 폭 {width:.1f}mm")
        self.held = width
        self.line(self.z + ABOVE, "이동: 들어 올리기")

    def hang_up(self):
        front = self.part("후크 앞으로")
        if np.abs(self.robot.posj() - front[0]).max() > 0.5:
            raise Stop("들어 올린 자세가 계산과 다릅니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
        turn = np.abs(front[-1] - front[0])
        log.info(f"다음은 후크 앞으로 갑니다. 가장 많이 도는 관절은 J{int(turn.argmax()) + 1} {turn.max():.0f}도입니다. 길에 사람과 물건이 없는지 보세요.")
        if self.ask("  Enter = 후크 앞으로, q = 여기서 멈춤: ", "후크 앞으로 갈까요") in QUIT:
            raise Stop("공구를 든 채 멈췄습니다. 손으로 받은 뒤 gripopen으로 여세요.")
        self.joint_to(front[-1], "이동: 후크 앞으로")
        look = ("후크의 꺾인 끝이 구멍 한가운데를 향하는지 보세요." if self.hole else
                "후크 끝이 두 손잡이 사이 한가운데에 있고, 스프링보다 아래인지 보세요." if self.pliers else "머리 밑면이 두 후크보다 높고, 손잡이가 후크 사이에 있는지 보세요.")
        if self.ask(f"  {look} 맞으면 Enter = 걸기, q = 멈춤: ", "후크 앞") in QUIT:
            raise Stop("걸지 않고 멈췄습니다. 공구를 든 채입니다. 낮으면 --up을 늘리고, 높으면 줄여 다시 하세요.")
        last = front[-1:]
        for name, note in (("밀어 넣기", "이동: 막대를 따라 밀어 넣기"), ("내려 걸기", "이동: 내려 걸기"), ("놓고 빠지기", "이동: 뒤로 빠지기")):
            path = last + self.part(name)
            self.follow(path, note)
            last = path[-1:]
            if name == "내려 걸기":
                self.held = None
                width, got = self.fingers(self.wide)
                if got or width < self.wide - 5:
                    raise Stop(f"손가락이 다 벌어지지 않았습니다(지금 {width:.0f}mm). 공구를 문 채 빠지지 않게 멈췄습니다.")
                log.info(f"놓았습니다: 폭 {width:.1f}mm")
                if self.ask("  공구가 걸렸는지 보세요. Enter = 뒤로 빠지기, q = 멈춤: ", "걸렸는지 보세요") in QUIT:
                    raise Stop("후크 앞에서 멈췄습니다. 직접교시로 빼 주세요.")
        self.joint_to(self.back[-1], "이동: 홈포즈로")

    def search(self, dep, q):
        """걸 수 있는 공구를 찾을 때까지 다시 본다. 사람이 그만두면 False"""
        while True:
            try:
                self.aim(dep, q)
                said = "  파란 막대가 잡을 곳, 빨간 화살표가 머리 쪽입니다. Enter = 맞음, r = 다시 찾기, q = 끝내기: "
            except Stop as e:
                self.path = None
                log.info(f"{e}")
                said = "  공구를 다시 놓고 Enter = 다시 찾기, q = 끝내기: "
            answer = self.ask(said, "잡을 곳을 보세요")
            if answer in QUIT:
                return False
            if self.path is not None and not answer:
                before = self.found
                _, dep, q = self.look("그대로인지 확인하는 중")   # 기다리는 동안 공구를 옮겼을 수 있다
                try:
                    self.aim(dep, q)
                    if same_tool(before, self.found):
                        return True
                except Stop:
                    pass
                log.info("찾은 뒤에 공구가 움직였습니다. 다시 찾습니다.")
            self.show_roi(self.roi)
            _, dep, q = self.look("공구 찾는 중")

    def check(self):
        self.connect_gripper()
        self.begin()
        self.bgr = self.shots[0][0]
        found = self.search(*self.shots[0][1:])
        log.info("확인만 했습니다. 로봇은 움직이지 않았습니다." if found else "걸 수 있는지 확인하지 않고 끝냈습니다.")

    def run(self):
        """걸고 홈포즈까지 돌아왔을 때만 True. 사람이 그만두면 False, 이상이 있으면 Stop."""
        self.connect_gripper()
        back = self.begin()
        if self.ask("  팔 둘레를 비우고 Enter (홈포즈로 갑니다, 끝내기 q): ", "둘레를 확인하세요") in QUIT:
            return False
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        if not self.pliers:                                  # 롱노즈는 낮아서, 올라가면 깊이로 책상과 가리기 어렵다
            self.back_to(look_pose(), "이동: 볼 자리로")
        _, dep, q = self.look("공구 찾는 중")
        if not self.search(dep, q):
            self.back_to(HOME, "이동: 홈포즈로")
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
    parser.add_argument("--up", type=float, help=f"계산보다 높게 들어가는 거리(mm). 기본은 망치 {UP:.0f}, 렌치와 롱노즈 0")
    parser.add_argument("--lowest", type=float, default=Pick.min_rise, help=f"책상에서 이만큼(mm) 솟은 것을 공구로 본다. 기본 {Pick.min_rise:.0f}. 받침 없이 렌치(7mm)를 찾으려면 4")
    parser.add_argument("--clear", type=float, default=Pick.clear, help=f"공구를 놓쳤을 때 손끝과 책상 사이(mm). 기본 {Pick.clear:.0f}")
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
    p.roi, p.widen = roi, a.roi is None
    p.up, p.clear, p.min_rise, p.force = a.up, a.clear, a.lowest, a.force
    try:
        p.setup(a.tool, a.hooks, a.scene, read_hung(parser, a))
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web()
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
