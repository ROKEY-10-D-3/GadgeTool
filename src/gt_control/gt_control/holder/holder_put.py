#!/usr/bin/env python3
"""
책상에 누운 드라이버와 쇠줄을 찾아 집고, 세워서 꽂이의 칸에 하나씩 넣는 시험. (두산 M0609 + RG2 + D435I)

  ros2 run gt_control holder_put check                  둘 다 넣을 수 있는지 지금 화면으로 계산만 한다. 로봇은 움직이지 않는다
  ros2 run gt_control holder_put run screwdriver        드라이버만 2번 칸에 넣는다. 처음에는 이렇게 하나씩 해 본다
  ros2 run gt_control holder_put run file               쇠줄만 1번 칸에 넣는다
  ros2 run gt_control holder_put run                    드라이버, 쇠줄 차례로 넣는다
  --off 2 -3    칸을 x로 +2, y로 -3mm 옮겨서 넣는다(로봇 좌표). 칸 위에서 멈췄을 때 치우쳐 있으면 q로 끝내고 이 값을 준다

한 칸에 하나씩이고 자리는 정해져 있다: 쇠줄은 1번(걸이판 쪽), 드라이버는 2번(그 옆) 칸이다(docs/scene/holders.json).
드라이버를 넣을 때 1번 칸은 비어 있어야 한다. 꽂힌 쇠줄에 손이 걸려 넣을 자세가 없다. 쇠줄은 드라이버가 옆에 있다고 보고 넣는다.
  1. YOLO로 공구를 찾아 손잡이 끝에서 TAIL만큼 떨어진 곳을 잡는다. 어두운 쪽 끝을 손잡이로 본다(진녹색 손잡이, 회색 날).
  2. 집기부터 넣고 돌아오기까지 모두 되는 팔 자세를 고른다. 없으면 집지 않는다.
  3. 칸 위에서 늘 멈춰 사람에게 묻는다. Enter를 누르면 천천히 내려가고, PUSH만큼 힘이 걸리면 멈춘다.
  4. 벌리고 뒤로 빠져 홈포즈로 간다. 제대로 꽂혔는지는 사람이 본다.
"""
import argparse
import os
import signal
import sys

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_control.common import grip, settings
from gt_control.holder import holder_plan
from gt_control.rack import hang
from gt_control.common.auto_calib import forward
from gt_control.rack.board_return import SLOW, SURE, Return, step_option
from gt_control.common.grasp import TIP
from gt_control.rack.hang_run import scene_dir
from gt_control.common.photo_eyes import NoEyes, ToolEyes
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.scene_scan import QUICK
from gt_control.common.space import between
from gt_control.pick.tool_pick import WHOLE, Pick, find, look_pose
from gt_control.common.tool_shoot import HOME, Web
from gt_vision.grasp import to_plane

log = get_logger("holder_put")
LENGTH = {"screwdriver": 158.0, "file": 188.0}     # 공구 길이(어림). 찾은 길이가 MISS보다 다르면 윤곽이 잘렸거나 다른 공구다
KOREAN = {"드라이버": "screwdriver", "쇠줄": "file", "줄": "file"}
PLACE = {"screwdriver": 2, "file": 1}              # 공구마다 정해진 칸. 넣는 차례이기도 하다
BESIDE = {"file": {2: 65.0}}                       # 넣을 때 옆 칸에 있다고 볼 공구 {칸: 입구 위로 나온 높이}. 드라이버는 158 - 깊이 100에 여유 7
MISS = 25.0
TAIL = 25.0                   # 손잡이 끝에서 잡을 곳까지. 멀리 잡으면 손이 꽂이에 먼저 닿아 덜 들어간다
DARKER = 25.0                 # 손잡이 쪽 끝이 날 쪽 끝보다 적어도 이만큼(0~255) 어두워야 한다. 쇠줄은 날도 손잡이만큼 넓어 폭으로는 못 가린다
PUSH = 12.0                   # 넣는 동안 이만큼(N) 힘이 바뀌면 멈춘다. 실기로 정한 값이 아니다


def handle_end(bgr, outline):
    """윤곽(픽셀)의 (손잡이 쪽 끝, 날 쪽 끝). 어두운 쪽이 손잡이다. 뚜렷하지 않으면 Stop"""
    line = np.asarray(outline, float).reshape(-1, 2)
    mask = cv2.fillPoly(np.zeros(bgr.shape[:2], np.uint8), [np.int32(np.rint(line))], 1)
    v, u = np.nonzero(cv2.erode(mask, np.ones((7, 7))))      # 가장자리의 그늘은 뺀다
    P, light = np.stack([u, v], 1).astype(float), bgr[v, u].max(1).astype(float)
    if len(P) < 100:
        raise Stop("공구가 너무 작게 보여 손잡이 쪽을 가리지 못했습니다.")
    mid, way = P.mean(0), np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    along = (P - mid) @ way
    low, high = along.min(), along.max()
    quarter = (high - low) / 4
    a, b = np.median(light[along < low + quarter]), np.median(light[along > high - quarter])
    if abs(a - b) < DARKER:
        raise Stop(f"어느 쪽이 손잡이인지 색으로 가리지 못했습니다(양 끝 밝기 {a:.0f}, {b:.0f}).")
    ends = mid + way * low, mid + way * high
    return ends if a < b else ends[::-1]


class Put(Return):
    from_head = None          # 머리를 폭으로 가리지 않는다. 손잡이 쪽은 handle_end가 색으로 찾는다
    front_only = True
    roi, widen = WHOLE, False      # YOLO가 자리를 알려 주므로 화면 전체를 본다
    half, first, put = 0.0, None, None

    def setup(self, scene, off=(0.0, 0.0)):
        self.rack = hang.load(scene)[0]
        self.slots, checked = holder_plan.load(scene)
        self.slots = {i: s._replace(center=s.center + [*off, 0.0]) for i, s in self.slots.items()}
        self.tool, self.others = {}, []
        if not checked:
            log.warning("꽂이 자리는 사진으로만 쟀고 손끝으로 확인하지 않았습니다. 칸 위에서 멈추면 공구 끝이 칸 한가운데인지 꼭 보세요.")
        self.walls = holder_plan.walls(self.slots, self.table_z())

    def table_z(self):
        return self.cfg["table_z"] - TIP

    def target(self, name):
        self.kind, self.slot, self.first, self.put = name, self.slots[PLACE[name]], None, None
        self.beside = BESIDE.get(name, {})
        things = [self.walls, *(holder_plan.standing(self.slots[i], tall) for i, tall in self.beside.items())]
        self.others = [(np.asarray(tree.data), r) for tree, r in things]     # 빈손으로 갈 때도 피한다
        log.info(f"{name}: {self.slot.id}번 칸에 넣습니다." + ("" if self.beside else " 1번 칸은 비어 있어야 합니다."))

    def yolo(self):
        try:
            seen = self.eyes.see(self.bgr)
        except NoEyes as e:
            raise Stop(f"YOLO가 있어야 공구를 가립니다({e}).") from e
        log.info("YOLO: " + (", ".join(f"{name} {conf:.2f}" for name, conf, _ in seen) or "아무것도 못 찾음"))
        mine = [(conf, p) for name, conf, p in seen if name == self.kind and conf >= SURE and len(p) >= 3]
        if not mine:
            raise Stop(f"YOLO가 {self.kind}를 찾지 못했습니다. 공구가 화면 안에 다 보이게 놓아 주세요.")
        return [np.int32(np.rint(max(mine, key=lambda m: m[0])[1]))]

    def aim(self, dep, q):
        self.outlines = self.yolo()
        Pick.aim(self, dep, q)

    def find(self, dep, q):
        T = self.camera(q)
        a, b = to_plane(np.array(handle_end(self.bgr, self.outlines[0])), self.K, T, self.table + 10.0)
        toward = float(np.degrees(np.arctan2(*(a - b)[::-1])))
        flat = to_plane(self.outlines[0], self.K, T, self.table + 10.0) @ ((a - b) / np.linalg.norm(a - b))
        found = find(dep, self.K, T, self.table, q, self.roi, self.outlines, at=(float(np.ptp(flat)) / 2 - TAIL, toward), exact=True, lowest=self.min_rise)
        g = found.grasp
        if abs(g.length - LENGTH[self.kind]) > MISS:
            raise Stop(f"찾은 길이가 {g.length:.0f}mm라 {self.kind}({LENGTH[self.kind]:.0f}mm)로 볼 수 없습니다. 공구가 다 보이게 놓아 주세요.")
        a = np.radians(g.close_deg)
        flat = to_plane(found.outline, self.K, T, found.floor + found.top)
        self.half = max(float(np.abs((flat - g.point) @ [np.cos(a), np.sin(a)]).max()), found.top / 2) + 1.0
        return found

    def fits(self, above, down):
        """이 팔 자세로 집은 공구를 칸에 넣고 홈포즈까지 돌아올 수 있는지"""
        g, F = self.found.grasp, forward(down)[-1]
        a = np.radians(g.handle_deg)
        if F[:2, 1] @ [np.cos(a), np.sin(a)] < 0:            # 손잡이 끝이 카메라 쪽이어야 세웠을 때 날이 아래로 간다
            return False
        tail = g.ratio * g.length
        tool = holder_plan.Tool(g.width, g.length - tail, tail, self.half, F[2, 3] - self.found.floor - self.found.top / 2)
        put, how = holder_plan.plan(tool, self.slot, self.slots, self.rack, self.table, above, self.beside, self.first)
        if put is None:
            log.info(f"이 자세로는 넣을 수 없습니다: {how}")
            return False
        self.put, self.first, self.back, self.down = put, (put.lean, put.side), put.back, down
        self.tool, self.wide = {"width": g.width}, g.width + holder_plan.OPEN
        log.info(f"넣기: {how}")
        return True

    def go_home(self, width=grip.MAX_WIDTH):
        """처음에 홈포즈로 가는 길은 scene_scan이 걸이판과 책상만 보므로, 꽂이는 여기서 본다."""
        way = between(self.robot.posj(), HOME)
        if min(holder_plan.hand_room(p, width, [self.walls]) for p in way) < holder_plan.HAND_ROOM:
            raise Stop("지금 자리에서 홈포즈로 가는 길이 꽂이에 가깝습니다. 직접교시로 책상 가운데 위로 옮긴 뒤 다시 실행하세요.")
        super().go_home(width)

    def put_in(self):
        p, id = self.put, self.slot.id
        if np.abs(self.robot.posj() - p.go[0]).max() > 0.5:
            raise Stop("들어 올린 자세가 계산과 다릅니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
        turn = np.abs(p.go[-1] - p.go[0])
        log.info(f"다음은 {id}번 칸 위로 갑니다. 가장 많이 도는 관절은 J{int(turn.argmax()) + 1} {turn.max():.0f}도입니다. 길에 사람과 물건이 없는지 보세요.")
        self.step("칸 위로", p.go[0])
        for q in p.go[1:]:
            self.joint_to(q, "이동: 칸 위로")
        answer = self.ask(f"  공구 끝이 {id}번 칸 한가운데 위에 있고 처지지 않았는지 보세요. Enter = 넣기, q = 멈춤: ", "칸 위")
        if answer != "":
            raise Stop("넣지 않고 멈췄습니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요. 치우쳤으면 --off로 옮겨 다시 하세요.")
        self.check_held()
        limit, self.push_limit = self.push_limit, PUSH
        try:
            self.follow(p.down, "이동: 칸에 넣기", SLOW)
        except Stop as e:
            now = self.robot.posx()[2]
            raise Stop(f"넣다가 멈췄습니다(TCP 높이 {now:.0f}mm). {e} 공구를 아직 쥐고 있을 수 있습니다. 직접교시로 위로 빼 주세요.") from e
        finally:
            self.push_limit = limit
        self.step("손가락 벌리기", p.down[-1])
        self.held = None                                     # 벌리기 시작하면 폭을 읽기 전까지는 쥐고 있는지 모른다
        width, got = self.fingers(self.wide)
        if got or not abs(width - self.wide) <= 5:
            raise Stop(f"손가락이 다 벌어지지 않았습니다(지금 {width:.0f}mm). 공구를 문 채 빠지지 않게 멈췄습니다.")
        self.step("뒤로 빠지기", p.down[-1])
        self.follow(p.out, "이동: 뒤로 빠지기")
        self.leave_rack(p.back[0])
        log.info(f"{self.kind}: 입구에서 {p.deep:.0f}mm 깊이에서 놓았습니다. 제대로 꽂혔는지는 눈으로 확인하세요.")

    def check(self, jobs):
        self.connect_gripper()
        self.begin()
        for name in jobs:
            self.target(name)
            self.bgr = self.shots[0][0]
            self.aim(*self.shots[0][1:])
        log.info("계산만 했습니다. 로봇은 움직이지 않았습니다.")

    def run(self, jobs):
        """모두 넣고 홈포즈까지 돌아왔을 때만 True. 사람이 그만두면 False, 이상이 있으면 Stop."""
        self.connect_gripper()
        self.go_home(self.empty_hand())
        back = self.begin()
        if not self.ready_for("둘레를 비우고 홈포즈로", back[0]):
            return False
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        for name in jobs:
            self.target(name)
            if not self.ready_for("볼 자리로", HOME):
                return False
            self.back_to(look_pose(), "이동: 볼 자리로")
            _, dep, q = self.look("공구 찾는 중")
            if not self.search(dep, q):
                return False
            self.pick_up()
            self.put_in()
            self.found = None
        log.info("다 끝났습니다. 홈포즈에 있습니다.")
        return True


def job(text):
    name = KOREAN.get(text, text)
    if name not in PLACE:
        raise argparse.ArgumentTypeError(f"{text}: screwdriver(드라이버)나 file(쇠줄)만 됩니다")
    return name


def main():
    parser = argparse.ArgumentParser(prog="holder_put", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("jobs", nargs="*", type=job, metavar="공구", help="screwdriver나 file. 없으면 둘 다")
    parser.add_argument("--off", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"), help="칸을 옮길 거리(mm, 로봇 좌표). 10까지")
    parser.add_argument("--force", type=grip.parse_force, default=Pick.force, help=f"쥐는 힘(N), 3~40. 기본 {Pick.force}")
    parser.add_argument("--scene", default=scene_dir(), type=scene_dir, help="hooks.json과 holders.json이 있는 폴더")
    parser.add_argument("--web", action="store_true")
    step_option(parser)
    a = parser.parse_args()
    jobs = [n for n in PLACE if n in (a.jobs or PLACE)]      # 적은 차례와 상관없이 드라이버부터
    if not max(map(abs, a.off)) <= 10:
        parser.error("--off는 10mm까지입니다. 더 어긋나면 꽂이를 다시 스캔하세요")
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(errors="replace")
    p = Put(settings.load())
    p.go, p.force = not a.step, a.force
    p.home_first, p.quick = a.what == "run", QUICK
    p.begun = p.home_first and p.go                          # 3초 알리고 움직이므로 시작할 때 Enter를 또 받지 않는다
    try:
        p.setup(a.scene, a.off)
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web(p.ros.node)
        try:
            p.eyes = ToolEyes()
        except NoEyes as e:
            raise Stop(f"YOLO가 있어야 공구를 가립니다({e}). yolo-detection 컨테이너가 켜져 있는지 보세요.") from e
        (p.check if a.what == "check" else p.run)(jobs)
    except grip.GripError as e:
        raise Stop(str(e)) from e
    finally:
        if p.eyes:
            p.eyes.close()
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
