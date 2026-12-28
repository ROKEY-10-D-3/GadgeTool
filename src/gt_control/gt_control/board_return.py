#!/usr/bin/env python3
"""
책상에 누운 공구를 카메라로 찾아 집고, 걸이판의 정해 둔 걸이에 건다. 시나리오 04 제자리 반납. (두산 M0609 + RG2 + D435I)

  ros2 run gt_control board_return check        공구를 찾아 잡을 곳, 손목 방향, 걸 곳까지의 길을 보여 준다. 로봇은 움직이지 않는다.
  ros2 run gt_control board_return run          집어서 건다. 단계마다 Enter를 기다린다.
  (걸이를 고르려면 맨 뒤에 이름을 준다. 기본은 A3 망치. --roi x,y,w,h는 tool_pick과 같다)

찾기와 집기는 tool_pick, 걸기는 board.yaml의 걸이 좌표를 쓴다.
  1. 홈포즈 위 볼 자리에서 공구를 찾는다. 넓은 끝을 머리로 보고, 머리 바로 옆 손잡이를 잡을 곳으로 정한다.
  2. 걸 때 머리가 위로 오도록, 위에서 잡는 손목 방향(반 바퀴 중 하나)을 머리 방향에 맞춰 고른다.
     board.yaml에 잰 '걸려 있는 공구를 잡은 자세'와 손 안에서 공구 방향이 같아지게 잡는다.
  3. 위에서 똑바로 내려가 잡고, 똑바로 올라와 볼 자리로 돌아간다.
  4. 볼 자리 → 걸이 앞(관절 이동, 여기서 손목이 선다) → 밀어 넣기 → 내려 걸기 → 벌리기 → 걸이 앞 → 같은 길로 볼 자리 → 홈포즈
머리를 못 가리면 집지 않는다. 걸이 앞까지의 관절 이동은 카메라 지도 밖이라 확인하지 못하므로 사람이 보고 Enter를 누른다.
움직이는 중 카메라로 사람이나 물건이 들어온 것을 알아채 멈추는 검사는 하지 않는다. 힘 감시(20N)와 비상정지에 맡긴다.
비상정지 버튼을 잡은 사람이 옆에서 실행한다. 영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지.
"""
import argparse
import os
import signal
import sys

import numpy as np
from rclpy.logging import get_logger
from scipy.spatial.transform import Rotation

from gt_control import board as bd
from gt_control import grip, settings
from gt_control.auto_calib import forward
from gt_control.grasp import middle_height
from gt_control.posture import candidates
from gt_control.robot import Stop, pose_to_mat
from gt_control.ruler_hover import start
from gt_control.space import Space, between
from gt_control.tool_pick import ABOVE, EMPTY, FLOOR_GAP, ROI, Pick, find, look_pose
from gt_control.tool_shoot import HOME, TIP, Web

log = get_logger("board_return")

LINE, TURN = 30.0, 10.0       # 걸이판 앞 직선 이동 (mm/s, deg/s)
JOINT = 8.0                   # 볼 자리 ↔ 걸이 앞 관절 이동 (deg/s). scene_scan과 같은 속도
RELEASE = 5.0                 # 잰 자세보다 이만큼 위에서 놓는다. 잡은 높이가 조금 달라도 머리가 걸이를 누르지 않게
AGREE = 0.7                   # 손 안의 공구 방향이 잰 자세와 이만큼(cos) 같아야 한다


def hand_axis(board, name):
    """걸려 있는 공구를 잡은 자세에서, 손잡이 → 머리 방향(보드의 위)이 그리퍼의 어느 축 쪽인지. (축 번호, 부호)"""
    R = Rotation.from_euler("ZYZ", board.grip_pose(name)[3:6], degrees=True).as_matrix()
    along = R.T @ board.up
    k = int(np.argmax(np.abs(along)))
    if k == 2 or abs(along[k]) < AGREE:
        raise Stop(f"걸이 {name}의 잡은 자세에서 공구 방향이 그리퍼 축과 맞지 않습니다. board.yaml의 grip_pose를 확인하세요.")
    return k, float(np.sign(along[k]))


def same_hand(q, head_deg, axis):
    """위에서 잡는 관절각 q에서, 머리 방향이 손 안에서 걸 때와 같은 쪽에 오는지 (cos)"""
    k, sign = axis
    h = np.array([np.cos(np.radians(head_deg)), np.sin(np.radians(head_deg)), 0.0])
    return float(sign * (forward(q)[-1][:3, k] @ h))


class Return(Pick):
    name = "A3"
    holding = False

    def show(self, text, marks=(), draw=None):
        """카메라로 '손이 지나갈 자리에 뭔가 들어왔다'고 멈추는 검사는 하지 않는다 (그리퍼, 든 공구를 물체로 보고 멈춰서).
        힘 감시(PUSH_LIMIT), 로봇 상태, 화면 끊김 정지는 그대로다."""
        self.ahead = ()
        return super().show(text, marks, draw)

    def setup(self, name):
        self.name = name
        self.board = bd.Board(bd.load())
        if name not in self.board.hooks:
            raise Stop(f"걸이 '{name}'이 board.yaml에 없습니다. 있는 것: {', '.join(self.board.hooks)}")
        self.axis = hand_axis(self.board, name)
        _, grip_pose, lift, retreat = [s[2] for s in self.board.pick_steps(name)]
        self.front = retreat                                       # 걸이 앞: 든 높이에서 보드에서 물러난 자리
        self.q_front = self.board.joints(self.front, name)
        if self.q_front is None:
            raise Stop("걸이 앞 자세의 관절각을 찾지 못했습니다.")
        drop = self.board.shifted(grip_pose, RELEASE * self.board.up)
        self.hang = [(lift, "걸이 위로 밀어 넣기", None), (drop, "내려서 걸기", "open"),
                     (self.board.pick_steps(name)[0][2], "물러나기", None)]
        log.info(f"걸이 {name} ({self.board.hooks[name]['tool']}): 걸이 앞 관절 {np.round(self.q_front, 1).tolist()}")

    def aim(self, dep, q):
        """머리 바로 옆을 잡을 곳으로 정하고, 걸 때와 같은 손 방향으로 위에서 잡는 자세를 고른다."""
        T = self.camera(q)
        found = find(dep, self.K, T, self.table, q, self.roi, ratio=None)
        g, gap = found.grasp, found.floor - self.table
        if not g.head:
            raise Stop("어느 쪽이 머리인지 가리지 못했습니다. 공구 전체가 상자 안에 보이게 놓아 주세요.")
        log.info(f"공구: x {g.point[0]:.0f}, y {g.point[1]:.0f}, 머리 방향 {g.handle_deg:.0f}도, 길이 {g.length:.0f}, "
                 f"머리 끝에서 {g.ratio * g.length:.0f}mm를 잡음, 폭 {g.width:.0f}, 높이 {found.top:.0f}mm")
        if abs(gap) > FLOOR_GAP:
            raise Stop(f"카메라로 본 바닥이 설정한 책상 높이와 {gap:+.0f}mm 다릅니다. table_z를 다시 재세요.")
        got = middle_height(self.cfg["table_z"], self.cfg["table_width"], g.width, found.top, max(gap, 0.0))
        if got is None:
            raise Stop(f"높이가 {found.top:.0f}mm뿐이라, 바닥에 닿지 않고는 잡을 수 없습니다.")
        z, tip, _ = got
        first = self.shots[0]
        self.space = Space(self.table, first[2])
        for d, j in ((first[1], first[2]), (dep, q)):
            self.space.add(d, self.K, self.camera(j), j)
        self.space.stand(q)
        self.path, why_not = None, "반 바퀴 돌린 두 손목 방향 모두 쓸 수 없습니다"
        for _, name, above, grasp_q, why in candidates(*g.point, g.close_deg, self.table, q, (0,), z - TIP - self.table, ABOVE):
            agree = same_hand(grasp_q, g.handle_deg, self.axis)
            if agree < AGREE:
                continue                                          # 이 방향으로 잡으면 걸 때 머리가 아래로 간다
            path = between(q, above)
            if why:
                why_not = why
            elif not self.space.clear(path):
                why_not = "가는 길이 비어 있는지 확인하지 못했습니다"
            else:
                self.path = path
                log.info(f"손목: {name} (걸 때 머리가 위로 옴, 일치 {agree:.2f}), 가장 많이 도는 관절 {np.abs(path[-1] - q).max():.0f}도")
                break
        self.found, self.z = found, z
        a, b = np.radians(g.close_deg), np.radians(g.handle_deg)
        top = found.floor + found.top
        self.bar = self.project(T, np.array([[*(np.array(g.point) + s * g.open_to / 2 * np.array([np.cos(a), np.sin(a)])), top] for s in (-1, 1)]))
        self.long = self.project(T, np.array([[*(np.array(g.point) + d * np.array([np.cos(b), np.sin(b)])), top] for d in (0, 50)]))
        if self.path is None:
            raise Stop(f"머리가 위로 오게 잡을 자세가 없습니다({why_not}). 공구를 돌려 놓거나 상자 가운데로 옮겨 주세요.")

    def line_to(self, pose, note):
        goal = pose_to_mat(pose)

        def left():
            now = pose_to_mat(self.robot.posx())
            return float(np.linalg.norm(now[:3, 3] - goal[:3, 3])), \
                float(np.degrees(np.linalg.norm(Rotation.from_matrix(now[:3, :3].T @ goal[:3, :3]).as_rotvec())))
        mm, deg = left()
        self.watch(lambda: self.robot.start_line(list(map(float, pose)), LINE, TURN), left, max(mm / LINE, deg / TURN) * 2 + 8, note)

    def joint_to(self, q, note):
        turn = float(np.abs(np.subtract(q, self.robot.posj())).max())
        self.watch(lambda: self.robot.start_joint(list(map(float, q)), JOINT),
                   lambda: (float(np.abs(self.robot.posj() - q).max()) * 5, 0.0), turn / JOINT * 2 + 8, note)

    def pick_up(self):
        """위로 가서 벌리고, 내려가 잡고, 똑바로 올라온다. 못 잡았으면 내려놓고 Stop."""
        self.travel(self.path, "이동: 공구 위로")
        open_to = self.found.grasp.open_to
        width, _ = self.fingers(open_to)
        if abs(width - open_to) > 5:
            raise Stop(f"손가락이 {open_to:.0f}mm로 벌어지지 않았습니다(지금 {width:.0f}mm).")
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(0)
        if not (gripped and width > EMPTY):
            self.fingers(open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            raise Stop(f"잡지 못했습니다(오므린 폭 {width:.1f}mm). 공구를 놓고 다시 실행하세요.")
        log.info(f"잡았습니다: 폭 {width:.1f}mm")
        self.holding = True
        self.line(self.z + ABOVE, "이동: 들어 올리기")
        return width

    def hang_up(self, held):
        back = self.robot.posj()
        turn = np.abs(np.subtract(self.q_front, back))
        log.info(f"다음은 걸이 앞으로 관절 이동입니다. 손목이 서고, 가장 많이 도는 관절은 J{int(turn.argmax()) + 1} {turn.max():.0f}도입니다.")
        log.info("이 길은 카메라 지도 밖이라 확인하지 못했습니다. 공구가 책상, 걸이판, 사람에 닿지 않는지 보세요.")
        if self.ask("  준비되면 Enter (걸이 앞으로), q = 여기서 멈춤: ", "걸이 앞으로 갈까요") in ("q", "ㅂ"):
            raise Stop("걸이 앞으로 가지 않고 멈췄습니다. 공구를 든 채입니다. 손으로 받은 뒤 gripopen으로 여세요.")
        self.joint_to(self.q_front, "이동: 걸이 앞으로")
        now = self.rg.width()
        if abs(now - held) > 3:
            raise Stop(f"옮기는 동안 손가락 폭이 {held:.1f} → {now:.1f}mm로 바뀌었습니다. 공구가 빠졌는지 보세요.")
        if self.ask("  공구 머리가 위에 있고 걸이 정면인지 보세요. 맞으면 Enter (걸기), q = 멈춤: ", "걸이 앞") in ("q", "ㅂ"):
            raise Stop("걸지 않고 멈췄습니다. 공구를 든 채입니다.")
        for pose, note, act in self.hang:
            self.line_to(pose, f"이동: {note}")
            if act == "open":
                width, _ = self.fingers(self.found.grasp.open_to)
                self.holding = False
                log.info(f"놓았습니다: 폭 {width:.1f}mm")
        self.joint_to(back, "이동: 같은 길로 돌아가기")

    def check(self, name):
        self.setup(name)
        self.connect_gripper()
        self.begin()
        _, dep, q = self.shots[0]
        while True:                                       # 못 찾아도 끝내지 않는다. 화면을 보며 공구를 다시 놓게
            self.found = None
            try:
                self.aim(dep, q)
            except Stop as e:
                log.info(f"{e}")
                if self.ask("  노란 상자 안에 공구를 다시 놓고 Enter = 다시 찾기, q = 끝내기: ", "다시 놓아 주세요") in ("q", "ㅂ"):
                    break
                _, dep, q = self.look("공구 찾는 중")
                continue
            if self.ask("  파란 막대가 잡을 곳, 빨간 화살표가 머리 쪽입니다. Enter = 끝내기, r = 다시 찾기: ", "잡을 곳") != "r":
                break
            _, dep, q = self.look("공구 찾는 중")
        log.info("확인만 했습니다. 로봇은 움직이지 않았습니다.")

    def run(self, name):
        self.setup(name)
        self.connect_gripper()
        back = self.begin()
        if self.ask("  팔 둘레를 비우고 Enter (홈포즈로 갑니다, 끝내기 q): ", "둘레를 확인하세요") in ("q", "ㅂ"):
            return
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        self.watching = look_pose()
        self.back_to(self.watching, "이동: 볼 자리로")
        while True:
            self.found = None
            _, dep, q = self.look("공구 찾는 중")
            try:
                self.aim(dep, q)
            except Stop as e:
                log.info(f"{e}")
                if self.ask("  공구를 다시 놓고 Enter = 다시 찾기, q = 끝내기: ", "다시 놓아 주세요") in ("q", "ㅂ"):
                    self.back_to(HOME, "이동: 홈포즈로")
                    return
                continue
            answer = self.ask("  Enter = 집기, r = 다시 찾기, q = 끝내기: ", "잡을 곳을 보세요")
            if answer in ("q", "ㅂ"):
                self.back_to(HOME, "이동: 홈포즈로")
                return
            if not answer:
                break
        held = self.pick_up()
        self.back_to(self.watching, "이동: 볼 자리로")
        self.hang_up(held)
        self.found = None
        self.back_to(HOME, "이동: 홈포즈로")
        log.info("다 끝났습니다. 홈포즈에 있습니다.")


def main():
    parser = argparse.ArgumentParser(prog="board_return", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("hook", nargs="?", default="A3")
    parser.add_argument("--roi", type=lambda s: tuple(int(v) for v in s.split(",")), default=ROI)
    parser.add_argument("--web", action="store_true")
    a = parser.parse_args()
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    p = Return(settings.load())
    p.roi = a.roi
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web()
        p.check(a.hook) if a.what == "check" else p.run(a.hook)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
