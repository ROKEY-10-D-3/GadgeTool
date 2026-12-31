#!/usr/bin/env python3
"""
걸이에서 공구를 빼서 홈으로 가져오고, Enter를 누르면 다시 건다. (두산 M0609 + RG2, ROS_DOMAIN_ID=70)

  ros2 run gt_control board_run check            연결, TCP, 경로만 확인한다. 로봇을 움직이지 않는다.
  ros2 run gt_control board_run run --no-gripper 그리퍼는 그대로 두고 경로만 움직인다. 처음 한 번은 이것부터.
  ros2 run gt_control board_run run              실제로 잡고 빼고 다시 건다.
  ros2 run gt_control board_run hang             공구를 이미 잡고 있을 때 다시 걸기(2단계)만 한다.
                                                 그리퍼를 벌리지 않고 시작하며, 지금 자세가 홈이 된다.
  (걸이를 고르려면 맨 뒤에 이름을 준다. 기본은 A3 망치)

roboton을 먼저 켜고, 펜던트에서 TCP를 GripperDA_v1로 둔다. 실행할 때 팔이 있던 자세가 홈이다.
1단계: 홈 → 공구 앞 → 잡기 → 들기 → 빼기 → 공구 앞 → 홈. 여기서 멈춘다.
2단계(Enter): 홈 → 공구 앞 → 빼낸 자리 → 밀어 넣기 → 내려 걸기 → 공구 앞 → 홈.
홈과 공구 앞은 늘 같은 관절 경로로 오가므로 갈 때와 올 때 길이 같다.
비상정지 버튼을 잡은 사람이 옆에서 실행한다. Ctrl+C = 정지.
"""
import sys
import time

import numpy as np
from rclpy.logging import get_logger

from gt_control.rack import board as bd
from gt_control.rack.board_sim import ARRIVE, Sim, emulator_running
from gt_control.common.robot import OK_STATES, STATE_NAMES, Gripper, Robot, Ros, Stop

log = get_logger("board_run")
SPEED, TURN = 30.0, 10.0      # 직선 이동 (mm/s, deg/s). 실기라 느리게
JOINT_SPEED = 15.0            # 관절 이동 (deg/s)
PUSH_LIMIT = 20.0             # 움직이는 중 이만큼(N) 힘이 바뀌면 부딪힌 것으로 보고 멈춘다 (auto_calib과 같은 값)
OPEN, OPEN_FORCE = 70.0, 100  # 벌릴 폭(mm), 힘(0.1N 단위)
CLOSE_FORCE = 400             # 잡는 힘(0.1N 단위, 400 = 40N). 모든 공구를 40N으로 잡는다
HELD = (5.0, 60.0)            # 잡은 뒤 손가락 폭이 이 범위여야 공구를 잡은 것


class Run(Sim):
    def __init__(self, robot, board, gripper):
        super().__init__(robot, board)
        self.gripper = gripper

    def wait(self, what, limit=None):
        """움직임이 끝날 때까지. 상태가 나빠지거나 힘이 크게 바뀌면 멈춘다."""
        t0, base = time.monotonic(), self.robot.push()
        time.sleep(0.3)
        while self.robot.busy():
            s = self.robot.state()
            if s not in OK_STATES:
                raise Stop(f"{what} 중 로봇 상태가 '{STATE_NAMES.get(s, s)}'가 됐습니다.")
            push = float(np.linalg.norm(self.robot.push() - base))
            if push > PUSH_LIMIT:
                self.robot.stop()
                raise Stop(f"{what} 중 힘이 {push:.0f}N 바뀌어 멈췄습니다. 어딘가에 부딪혔을 수 있습니다.")
            if time.monotonic() - t0 > (limit or 90.0):
                self.robot.stop()
                raise Stop(f"{what}이 끝나지 않아 멈췄습니다.")
            time.sleep(0.05)

    def joint_to(self, q, what, pose=None):
        self.robot.start_joint(q, JOINT_SPEED)
        self.wait(what)
        err = float(np.abs(self.robot.posj() - np.asarray(q)).max())
        if err > 0.5:
            raise Stop(f"{what}: 관절 목표와 {err:.1f}도 다릅니다.")
        if pose is not None:
            d = float(np.linalg.norm(np.subtract(self.actual()[:3], pose[:3])))
            if d > ARRIVE:
                raise Stop(f"{what}: 도착했지만 계산한 위치와 {d:.0f}mm 다릅니다.")
        log.info(f"  {what} 도착")

    def line_to(self, pose, what):
        self.robot.start_line(self.command(pose), SPEED, TURN)
        self.wait(what)
        d = float(np.linalg.norm(np.subtract(self.actual()[:3], pose[:3])))
        if d > ARRIVE:
            raise Stop(f"{what}: 목표와 {d:.0f}mm 떨어져 있습니다. 팔이 닿지 않거나 막혔을 수 있습니다.")
        log.info(f"  {what} 도착 (목표와 {d:.1f}mm)")

    def grip(self, action):
        if self.gripper is None:
            log.info(f"  (그리퍼 없이 실행 중: {'벌리기' if action == 'open' else '잡기'} 건너뜀)")
            return
        width, force = (OPEN, OPEN_FORCE) if action == "open" else (0.0, CLOSE_FORCE)
        self.gripper.command(width, force)
        t0, last = time.monotonic(), []
        while time.monotonic() - t0 < 8:
            last = (last + [self.gripper.width()])[-5:]
            if len(last) == 5 and max(last) - min(last) < 0.2:
                break
            time.sleep(0.1)
        else:
            raise Stop("그리퍼가 멈추지 않습니다.")
        w = last[-1]
        if action == "open" and abs(w - OPEN) > 3:
            raise Stop(f"손가락이 {OPEN:.0f}mm로 벌어지지 않았습니다 (지금 {w:.0f}mm).")
        if action == "close" and not HELD[0] <= w <= HELD[1]:
            raise Stop(f"잡은 뒤 손가락 폭이 {w:.1f}mm입니다. 공구를 잡지 못한 것 같습니다.")
        log.info(f"  그리퍼 {'벌림' if action == 'open' else '잡음'}: 폭 {w:.1f}mm")

    def stage(self, title, seq):
        log.info(title)
        for kind, target, what, grip in seq:
            if kind == "joint":
                self.joint_to(target[0], what, target[1])
            else:
                self.line_to(target, what)
            if grip:
                self.grip(grip)


def plan(board, name, home):
    """(공구 앞 관절각, 1단계, 2단계)"""
    pick, hang = board.pick_steps(name), board.hang_steps(name)
    front = pick[0][2]
    q_front = board.joints(front, name)
    if q_front is None:
        raise Stop("공구 앞 자세의 관절각을 찾지 못했습니다. 팔이 닿지 않는 곳일 수 있습니다.")
    stage1 = [("joint", (q_front, front), "홈 → 공구 앞", None)]
    stage1 += [("line", p, f"{note}", g) for _, note, p, g in pick[1:]]
    stage1 += [("line", front, "공구 앞으로", None), ("joint", (home, None), "공구 앞 → 홈", None)]
    stage2 = [("joint", (q_front, front), "홈 → 공구 앞", None)]
    stage2 += [("line", p, f"{note}", g) for _, note, p, g in hang]
    stage2 += [("joint", (home, None), "공구 앞 → 홈", None)]
    return q_front, stage1, stage2


def hang_only(robot, board, gripper, tool, q_front, home, stage2):
    """잡고 있는 공구를 다시 건다. 그리퍼는 걸고 난 뒤에만 벌린다."""
    if gripper is not None:
        w = gripper.width()
        if not HELD[0] <= w <= HELD[1]:
            raise Stop(f"손가락 폭이 {w:.1f}mm입니다. 공구를 잡고 있지 않은 것 같아 시작하지 않습니다.")
        log.info(f"지금 손가락 폭 {w:.1f}mm: 공구를 잡고 있는 것으로 봅니다.")
    turn = float(np.abs(np.subtract(q_front, home)).max())
    log.info(f"첫 이동은 지금 자세 → 공구 앞 관절 이동입니다 (관절이 최대 {turn:.0f}도 돈다).")
    log.info("잡은 위치가 우리가 잰 망치 잡을 곳(머리 바로 아래 손잡이)과 다르면 걸리는 높이가 달라집니다.")
    log.info("이제 로봇이 움직입니다. 보드와 팔 둘레에서 손을 치우고 비상정지 버튼을 잡으세요.")
    if input("다시 걸기를 시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
        log.info("움직이지 않고 끝냅니다.")
        return 0
    robot.set_mode(1)
    run = Run(robot, board, gripper)
    try:
        run.stage(f"{tool} 다시 걸기", stage2)
    except (Stop, KeyboardInterrupt):
        robot.stop()
        raise
    log.info("다 끝났습니다. 처음 자세로 돌아왔습니다.")
    return 0


def main(args):
    mode = args[0] if args and args[0] in ("check", "run", "hang") else None
    if mode is None:
        print(__doc__)
        return 1
    rest = [a for a in args[1:] if not a.startswith("--")]
    name = rest[0] if rest else "A3"
    use_gripper = mode in ("run", "hang") and "--no-gripper" not in args
    board = bd.Board(bd.load())
    if name not in board.hooks:
        raise Stop(f"걸이 '{name}'이 설정에 없습니다. 있는 것: {', '.join(board.hooks)}")
    tool = board.hooks[name]["tool"]

    ros = Ros()
    try:
        robot = Robot(ros)
        s = robot.state()
        if s not in OK_STATES:
            raise Stop(f"로봇 상태가 '{STATE_NAMES.get(s, s)}'입니다. 펜던트를 확인하세요.")
        tcp = robot.tcp()
        if tcp == "" and not emulator_running():
            raise Stop("TCP가 비어 있습니다. 펜던트에서 GripperDA_v1을 선택하세요.")
        home = [float(v) for v in robot.posj()]
        q_front, stage1, stage2 = plan(board, name, home)
        turn = np.abs(np.subtract(q_front, home))
        log.info(f"걸이 {name} ({tool}), TCP '{tcp or '(없음: 에뮬레이터)'}', 그리퍼 {'사용' if use_gripper else '사용 안 함'}")
        log.info(f"홈(지금 자세): 관절 {np.round(home, 1).tolist()}")
        log.info(f"공구 앞: 관절 {np.round(q_front, 1).tolist()}  (관절이 최대 {turn.max():.0f}도 돈다, J{int(turn.argmax()) + 1})")
        log.info(f"직선 {SPEED:.0f}mm/s, 관절 {JOINT_SPEED:.0f}도/s, 힘이 {PUSH_LIMIT:.0f}N 바뀌면 멈춤")
        for i, (title, seq) in enumerate((("1단계", stage1), ("2단계", stage2)), 1):
            log.info(f"{title}: " + " → ".join(w for _, _, w, _ in seq))
        if mode == "check":
            log.info("확인만 했습니다. 로봇은 움직이지 않았습니다.")
            return 0

        gripper = Gripper() if use_gripper else None
        if mode == "hang":
            return hang_only(robot, board, gripper, tool, q_front, home, stage2)
        log.info("이제 로봇이 움직입니다. 보드와 팔 둘레에서 손을 치우고 비상정지 버튼을 잡으세요.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
            log.info("움직이지 않고 끝냅니다.")
            return 0
        robot.set_mode(1)
        run = Run(robot, board, gripper)
        try:
            run.grip("open")
            run.stage(f"1단계: {tool} 빼서 홈으로", stage1)
            log.info(f"{tool}을(를) 들고 홈에 왔습니다." if gripper else "1단계 경로를 끝내고 홈에 왔습니다.")
            if input("다시 걸려면 Enter, 여기서 끝내려면 q: ").strip().lower() == "q":
                if gripper:
                    input(f"손으로 {tool}을(를) 받을 준비가 되면 Enter (그리퍼를 엽니다): ")
                    run.grip("open")
                log.info("2단계는 하지 않고 끝냅니다.")
                return 0
            run.stage(f"2단계: {tool} 다시 걸기", stage2)
            log.info("다 끝났습니다. 홈에 있습니다.")
            return 0
        except (Stop, KeyboardInterrupt):
            robot.stop()
            raise
    finally:
        ros.close()


def cli():
    try:
        sys.exit(main(sys.argv[1:]))
    except Stop as e:
        log.error(str(e))
        log.error("로봇이 멈춘 자리를 확인하고, 펜던트로 안전한 곳으로 옮긴 뒤 다시 실행하세요.")
        sys.exit(1)
    except KeyboardInterrupt:
        log.warning("Ctrl+C로 멈췄습니다.")
        sys.exit(130)


if __name__ == "__main__":
    cli()
