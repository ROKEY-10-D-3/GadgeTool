#!/usr/bin/env python3
"""
두산 가상 모드(에뮬레이터)에서 걸이 빼기·걸기 순서를 실제로 움직여 본다. 실제 로봇에서는 실행되지 않는다.

  ros2 launch m0609_rg2_bringup bringup.launch.py mode:=virtual host:=127.0.0.1 port:=12345 model:=m0609   (sodvir)
  ros2 run gt_control board_sim            망치(A3)
  ros2 run gt_control board_sim A3 R1      여러 걸이 차례로

다른 것과 부딪히지 않게 늘 왔던 길로 돌아간다.
  홈 ↔ 보드 앞(잡을 곳 100mm 앞): 같은 두 관절각 사이의 관절 이동이라 갈 때와 올 때 경로가 같다
  보드 앞 ↔ 걸이: 직선 이동. 빼고 나면 보드 앞으로 돌아온 뒤 홈으로 간다
  홈 → 보드 앞 → 잡기 → 들기 → 빼기 → 보드 앞 → 홈 → 보드 앞 → 빼낸 자리 → 밀어 넣기 → 내려 걸기 → 보드 앞 → 홈
에뮬레이터에는 그리퍼가 없으므로 벌리기·닫기는 글로만 남긴다.
"""
import subprocess
import sys
import time

import numpy as np
from rclpy.logging import get_logger

from gt_control.rack import board as bd
from gt_control.common.robot import OK_STATES, STATE_NAMES, Robot, Ros, Stop

log = get_logger("board_sim")
EMULATOR = "dsr01_emulator"     # m0609_rg2_bringup virtual 모드가 띄우는 컨테이너
TCP_LENGTH = 208.4              # GripperDA_v1: 플랜지에서 TCP까지 (auto_calib과 같은 값)
SPEED, TURN = 100.0, 30.0       # 가상이라 실제보다 빠르게 (mm/s, deg/s)
HOME = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]   # 두산 기본 홈. 실제 로봇에서는 실행할 때의 자세를 홈으로 쓴다
JOINT_SPEED = 30.0              # 관절 이동 (deg/s)
ARRIVE = 5.0                    # 목표와 이보다 멀면 못 간 것으로 본다(mm). 닿지 않는 곳은 에뮬레이터가 오류 없이 그냥 멈춰 있다


def emulator_running():
    try:
        out = subprocess.run(["docker", "ps", "--filter", f"name=^{EMULATOR}$", "--format", "{{.Names}}"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return EMULATOR in out.split()


class Sim:
    def __init__(self, robot, board):
        self.robot, self.board = robot, board
        tool = np.eye(4)
        tool[2, 3] = TCP_LENGTH
        # 에뮬레이터의 플랜지 위치 서비스는 각도를 다른 기준으로 줘서 tcp_offset()을 쓸 수 없다. 이름으로 정한다.
        name = robot.tcp()
        if name == "":
            current = np.eye(4)                          # TCP 없음 = 플랜지
        elif name == "GripperDA_v1":
            current = tool
        else:
            raise Stop(f"TCP가 '{name}'입니다. 없음이나 GripperDA_v1일 때만 실행합니다.")
        # GripperDA_v1 기준 자세 -> 지금 걸린 TCP 기준 자세
        self.convert = np.linalg.inv(tool) @ current
        log.info(f"로봇의 현재 TCP '{name or '(없음: 플랜지)'}'. GripperDA_v1(208.4mm) 기준 자세를 바꿔 보냅니다.")

    def command(self, pose):
        return bd.mat_to_pose(bd.pose_to_mat(pose) @ self.convert, pose)

    def actual(self):
        """로봇이 알려 준 위치를 GripperDA_v1 기준으로"""
        return bd.mat_to_pose(bd.pose_to_mat(self.robot.posx()) @ np.linalg.inv(self.convert))

    def wait(self, what, limit=60.0):
        t0 = time.monotonic()
        time.sleep(0.3)
        while self.robot.busy():
            s = self.robot.state()
            if s not in OK_STATES:
                raise Stop(f"{what} 중 로봇 상태가 '{STATE_NAMES.get(s, s)}'가 됐습니다.")
            if time.monotonic() - t0 > limit:
                self.robot.stop()
                raise Stop(f"{what}이 {limit:.0f}초 안에 끝나지 않았습니다.")
            time.sleep(0.1)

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

    def run_steps(self, title, steps):
        worst = 0.0
        for name, note, pose, grip in steps:
            self.robot.start_line(self.command(pose), SPEED, TURN)
            self.wait(f"{title}/{name}")
            err = float(np.linalg.norm(np.subtract(self.actual()[:3], pose[:3])))
            worst = max(worst, err)
            if err > ARRIVE:
                raise Stop(f"{title}/{name}({note})에 가지 못했습니다. 목표와 {err:.0f}mm. 팔이 닿지 않는 곳일 수 있습니다.")
            g = {"open": " → (시뮬) 그리퍼 벌림", "close": " → (시뮬) 그리퍼 닫음"}.get(grip, "")
            log.info(f"  {title} {name:8s} {note:22s} 도착, 목표와 {err:.1f}mm{g}")
        return worst


def main(names):
    if not emulator_running():
        raise Stop(f"에뮬레이터 컨테이너 '{EMULATOR}'가 없습니다. 이 프로그램은 가상 모드에서만 움직입니다.")
    board = bd.Board(bd.load())
    for n in names:
        if n not in board.hooks:
            raise Stop(f"걸이 '{n}'이 설정에 없습니다. 있는 것: {', '.join(board.hooks)}")
    ros = Ros()
    try:
        robot = Robot(ros)
        s = robot.state()
        if s not in OK_STATES:
            raise Stop(f"로봇 상태가 '{STATE_NAMES.get(s, s)}'입니다.")
        robot.set_mode(1)                                # 자동 모드여야 움직임 명령을 받는다
        sim = Sim(robot, board)
        home = HOME
        log.info(f"홈으로 갑니다: 관절 {home}")
        sim.joint_to(home, "홈")
        result = {}
        for n in names:
            h = board.hooks[n]
            pick, hang = board.pick_steps(n), board.hang_steps(n)
            front = pick[0][2]                                   # 보드 앞. 홈과 오가는 유일한 자세
            try:
                q_front = board.joints(front, n)
                if q_front is None:
                    raise Stop("보드 앞 자세의 관절각을 찾지 못했습니다. 팔이 닿지 않는 곳일 수 있습니다.")
                log.info(f"[{n}] {h['tool']} 집으러 가기 (빈손, 그리퍼 벌림)")
                sim.joint_to(q_front, "홈 → 보드 앞", front)
                worst = sim.run_steps("빼기", pick[1:] + [("back", "보드 앞으로", front, None)])
                log.info(f"[{n}] {h['tool']} 든 채 왔던 길로 홈")
                sim.joint_to(home, "보드 앞 → 홈")
                log.info(f"[{n}] {h['tool']} 걸러 가기 (같은 길)")
                sim.joint_to(q_front, "홈 → 보드 앞", front)
                worst = max(worst, sim.run_steps("걸기", hang))   # 빼낸 자리 → 밀어 넣기 → 내려 걸기 → 보드 앞
                sim.joint_to(home, "보드 앞 → 홈")
                result[n] = f"성공 (직선 구간 목표와 최대 {worst:.1f}mm)"
            except Stop as e:
                result[n] = f"실패: {e}"
                robot.stop()
                sim.joint_to(home, "홈으로 복귀")
        log.info("결과 (가상 모드):")
        for n, r in result.items():
            log.info(f"  {n} {board.hooks[n]['tool']}: {r}")
        return 0 if all(r.startswith("성공") for r in result.values()) else 1
    finally:
        ros.close()


def cli():
    try:
        sys.exit(main(sys.argv[1:] or ["A3"]))
    except Stop as e:
        log.error(str(e))
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    cli()
