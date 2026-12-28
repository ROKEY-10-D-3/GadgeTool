"""책상에 누운 공구를 집어 후크에 건다. 지금은 가상 로봇에서만 움직인다(docs/hang.md). 길이는 mm, 각도는 도.

  ros2 run gt_control hang_run hammer 2 3 --at 420 60 90            계산만 한다. 로봇에 연결하지 않는다
  ros2 run gt_control hang_run hammer 2 3 --at 420 60 90 --move     가상 로봇을 움직인다

번호는 걸이판을 마주 봤을 때 왼쪽부터 센 후크다. --at은 거는 점(구멍 가운데나 머리 밑면)의 x, y와 머리 쪽 방향이다.
카메라가 위로 가게 걸려면 집을 때 카메라가 머리 쪽에 있어야 한다. 공구 머리가 걸이판 쪽을 보고 놓여 있으면
빈손일 때 손목을 돌려 두고, 든 채로는 거의 돌지 않는다. 반대로 놓여 있으면 든 채로 반 바퀴 돌 수밖에 없다."""
import argparse
import os
import re
import time
from typing import NamedTuple

import numpy as np
from rclpy.logging import get_logger

from gt_control import hang, settings
from gt_control.auto_calib import forward
from gt_control.grasp import middle_height
from gt_control.posture import candidates, follow
from gt_control.robot import Robot, Ros, Stop
from gt_control.space import between
from gt_control.tool_shoot import HOME, TIP

log = get_logger("hang_run")
ABOVE = 100.0                 # 집을 높이보다 이만큼 위에서 똑바로 내려가고, 집은 뒤 이만큼 든다
JOINT, LINE = 15.0, 40.0      # 관절 이동 속도(도/초), 곧은 이동 속도(mm/초)
OPEN = 12.0                   # 공구 폭보다 이만큼 더 벌린다
WRONG = 2.0                   # 멈춘 자리가 계산과 이만큼 다르면 그만둔다
PUSH = 20.0                   # 평소보다 이만큼(N) 더 밀리면 멈춘다
SIDE = 2.0                    # 거는 점이 손의 가운데에서 옆으로 벗어나도 되는 거리


class Move(NamedTuple):
    name: str
    path: np.ndarray          # 지나는 관절각들
    straight: bool            # path의 자세들을 그대로 따라가는지. 아니면 끝 자세로 한 번에 간다
    width: float = None       # 도착한 뒤 손가락을 이 폭으로. None이면 그대로


def grab(tool, at, head, table, table_width, now):
    """[(집기 위에서의 관절각, 집을 때의 관절각, 잡은 거리를 넣은 공구, 카메라가 위인지)]. 안 되면 Stop"""
    way = np.array([np.cos(np.radians(head)), np.sin(np.radians(head))])
    x, y = np.array(at) - way * tool["grip"]
    got = middle_height(table + TIP, table_width, tool["width"], tool["thick"])
    if got is None:
        raise Stop(f"두께가 {tool['thick']:.0f}mm라, 바닥에 닿지 않고는 잡을 수 없습니다. 받침 위에 올려 주세요.")
    spot = np.array([*at, table + tool["thick"] / 2])
    out, why = [], "팔이 닿지 않음"
    for _, _, above, low, no in candidates(x, y, head + 90, table, now, (0,), got[0] - TIP - table, ABOVE):
        if no:
            why = no
            continue
        held, up, side = hang.carry(low, spot, tool)
        if abs(side) < SIDE:
            out.append((above, low, held, up))
    if not out:
        raise Stop(f"그 자리의 공구를 집을 수 없습니다({why}).")
    return out


def plan(tool, hooks, rack, at, head, table, table_width, now=HOME, others=()):
    """([Move], 설명). 카메라가 위로 가는 길부터 찾고, 그 가운데 팔이 가장 덜 도는 것을 고른다."""
    reasons = []
    ways = grab(tool, at, head, table, table_width, now)
    for up in (True, False):
        best = None
        for above, low, held, flip in ways:
            if flip != up:
                continue
            go = between(now, np.add(now, above - np.array(now, float)))
            if min(hang.gap(q, rack, hang.rods(rack)) for q in go) < hang.CLOSE or min(hang.floor_gap(q, table) for q in go) < hang.FLOOR:
                reasons.append("공구까지 가는 길에 팔의 여유가 없음")
                continue
            steps, how = hang.plan(held, hooks, rack, table, now=above, flips=(flip,), others=others)
            if steps is None:
                reasons.append(how)
                continue
            back = between(steps[-1].q, HOME)
            done = [*others, hang.hung(held, hooks, rack)]
            if min(hang.gap(q, rack, np.concatenate([hang.rods(rack), *[P for P, _ in done]])) for q in back) < hang.CLOSE:
                reasons.append("걸고 돌아오는 길에 팔의 여유가 없음")
                continue
            cost = hang.travel(go) + hang.travel([s.q for s in steps]) + hang.travel(back)
            if best is None or cost < best[0]:
                best = cost, go, above, low, steps, back, how
        if best:
            _, go, above, low, steps, back, how = best
            part = lambda name: np.array([s.q for s in steps if s.name == name])
            start, rest = part("후크 앞으로"), [part(n) for n in ("밀어 넣기", "내려 걸기", "놓고 빠지기")]
            wide = tool["width"] + OPEN
            down = straight(above, low)
            moves = [Move("공구 위로", go, False, wide), Move("내려가 집기", down, True, 0.0), Move("들기", down[::-1], True),
                     Move("후크 앞으로", start, False)]
            last = start[-1:]
            for name, path in zip(("막대를 따라 밀어 넣기", "내려 걸기", "놓고 뒤로 빠지기"), rest):
                moves.append(Move(name, np.concatenate([last, path]), True, wide if name == "내려 걸기" else None))
                last = path[-1:]
            return moves + [Move("홈포즈로", back, False)], how
    raise Stop(f"걸 수 있는 길이 없습니다({max(set(reasons), key=reasons.count) if reasons else '팔이 닿지 않음'}).")


def straight(a, b):
    """손끝이 a에서 b까지 곧게 가는 관절각들. 두 자세의 손 방향은 같다."""
    A, B = forward(a)[-1], forward(b)[-1]
    poses = []
    for t in np.linspace(0, 1, max(2, int(np.linalg.norm(B[:3, 3] - A[:3, 3]) / 5) + 1))[1:]:
        T = A.copy()
        T[:3, 3] += (B[:3, 3] - A[:3, 3]) * t
        poses.append(T)
    path = follow(a, poses)
    if path is None or np.abs(path[-1] - b).max() > 0.5:
        raise Stop("곧게 내려가는 길이 끊깁니다.")
    return path


class Runner:
    def __init__(self, robot, gripper):
        self.robot, self.gripper, self.trail, self.worst = robot, gripper, [], 0.0

    def go(self, move):
        goal = move.path[-1]
        if move.straight:
            hand = np.array([forward(q)[-1][:3, 3] for q in move.path])
            seconds = max(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum() / LINE, np.abs(np.diff(move.path, axis=0)).sum(0).max() / JOINT) + 1.0
            if np.abs(self.robot.posj() - move.path[0]).max() > 0.5:
                raise Stop(f"{move.name}: 출발할 자리가 계산과 다릅니다.")
            self.watch(lambda: self.robot.start_spline(move.path[1:], seconds), goal, move.name, seconds)
        else:
            seconds = np.abs(self.robot.posj() - goal).max() / JOINT + 1.0
            self.watch(lambda: self.robot.start_joint(goal, JOINT), goal, move.name, seconds)
        if move.width is not None:
            self.gripper.move(move.width, 20)

    def watch(self, start, goal, name, seconds):
        """끝날 때까지 상태와 힘을 본다. 이상하면 멈춘다."""
        base, begin = self.robot.push(), time.monotonic()
        try:
            start()
            time.sleep(0.1)
            while self.robot.busy():
                if self.robot.state() not in (1, 2):
                    raise Stop("로봇 상태가 바뀌어 멈췄습니다.")
                if np.linalg.norm(self.robot.push() - base) > PUSH:
                    raise Stop("평소보다 큰 힘이 걸렸습니다.")
                if time.monotonic() - begin > seconds * 2 + 10:
                    raise Stop("이동이 예상보다 오래 걸립니다.")
                self.trail.append((name, self.robot.posj()))
                time.sleep(0.05)
        except BaseException:
            self.robot.stop()
            raise
        now = self.robot.posj()
        self.trail.append((name, now))
        wrong = np.linalg.norm(forward(now)[-1][:3, 3] - forward(goal)[-1][:3, 3])
        self.worst = max(self.worst, float(wrong))
        if wrong > WRONG or np.abs(now - goal).max() > 2.0:
            raise Stop(f"{name}: 멈춘 자리가 계산과 다릅니다({wrong:.1f}mm, 관절 {np.abs(now - goal).max():.1f}도).")

    def run(self, moves):
        self.robot.set_mode(1)
        for move in moves:
            log.info(move.name)
            self.go(move)


class NoGripper:
    """가상 모드에는 그리퍼가 없어 기다리기만 한다."""
    def move(self, width, force):
        log.info(f"그리퍼 흉내: {width:.0f}mm")
        time.sleep(0.3)


def is_virtual(ros):
    """두산 제어기가 가상 모드인지. 모르면 실제 로봇으로 본다."""
    from dsr_msgs2.srv import GetRobotSystem

    from gt_control.robot import PREFIX
    client = ros.node.create_client(GetRobotSystem, PREFIX + "system/get_robot_system")
    if not client.wait_for_service(timeout_sec=5.0):
        return False
    wait = client.call_async(GetRobotSystem.Request())
    end = time.monotonic() + 3.0
    while not wait.done() and time.monotonic() < end:
        time.sleep(0.02)
    return wait.done() and wait.result().success and wait.result().robot_system == 1


def prepare(name, numbers, at, head, scene, now=HOME):
    cfg = settings.load()
    rack, tools = hang.load(scene)
    order = sorted(rack.hooks, key=lambda h: [int(n) for n in re.findall(r"\d+", h[0])])       # 이름이 "3행 10-11열"이다
    if name not in tools or not all(1 <= n <= len(order) for n in numbers):
        raise Stop(f"공구는 {', '.join(tools)}, 후크는 1~{len(order)}번입니다.")
    hooks = [order[n - 1] for n in sorted(set(numbers))]
    if len(hooks) != (1 if tools[name]["way"] == "hole" else 2):
        raise Stop("구멍에 끼우는 공구는 후크 하나, 머리를 얹는 공구는 두 개를 적으세요.")
    fit = hang.fit(tools[name], hooks)
    if not fit.ok:
        raise Stop(f"그 후크에는 걸 수 없습니다({fit.why}).")
    moves, how = plan(tools[name], hooks, rack, at, head, cfg["table_z"] - TIP, cfg["table_width"], now)
    return moves, f"여유 ±{fit.margin:.1f}mm, {how}"


def main():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../docs/scene")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="+", type=int)
    parser.add_argument("--at", nargs=3, type=float, required=True, metavar=("X", "Y", "방향"))
    parser.add_argument("--move", action="store_true")
    parser.add_argument("--scene", default=here if os.path.isdir(here) else "docs/scene")
    a = parser.parse_args()
    if not a.move:
        moves, how = prepare(a.tool, a.hooks, a.at[:2], a.at[2], a.scene)
        log.info(how)
        for m in moves:
            log.info(f"{m.name}: 관절 {np.abs(m.path[-1] - m.path[0]).round().astype(int).tolist()}")
        return None
    ros = Ros()
    try:
        if not is_virtual(ros):
            raise Stop("가상 로봇이 아닙니다. 실제 로봇에서는 카메라로 확인하는 단계가 생길 때까지 움직이지 않습니다.")
        robot = Robot(ros)
        moves, how = prepare(a.tool, a.hooks, a.at[:2], a.at[2], a.scene, robot.posj())
        log.info(how)
        runner = Runner(robot, NoGripper())
        runner.run(moves)
        log.info(f"끝. 멈춘 자리와 계산의 차이는 가장 클 때 {runner.worst:.2f}mm")
        return runner
    finally:
        ros.close()


def cli():
    try:
        main()
    except Stop as why:
        log.error(str(why))
        raise SystemExit(1) from why


if __name__ == "__main__":
    cli()
