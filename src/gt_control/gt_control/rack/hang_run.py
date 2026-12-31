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

from gt_control.common import settings
from gt_control.rack import hang
from gt_control.common.auto_calib import forward
from gt_control.common.grasp import THIN, grip_height, tcp_height, tip_length
from gt_control.common.posture import candidates, follow
from gt_control.common.robot import Robot, Ros, Stop
from gt_control.common.space import between
from gt_control.common.tool_shoot import HOME, TIP
from gt_vision.grasp import SQUEEZE

log = get_logger("hang_run")
ABOVE = 100.0                 # 집을 높이보다 이만큼 위에서 똑바로 내려가고, 집은 뒤 이만큼 든다
JOINT, LINE = 15.0, 40.0      # 관절 이동 속도(도/초), 곧은 이동 속도(mm/초)
WRONG = 2.0                   # 멈춘 자리가 계산과 이만큼 다르면 그만둔다
PUSH = 20.0                   # 평소보다 이만큼(N) 더 밀리면 멈춘다
DEEP = 5.0                    # 받침 위의 얇은 공구는 윗면에서 이만큼 내려가 문다
SIDE = 2.0                    # 거는 점이 손의 가운데에서 옆으로 벗어나도 되는 거리


class Move(NamedTuple):
    name: str
    path: np.ndarray          # 지나는 관절각들
    straight: bool            # path의 자세들을 그대로 따라가는지. 아니면 끝 자세로 한 번에 간다
    width: float = None       # 도착한 뒤 손가락을 이 폭으로. None이면 그대로


def grab(tool, at, head, table, table_width, now, rest=0.0):
    """[(집기 위에서의 관절각, 집을 때의 관절각, 잡은 거리를 넣은 공구, 카메라가 위인지)]. 안 되면 Stop"""
    way = np.array([np.cos(np.radians(head)), np.sin(np.radians(head))])
    x, y = np.array(at) - way * tool["grip"]
    if rest < 0:
        raise Stop("받침 높이는 0보다 커야 합니다.")
    if rest:                                                 # 받침이 양 끝에만 있어 손가락은 공구 옆으로 내려갈 수 있다
        bite = max(tool["thick"] / 2, min(DEEP, tool["thick"]))
        z = max(table + rest + tool["thick"] - bite + tip_length(tool["width"], table_width), tcp_height(table + TIP, table_width, 0.0))
        if z - tip_length(tool["width"], table_width) > table + rest + tool["thick"] - THIN:
            raise Stop("받침이 낮아 얕게 물립니다. 받침을 더 높여 주세요.")
    else:
        got = grip_height(table + TIP, table_width, tool["width"], max(tool["width"] - SQUEEZE, 0.0), tool["thick"])
        z = got and got[0]
    if z is None:
        raise Stop(f"두께가 {tool['thick']:.0f}mm라, 바닥에 닿지 않고는 잡을 수 없습니다. 공구 양 끝에 받침을 두고 --rest로 높이를 적어 주세요.")
    spot = np.array([*at, table + rest + tool["thick"] / 2])
    out, why = [], "팔이 닿지 않음"
    for _, _, above, low, no in candidates(x, y, head + 90, table, now, (0,), z - TIP - table, ABOVE):
        if no:
            why = no
            continue
        held, up, side = hang.carry(low, spot, tool)
        if abs(side) < SIDE:
            out.append((above, low, held, up))
    if not out:
        raise Stop(f"그 자리의 공구를 집을 수 없습니다({why}).")
    return out


def plan(tool, hooks, rack, at, head, table, table_width, now=HOME, others=(), rest=0.0):
    """([Move], 설명). 카메라가 위인 길과 아래인 길에서 팔이 가장 덜 도는 것을 하나씩 찾아 견준다(hang.easier)."""
    reasons, found = [], {}
    ways = grab(tool, at, head, table, table_width, now, rest)
    for up in (True, False):
        best = None
        for above, low, held, flip in ways:
            if flip != up:
                continue
            go = between(now, np.add(now, above - np.array(now, float)))
            sticks, wide = hang.rods(rack), tool["width"] + hang.OPEN
            if any(hang.cramped(q, wide, rack, table, sticks, others) for q in go):
                reasons.append("공구까지 가는 길에 팔의 여유가 없음")
                continue
            steps, how = hang.plan(held, hooks, rack, table, now=above, flips=(flip,), others=others)
            if steps is None:
                reasons.append(how)
                continue
            back = between(steps[-1].q, HOME)
            done = [*others, hang.hung(held, hooks, rack)]
            if any(hang.cramped(q, wide, rack, table, sticks, done) for q in back):
                reasons.append("걸고 돌아오는 길에 팔의 여유가 없음")
                continue
            cost = hang.travel(go) + hang.travel([s.q for s in steps]) + hang.travel(back)
            if best is None or cost < best[0]:
                best = cost, go, above, low, steps, back, how
        found[up] = best
    if found[True] or found[False]:
        up = found[True] is not None
        if up and found[False]:
            above, below = (hang.turned([*f[1], f[2], *(s.q for s in f[4]), *f[5]]) for f in (found[True], found[False]))
            up = not hang.easier(below, above)
        _, go, above, low, steps, back, how = found[up]
        wide = tool["width"] + hang.OPEN
        part = lambda name: np.array([s.q for s in steps if s.name == name])
        start, rest = part("후크 앞으로"), [part(n) for n in ("밀어 넣기", "내려 걸기", "놓고 빠지기")]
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

    from gt_control.common.robot import PREFIX
    client = ros.node.create_client(GetRobotSystem, PREFIX + "system/get_robot_system")
    if not client.wait_for_service(timeout_sec=5.0):
        return False
    wait = client.call_async(GetRobotSystem.Request())
    end = time.monotonic() + 3.0
    while not wait.done() and time.monotonic() < end:
        time.sleep(0.02)
    return wait.done() and wait.result().success and wait.result().robot_system == 1


def choose(name, numbers, scene, hung=()):
    """(공구, 후크들, 걸이판, 걸려 있는 공구들, 여유). 목적지와 hung 모두 왼쪽부터 센 번호, DB id, 이름을 받는다."""
    rack, tools = hang.load(scene)
    order = sorted(rack.hooks, key=lambda h: [int(n) for n in re.findall(r"\d+", h[0])])       # 이름이 "2행 9-10열"이다
    index = {}
    for n, (label, _, _) in enumerate(order, 1):
        row, a, b = re.findall(r"\d+", label)
        index[label] = index[f"r{row}c{a}-{b}"] = n

    def resolve(values):
        return {v if type(v) is int else index.get(v, 0) for v in values}

    numbers = resolve(numbers)
    if name not in tools or not all(1 <= n <= len(order) for n in numbers):
        raise Stop(f"공구는 {', '.join(tools)}, 후크는 1~{len(order)}번입니다.")
    hooks = [order[n - 1] for n in sorted(numbers)]
    if len(hooks) != (2 if tools[name]["way"] == "head" else 1):
        raise Stop("구멍에 끼우거나 손잡이 사이로 거는 공구는 후크 하나, 머리를 얹는 공구는 두 개를 적으세요.")
    fit = hang.fit(tools[name], hooks)
    if not fit.ok:
        raise Stop(f"그 후크에는 걸 수 없습니다({fit.why}).")
    others = []
    for other, values in hung:
        nos = resolve(values)
        if other not in tools or not all(1 <= n <= len(order) for n in nos) or len(nos) != (2 if tools[other]["way"] == "head" else 1):
            raise Stop(f"걸려 있는 공구를 알 수 없습니다: {other} {values}")
        if nos & numbers:
            raise Stop(f"{min(nos & numbers)}번 후크에는 이미 {other}가 걸려 있습니다.")
        others.append(hang.hung(tools[other], [order[n - 1] for n in sorted(nos)], rack))
    return tools[name], hooks, rack, others, fit.margin


def prepare(name, numbers, at, head, scene, now=HOME, rest=0.0, hung=()):
    cfg = settings.load()
    tool, hooks, rack, others, margin = choose(name, numbers, scene, hung)
    moves, how = plan(tool, hooks, rack, at, head, cfg["table_z"] - TIP, cfg["table_width"], now, others, rest)
    return moves, f"여유 ±{margin:.1f}mm, {how}"


def scene_dir(name=""):
    """docs/scene 폴더. name이 layout1처럼 그 안의 배치 이름이면 그 폴더"""
    if name and os.path.isdir(name):
        return name
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../docs/scene")
    return os.path.join(here if os.path.isdir(here) else "docs/scene", name)


def hung_option(parser):
    parser.add_argument("--hung", nargs="+", action="append", default=[], metavar=("공구", "번호"), help="이미 걸려 있는 공구와 후크 번호. 여러 번 적을 수 있다")


def read_hung(parser, a):
    if any(not n.isdigit() for _, *nos in a.hung for n in nos):
        parser.error("--hung은 'hammer 2 3'처럼 적으세요.")
    return [(tool, [int(n) for n in nos]) for tool, *nos in a.hung]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="+", type=int)
    parser.add_argument("--at", nargs=3, type=float, required=True, metavar=("X", "Y", "방향"))
    parser.add_argument("--rest", type=float, default=0.0, help="공구를 받친 높이(mm). 받침은 양 끝에만 두고 손잡이 가운데는 비운다")
    hung_option(parser)
    parser.add_argument("--move", action="store_true")
    parser.add_argument("--scene", default=scene_dir())
    a = parser.parse_args()
    hung = read_hung(parser, a)
    if not a.move:
        moves, how = prepare(a.tool, a.hooks, a.at[:2], a.at[2], a.scene, rest=a.rest, hung=hung)
        log.info(how)
        for m in moves:
            log.info(f"{m.name}: 관절 {np.abs(m.path[-1] - m.path[0]).round().astype(int).tolist()}")
        return None
    ros = Ros()
    try:
        if not is_virtual(ros):
            raise Stop("가상 로봇이 아닙니다. 실제 로봇에서는 카메라로 확인하는 단계가 생길 때까지 움직이지 않습니다.")
        robot = Robot(ros)
        moves, how = prepare(a.tool, a.hooks, a.at[:2], a.at[2], a.scene, robot.posj(), a.rest, hung)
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
