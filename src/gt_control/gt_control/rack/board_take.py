"""걸린 공구를 빼서 책상에 내려놓는다. 길이는 mm, 각도는 도.

  ros2 run gt_control board_take check hammer 2 3 --hung wrench 1
  ros2 run gt_control board_take run wrench 1 --spot 420 60 -90

check는 홈포즈부터 계산만 한다. run은 실제로 움직인다. 처음 한 번 Enter, 그만두기 q.
--spot은 거는 점의 x, y와 머리 방향이다. 여러 번 적으면 앞에서부터 되는 자리를 찾는다.
"""
import argparse
import os
import signal
import time

import numpy as np
from rclpy.logging import get_logger
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from gt_control.common import grip, posture, settings
from gt_control.rack import hang
from gt_control.common.auto_calib import mat_to_pose
from gt_control.rack.board_return import LINE, Return, step_option
from gt_control.common.grasp import CLEAR, PAD
from gt_control.rack.hang_run import ABOVE, Move, choose, hung_option, read_hung, scene_dir
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.space import ARM, balls, between, body
from gt_control.pick.tool_pick import EMPTY, SLIP
from gt_control.common.tool_shoot import HOME, HOME_WRIST, TCP_LENGTH, TIP, Web
from gt_vision.grasp import SQUEEZE

log = get_logger("board_take")
SPOT = (450, 0, -90)        # 손잡이가 사람 쪽(+y)을 본다. 실제 책상에서 확인 필요
DESK_END = 290               # 맵에서 책상을 확인한 끝(y 303)의 조금 안쪽. 놓은 공구가 넘으면 안 된다
FRONT = 400                  # 팔과 공구가 사람 쪽(+y)으로 나가도 되는 한계
MIDDLE = (450, 0, 250)        # 작업 공간 가운데 위의 거는 점(x, y)과 손끝 높이. 크게 도는 일은 여기까지에서 끝낸다
DROP = 5.0                    # 공구 밑면이 책상에서 이만큼 떠 있을 때 놓는다
ARM_POST = balls(ARM + [(0, (0, 0, -130), (0, 0, 0), 110)])
SHIFT_LIMIT = (12.0, 8.0)     # 옆, 위아래. 이 안에서도 후크마다 남는 여유(hang.slack)를 따로 본다
# 좌우와 위아래는 12N / 2000N/m = 6mm까지 밀린다. 멈춘 뒤에는 후크 여유 4mm 안에 들어야 한다.
STIFFNESS = (2000.0, 2000.0, 3000.0, 200.0, 200.0, 200.0)
PULL_LIMIT = 12.0            # N. 순응을 켜기 전부터 끈 직후까지
DRIFT = 6.0                  # 가는 선분에서 벗어나도 되는 거리(mm)
ARRIVE = 4.0                 # 멈춘 뒤 꼭짓점까지 남아도 되는 거리(mm)
CORRECT = 3.0                # 바로잡을 때 가장 많이 도는 관절(도)
STOP_WAIT = 3.0              # 정지 명령 뒤 멈춤을 확인할 시간(초)


def pose(F, wrist=HOME_WRIST):
    """홈포즈와 같은 어깨, 팔꿈치 조합만 쓴다. wrist: 손목이 J5 +면 1, -면 -1. 안 적으면 홈포즈와 같다"""
    for name, q in posture.solutions(F):
        if name == f"어깨 앞, 팔꿈치 위, 손목 {'그대로' if wrist > 0 else '뒤집음'}":
            return q
    raise Stop("홈포즈와 같은 팔 자세로 닿지 않습니다.")


def line(q, points):
    """손 방향은 그대로 두고 꺾이는 점들을 차례로 지난다."""
    F, poses = hang.forward(q)[-1], []
    a = F[:3, 3]
    for b in points:
        for xyz in np.linspace(a, b, max(3, int(np.ceil(np.linalg.norm(b - a) / 4)) + 1))[1:]:
            T = F.copy()
            T[:3, 3] = xyz
            poses.append(T)
        a = b
    path = posture.follow(q, poses)
    if path is None or len(poses) > 100:
        raise Stop("곧게 가는 길이 끊깁니다.")
    return path


def lying(tool, spot, table):
    """책상에 내려앉은 공구. 거는 점에서 머리 쪽이 공구의 위 축이다."""
    try:
        x, y, yaw = map(float, spot)
    except (TypeError, ValueError) as e:
        raise Stop("놓인 자리는 x, y, 머리 방향 세 수로 적으세요.") from e
    if not np.isfinite([x, y, yaw]).all():
        raise Stop("놓인 자리는 x, y, 머리 방향 세 수로 적으세요.")
    a = np.radians(yaw)
    c, s = np.cos(a), np.sin(a)
    P, r = hang.solid(tool)
    return P @ [[s, -c, 0], [c, s, 0], [0, 0, 1]] + [x, y, table + r], r


def blocking(cfg, name, hooks, scene, hung, spot=SPOT, placed=()):
    """한 공구만 빼고 다시 계산해 길이 나는지 본다. 같은 후크 등 자리 오류는 그대로 알린다."""
    move = Take(cfg)
    hung = list(hung)
    move.setup(name, hooks, scene, hung, spot, placed)
    try:
        move.check()
        return []
    except Stop:
        front = []
        for i, (other, _) in enumerate(hung):
            move.setup(name, hooks, scene, hung[:i] + hung[i + 1:], spot, placed)
            try:
                move.check()
            except Stop:
                continue
            front.append(other)
        if not front:
            raise
        return front


class Take(Return):
    def __init__(self, cfg, shift=(0, 0), hard=False):
        self.cfg, self.table = cfg, cfg["table_z"] - TIP       # check는 로봇에 연결하지 않는다
        self.shift, self.hard = shift, hard

    wrist, camera_up = HOME_WRIST, False
    glide = None              # 뒤로 물러나기와 다음 이동을 둥글게 이은 길: (0.4초마다의 관절각, 걸리는 시간)
    shift_limit = SHIFT_LIMIT
    straight_out = False      # 걸 때 기울여 끼운 공구도 똑바로 뺀다
    recenter = False          # 든 다음 두 후크 가운데로 옮겨서 뺀다. 밀려 걸려 여유가 없는 공구도 뺄 수 있다
    aside, board_room = 0.0, np.inf     # 똑바로, 판에서 떨어져 든 공구. setup이 걸린 모양대로 바꾼다
    grab = None               # board_look이 재서 고른 잡을 곳(hung_look.Grab). 없으면 등록한 치수대로 잡는다
    remote = False            # 영상 창을 띄울 수 없으면 브라우저로 본다. 명령으로 켤 때 정한다

    def setup(self, name, hooks, scene, hung=(), spot=SPOT, placed=()):
        tool, self.hooks, self.rack, self.others, margin = choose(name, hooks, scene, hung)
        if "error" in tool and not self.straight_out:                                    # 걸 때 기울여야 들어간 공구는 똑바로 빼면 후크에 낀다
            raise Stop(f"{name}: 기울여서 빼는 길이 아직 없습니다. 손으로 빼 주세요.")
        if tool["way"] == "fork":
            raise Stop(f"{name}: 손잡이 사이로 건 공구를 빼는 길이 아직 없습니다. 손으로 빼 주세요.")
        if self.grab:
            tool = {**tool, "grip": self.grab.grip, "width": self.grab.width,
                    "body": max(tool["width"], self.grab.width)}
        self.tool = {**tool, "deep": tool.get("pull_deep") or min(PAD, tool.get("handle", tool["thick"]) / 2)}
        self.expected, self.wide = tool["width"], tool["width"] + hang.OPEN
        self.sticks = hang.rods(self.rack)
        self.rest = hang.rods(self.rack, [h[0] for h in self.hooks])
        if placed:
            _, tools = hang.load(scene)
            for other, at in placed:
                if other not in tools:
                    raise Stop(f"책상에 놓인 공구를 알 수 없습니다: {other}")
                self.others.append(lying(tools[other], at, self.table))
        shift = np.asarray(self.shift, float)
        if shift.shape != (2,) or not (np.abs(shift) <= self.shift_limit).all():
            raise Stop(f"공구 자리 보정은 좌우 {self.shift_limit[0]:g}mm, 위아래 {self.shift_limit[1]:g}mm까지입니다.")
        roll = self.grab.roll if self.grab else 0.0
        spare = hang.slack(tool, self.hooks, shift[0], roll)
        if spare < 0 and not (self.recenter and tool["way"] == "head"):     # 얹은 머리는 들면 후크에서 벗어난다
            raise Stop(f"공구가 옆으로 {shift[0]:.1f}mm, {roll:.1f}도 벗어나 후크 여유를 {-spare:.1f}mm 넘습니다. 잘못 쟀거나 제대로 걸리지 않았습니다.")
        if tool["way"] == "hole" and abs(shift[1]) > margin:
            raise Stop(f"공구가 위아래로 {shift[1]:.1f}mm 벗어났는데 후크 여유는 {margin:.1f}mm입니다.")
        self.offset = shift[0] * self.rack.r + shift[1] * self.rack.u
        self.rise = self.offset
        if tool["way"] == "head" and shift[1] < 0:     # 망치 머리가 후크를 넘는 높이는 낮추지 않는다
            self.rise = self.offset - shift[1] * self.rack.u
        if tool["way"] == "head":                              # 기운 머리는 한쪽이 낮다. 그만큼 더 들어 후크를 넘는다
            half = np.linalg.norm(self.hooks[0][1] - self.hooks[1][1]) / 2
            self.rise = self.rise + self.rack.u * half * np.tan(np.radians(abs(roll)))
        P, r = hang.hung(tool, self.hooks, self.rack)
        end = (hang.points(tool, self.hooks, self.rack)[-1][1] - self.hooks[0][1]) @ self.rack.n
        # 후크 판보다 안쪽에는 걸릴 수 없다. 사진이 그렇게 재면 판에 닿은 것으로 본다
        depth = max(self.grab.depth if self.grab else tool.get("seat", end), hang.PLATE + tool["thick"] / 2)
        self.sunk = self.rack.n * (depth - end)              # 거는 길의 끝보다 실제로 얼마나 바깥(+), 안쪽(-)에 걸려 있는지
        self.depth = depth
        self.board_room = depth - tool["thick"] / 2            # 걸려 있는 공구와 판 사이
        self.beside = self.grab.side - shift[0] if self.grab else 0.0     # 걸려 있을 때 거는 점에서 본 잡을 곳의 오른쪽 거리
        self.below = tool["grip"]                              # 아래쪽 거리
        a = np.radians(roll)
        tilted = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        # 손을 공구와 같은 각도로 돌려 잡는다. 손에서 보면 공구는 똑바르고, 거는 점까지의 거리만 조금 달라진다
        self.turned = Rotation.from_rotvec(self.rack.n * a).as_matrix()
        self.tool["grip"] = self.below * np.cos(a) + self.beside * np.sin(a)
        self.aside = self.beside * np.cos(a) - self.below * np.sin(a)
        top, axes = hang.points(tool, self.hooks, self.rack)[-1][1], np.stack([self.rack.r, self.rack.u, self.rack.n])
        P = ((P - top) @ axes.T) @ tilted.T @ axes + top
        self.hung = [*self.others, (P + self.offset + self.sunk, r)]
        try:
            self.spots = np.atleast_2d(np.asarray(spot, float))
        except (TypeError, ValueError) as e:
            raise Stop("놓을 자리는 x, y, 머리 방향 세 수로 적으세요.") from e
        if not self.spots.size or self.spots.shape[1:] != (3,) or not np.isfinite(self.spots).all():
            raise Stop("놓을 자리는 x, y, 머리 방향 세 수로 적으세요.")
        log.info(f"{name}: 후크 여유 ±{margin:.1f}mm, 잡을 폭 {self.expected:.1f}mm")

    def carried(self, q):
        """손에 든 공구의 자세(4x4). 거는 점은 손의 가운데에서 aside만큼 벗어나 있을 수 있다."""
        T = hang.held(q, self.tool, self.camera_up)
        T[:3, 3] -= T[:3, 0] * self.aside
        return T

    def clear_path(self, path, widths, others, carrying=False, near=False, low=False, wrist=HOME_WRIST):
        """후크 바로 앞에서만 목표 막대에 공구가 닿게 하고, 놓을 때만 책상 가까이 간다.
        wrist: J5가 +면 1, -면 -1. 안 적으면 홈포즈와 같다. 0이면 관절로 가면서 손목을 뒤집는 중(J5가 0을 지나도 된다)"""
        side_min = hang.BESIDE if near else hang.TOOL_CLOSE
        floor_min = CLEAR if low else hang.TOOL_CLOSE
        for q in path:
            reach = posture.UPPER * np.sin(np.radians(q[1])) + posture.FORE * np.sin(np.radians(q[1] + q[2]))
            if (np.abs(q) > hang.RANGE - hang.ROOM).any() or not (reach > 0 and q[2] > 0 and q[4] * wrist >= 0):
                raise Stop("관절 범위를 벗어나거나 팔 자세가 바뀝니다.")
            why = posture.problem(hang.wrap(q), self.table)
            if why and not (wrist == 0 and why.startswith("손목이 일직선")):     # 뒤에 볼 받침과의 거리는 아래 cramped가 본다
                raise Stop(why)
            c, r = body(q, ARM_POST)
            for P, radius in others:
                if (cdist(P, c) - r).min() - radius < hang.CLOSE:
                    raise Stop("팔이나 받침 기둥이 다른 공구에 너무 가깝습니다.")
            hand, radii = body(q, hang.PARTS)
            if max((c[:, 1] + r).max(), (hand[:, 1] + radii).max()) > FRONT:
                raise Stop(f"팔이 사람 쪽으로 y {FRONT}을 넘어 나갑니다.")
            # 자루를 감싸는 손가락만 목표 공구에 가까이 갈 수 있다.
            obstacles = self.hung if near and not carrying else others
            if (near or low) and hang.gap(q, self.rack, self.sticks, obstacles) < hang.CLOSE:
                raise Stop("팔과 걸이판, 후크, 공구 사이에 여유가 없습니다.")
            for w in widths:
                fingers = hang.fingers(q, w)
                if (cdist(fingers, c) - r).min() - hang.FINGER < posture.SELF:
                    raise Stop("손가락이 팔에 너무 가깝습니다.")
                if not near and not low:
                    if hang.cramped(q, w, self.rack, self.table, self.sticks, others):
                        raise Stop("이동 중 팔이나 손가락에 여유가 없습니다.")
                    continue
                board, side = hang.finger_gap(q, w, self.rack, self.sticks, others)
                floor = fingers[:, 2].min() - hang.FINGER - self.table
                if board < (0 if near else hang.TOOL_CLOSE) or side < side_min or floor < floor_min:
                    raise Stop(f"손가락 여유 부족(판 {board:.1f}, 옆 {side:.1f}, 책상 {floor:.1f}mm).")
            if carrying:
                T = self.carried(q)
                board, side = hang.tool_gap(T, self.tool, self.rack, self.rest if near else self.sticks, others)
                P, radius = hang.solid(self.tool)
                P = P @ T[:3, :3].T + T[:3, 3]
                if P[:, 1].max() + radius > FRONT:
                    raise Stop(f"든 공구가 사람 쪽으로 y {FRONT}을 넘어 나갑니다.")
                floor = P[:, 2].min() - radius - self.table
                # 처음부터 판에 더 붙어 걸린 공구는 그 거리보다 가까워지지만 않으면 된다
                if board < (min(hang.SPARE, self.board_room - 0.5) if near else hang.TOOL_CLOSE) or side < side_min or floor < floor_min:
                    raise Stop(f"공구 여유 부족(판 {board:.1f}, 옆 {side:.1f}, 책상 {floor:.1f}mm).")
                if min((cdist(P, c) - r).min(), (cdist(P, hand) - radii).min()) - radius < posture.SELF:
                    raise Stop("든 공구가 팔이나 그리퍼 몸통에 너무 가깝습니다.")

    def release_width(self, q, placed, radius):
        """폭 오차만큼 덜 벌어져도 내려앉은 공구와 이동 여유가 남는 첫 폭을 쓴다."""
        for width in range(int(np.ceil(self.wide)), int(grip.MAX_WIDTH) + 1):
            fingers = hang.fingers(q, width - SLIP)
            if cdist(fingers, placed).min() - hang.FINGER - radius >= hang.TOOL_CLOSE:
                return width
        raise Stop("끝까지 벌려도 놓은 공구와 손가락 사이에 여유가 없습니다.")

    def hand_turn(self, yaw):
        return yaw + (-90 if self.camera_up else 90)

    def over_desk(self, yaw):
        """공구를 yaw로 놓으러 갈 때 거치는 작업 공간 가운데의 관절각"""
        a = np.radians(yaw)
        return pose(posture.tool_pose(*(MIDDLE[:2] - self.tool["grip"] * np.array([np.cos(a), np.sin(a)])), self.hand_turn(yaw), MIDDLE[2]))

    def front(self, at, tool, middle):
        """걸린 공구를 잡으러 들어가기 전에 설 자리. middle은 손목을 어느 쪽으로 돌릴지 정하는 작업 공간 가운데의 관절각"""
        F, _ = hang.hand(at, tool, self.rack, 0, self.camera_up)
        F[:3, :3] = self.turned @ F[:3, :3]                  # 손끝을 지나는 축으로 도니 손끝 자리는 그대로다
        q = pose(F, self.wrist)
        q[5] = middle[5] + posture.turn(middle, q)[5]
        return q

    def plan(self, spot):
        # 책상에서의 거는 점을 손잡이 위치로 바꾼다. 손끝은 오므린 폭에 따라 길이가 다르다.
        x, y, yaw = spot
        a = np.radians(yaw)
        xy = [x, y] - self.tool["grip"] * np.array([np.cos(a), np.sin(a)])
        lying = {**self.tool, "deep": min(self.tool["deep"], max(self.tool["thick"], self.tool.get("handle", 0)) / 2)}      # 깊이 문 공구는 손끝이 책상에 닿지 않게 그만큼 위에서 놓는다
        z = self.table + DROP + self.tool["thick"] / 2 + hang.reach(lying) - TCP_LENGTH - TIP
        turn = self.hand_turn(yaw)
        F = posture.tool_pose(*xy, turn, z + ABOVE)
        middle = self.over_desk(yaw)
        toward = line(middle, [F[:3, 3]])                    # 사람 쪽으로는 손 방향을 바꾸지 않고 천천히 곧게 간다
        above = toward[-1]
        down = line(above, [F[:3, 3] - [0, 0, ABOVE]])

        # 이미 걸린 공구를 비틀 수 없으므로 정면에서, 공구가 기운 만큼 손을 돌려 들어간다.
        points = [(name, p + self.rise) for name, p in hang.points(self.tool, self.hooks, self.rack)]
        points[-1] = points[-1][0], points[-1][1] + self.offset - self.rise
        points[-2:] = [(name, p + self.sunk) for name, p in points[-2:]]      # 걸린 깊이에서 똑바로 든 다음 막대를 따라 나온다
        points = [(name, p + self.beside * self.rack.r) for name, p in points]                  # 기울어 걸리면 거는 점과 잡을 곳이 벗어난 거리가 다르다
        if self.recenter and abs(self.shift[0]) > 1:
            middle_way = [(name, p - self.shift[0] * self.rack.r) for name, p in points[:-1]]
            points = [*middle_way, *points[-2:]]             # 똑바로 들고, 가운데로 옮기고, 막대를 따라 나온다
        there = {**self.tool, "grip": self.below}
        grip_at, *pull = [hang.hand(p, there, self.rack, 0, self.camera_up)[0][:3, 3] for _, p in reversed(points)]
        self.pull = np.array([grip_at, *pull]) - TCP_LENGTH * self.rack.n
        away = self.rack.n * hang.AWAY
        q = self.front(points[-1][1] + away, there, middle)
        enter = line(q, [grip_at])
        lift = line(enter[-1], pull[:1])
        out = line(lift[-1], pull[1:])
        back = line(out[-1], [pull[-1] + away])
        go, carry, home = between(HOME, q), between(back[-1], middle), between(middle, HOME)
        close = 0.0 if self.tool.get("feel") else max(0.0, self.expected - SQUEEZE)      # 파란 몽키는 책상에서처럼 끝까지 오므린다
        both = (self.expected, self.wide)
        turning = self.wrist if self.wrist == HOME_WRIST else 0
        self.clear_path(go, [self.wide], self.hung, wrist=turning)
        self.clear_path(enter, both, self.others, near=True, wrist=self.wrist)
        self.clear_path(enter[-1:], [close], self.others, near=True, wrist=self.wrist)
        self.clear_path(np.vstack([lift, out]), both, self.others, True, near=True, wrist=self.wrist)
        self.clear_path(back, [self.expected], self.others, True, wrist=self.wrist)
        self.clear_path(carry, [self.expected], self.others, True, wrist=turning)
        self.clear_path(toward, [self.expected], self.others, True)
        self.clear_path(down, both, self.others, True, low=True)
        self.clear_path(down[-1:], [close], self.others, low=True)
        P, radius = hang.solid(self.tool)
        T = self.carried(down[-1])
        placed = P @ T[:3, :3].T + T[:3, 3] - [0, 0, DROP]
        if placed[:, 1].max() + radius > DESK_END:
            raise Stop(f"놓은 공구가 책상 끝(y {DESK_END})을 넘습니다.")
        self.release = self.release_width(down[-1], placed, radius)
        widest = min(self.release + SLIP, grip.MAX_WIDTH)
        # 벌리는 동안에는 옆 공구와 책상을, 빠질 때부터는 방금 놓은 공구까지 본다.
        self.clear_path(down[-1:], np.arange(max(0, int(self.expected - SLIP)), widest + 1), self.others, low=True)
        opened = (self.release - SLIP, self.release, widest)
        after = [*self.others, (placed, radius)]
        self.clear_path(down[::-1], opened, after, low=True)
        self.clear_path(np.vstack([toward[::-1], home]), opened, after)
        return [Move("공구 앞으로", go, False), Move("자루 감싸기", enter, True, close),
                Move("위로 들기", lift, True), Move("막대를 따라 빼기", out, True),
                Move("뒤로 물러나기", back, True), Move("작업 공간 가운데로", carry, False),
                Move("놓을 자리 위로", toward, True),
                Move("내려놓기", down, True, self.release), Move("위로 빠지기", down[::-1], True),
                Move("가운데로 돌아가기", toward[::-1], True), Move("홈포즈로", home, False)]

    def missed(self, way):
        """헛닫혀 아무것도 쥐지 않았을 때. way는 공구 앞에서 여기까지 온 길. 기본은 그 자리에 멈춰 사람에게 맡긴다."""

    def check(self):
        self.moves = None
        for spot in self.spots:
            # 카메라를 아래로 두면 6번 관절이 약 180도 덜 돈다. 안 될 때만 위로 둔다.
            # 낮은 후크는 홈포즈와 같은 손목이면 팔뚝이 책상에 닿는다. 그때만 후크 쪽에서 손목을 뒤집는다
            up = HOME_WRIST < 0                                    # 새 홈은 카메라가 반대쪽이라 위로 두는 것이 덜 돈다
            for self.wrist, self.camera_up in ((w, u) for w in (HOME_WRIST, -HOME_WRIST) for u in (up, not up)):
                try:
                    self.moves = self.plan(spot)
                except Stop as e:
                    why = e
                    continue
                self.spot = tuple(spot)
                log.info(f"놓을 자리 {spot.tolist()}, 카메라 {'위' if self.camera_up else '아래'}{'' if self.wrist == HOME_WRIST else ', 후크에서 손목 뒤집음'}")
                return self.moves
        raise Stop(f"빼서 놓을 길이 없습니다. {why}")

    def begin(self):
        if not hasattr(self, "robot"):
            super().__init__(self.cfg)
            try:
                self.robot.prepare_compliance()
                self.robot.compliant = True
                self.robot.release_compliance()
            except Stop:
                raise
            except Exception as e:
                raise Stop(f"순응 제어 해제 실패: {e}") from e
            if self.remote:
                self.web = Web(self.ros.node)
        if not hasattr(self, "rg"):
            self.connect_gripper()
        return super().begin()

    def close(self):
        try:
            if hasattr(self, "rg"):
                self.rg.client.close()
        finally:
            if hasattr(self, "K"):               # 연결하다 실패했으면 이미 닫혔다
                super().close()

    def check_held(self):
        """처음 잡은 폭과 공구의 예상 폭을 모두 벗어나지 않아야 한다."""
        if self.held is not None:
            width = self.rg.width()
            if not self.rg.status() & grip.GRIPPED or not (width > EMPTY and abs(width - self.held) < SLIP and abs(width - self.expected) < SLIP):
                raise Stop(f"공구를 놓쳤거나 폭이 달라졌습니다(처음 {self.held:.1f}, 지금 {width:.1f}mm).")

    def open_hand(self):
        target = self.wide if self.held is None else self.release
        width, got = self.fingers(target)
        if got or not (0 <= width <= grip.MAX_WIDTH and abs(width - target) < SLIP):
            raise Stop(f"손가락이 {target:.0f}mm로 벌어지지 않았습니다(지금 {width:.1f}mm).")
        self.held = None

    def end_pull(self):
        """취소된 뒤에도 화면이나 취소 여부를 다시 묻지 않고 정지 확인과 해제를 마친다."""
        try:
            end = time.monotonic() + STOP_WAIT
            while self.robot.busy():
                if time.monotonic() > end:
                    raise Stop("팔이 멈추지 않았습니다.")
                time.sleep(0.05)
            self.robot.release_compliance()
        except BaseException as e:
            self.robot.stop()
            log.fatal(f"순응 제어 해제를 확인하지 못했습니다. 펜던트를 확인하세요. {e}")
            raise Stop("순응 제어 해제 실패") from e

    def pull_goal(self, k, goal, b):
        """self.pull의 k번째 점에서의 자세. 손 방향은 그대로 두고 자리만 옮긴다."""
        return [*b, *goal[3:]]

    def soft_pull(self, lift, out):
        robot = self.robot

        def check(a, b, force=None):
            if force is None:
                force = robot.push()
            if not (np.linalg.norm(force) <= PULL_LIMIT and np.linalg.norm(force - base) <= PULL_LIMIT):
                raise Stop("빼는 중 큰 힘이 걸렸습니다.")
            p = np.array(robot.posx()[:3])
            d = b - a
            foot = a + d * np.clip((p - a) @ d / max(d @ d, 1e-9), 0, 1)
            if not np.linalg.norm(p - foot) <= DRIFT:
                raise Stop("빼는 길에서 너무 벗어났습니다.")
            self.check_held()
            return np.linalg.norm(p - b)

        begun, sent = False, 0.0

        def go():
            nonlocal begun, sent
            begun = False
            robot.start_line(list(goal), LINE)
            sent = time.monotonic()

        def left():
            """한 구간이 ARRIVE보다 짧다. 로봇이 움직이기 시작한 것을 보거나 0.5초가 지나야 도착으로 친다."""
            nonlocal begun
            mm = check(a, b)
            begun = begun or robot.busy()
            there = mm <= ARRIVE and (begun or time.monotonic() - sent > 0.5)
            return (0.0 if there else max(mm, 1.0)), 0.0

        wait = robot.wait
        attempted = False
        try:
            self.state()
            F = hang.forward(lift.path[0])[-1]
            goal = mat_to_pose(F, robot.posx())
            self.show(lift.name)
            base = robot.push()
            check(self.pull[0], self.pull[0], base)
            if robot.busy():
                raise Stop("팔이 멈추지 않았습니다.")
            self.check_stop()
            attempted = True
            robot.compliance(STIFFNESS)
            robot.wait = 0.5
            check(self.pull[0], self.pull[0])
            for i, (a, b) in enumerate(zip(self.pull, self.pull[1:])):
                goal = self.pull_goal(i + 1, goal, b)
                note = "이동: " + (lift if i == 0 else out).name
                self.state()
                self.watch(go, left, 2 * np.linalg.norm(b - a) / LINE + 8, note)
            check(b, b)
        except BaseException:
            robot.stop()
            raise
        finally:
            robot.wait = wait
            if attempted:
                self.end_pull()

        q, target = robot.posj(), out.path[-1]
        turn = np.abs(q - target).max()
        if check(b, b) > ARRIVE or not turn <= CORRECT:
            raise Stop("빼낸 자리가 너무 멀어 바로잡을 수 없습니다.")
        if turn > 0.05:
            path = np.linspace(q, target, 7)
            self.clear_path(path, [self.held, self.expected], self.others, True, wrist=self.wrist)
            self.follow(path, "이동: 빼낸 자리 바로잡기")

    def sail(self, glide, note):
        """이어 놓은 길을 서지 않고 간다."""
        points, seconds = glide
        if np.abs(self.robot.posj() - points[0]).max() > 0.5:
            raise Stop(f"{note}: 출발할 자리가 계산과 다릅니다.")
        self.watch(lambda: self.robot.start_spline(points[1:], seconds), self.left(points[-1]), seconds * 2 + 8, note)

    def wrist_on(self, way):
        """시작하기 전에 홈포즈로 갈 때의 손목(clear_path의 wrist)"""
        return HOME_WRIST

    def run(self):
        """끝까지 갔을 때만 True. 중간에 그만두면 False, 이상이 있으면 벌리지 않고 Stop."""
        if self.held is not None:
            raise Stop("아직 공구를 쥔 채입니다.")
        moves = self.check()
        try:
            back = self.begin()
            width = self.empty_hand()
            self.clear_path(back, [width], self.hung, wrist=self.wrist_on(back))
            if not self.ready_for("둘레를 비우고 홈포즈로", back[0]):
                return False
            self.robot.set_mode(1)
            self.travel(back, "이동: 홈포즈로")
            if not self.ready_for("손가락 벌리기", HOME):
                return False
            self.open_hand()
            steps = iter(moves)
            for move in steps:
                if not self.hard and move.name == "위로 들기":
                    out = next(steps)
                    if not self.ready_for("위로 들고 막대를 따라 빼기", move.path[0]):
                        return False
                    self.soft_pull(move, out)
                    continue
                if not self.ready_for(move.name, move.path[0]):
                    return False
                note = "이동: " + move.name
                if move.name == "뒤로 물러나기" and self.glide is not None and self.go:
                    move = next(steps)                       # 뒤로 물러나기와 그다음 이동을 서지 않고 이어 간다
                    self.sail(self.glide, "이동: 뒤로 물러나 " + move.name)
                elif move.straight:
                    self.follow(move.path, note)
                else:
                    self.joint_to(move.path[-1], note)
                self.check_held()
                if move.width is None:
                    continue
                if self.held is None:
                    if not self.ready_for("잡기", move.path[-1]):
                        return False
                    width, got = self.fingers(move.width)
                    got = got and width > EMPTY              # 끝까지 닫혀 손가락끼리 맞닿아도 '잡음' 신호가 켜진다
                    if not got or not abs(width - self.expected) < SLIP:
                        if not got:
                            self.missed(move.path)
                        raise Stop(f"잡은 폭이 다릅니다(예상 {self.expected:.1f}, 지금 {width:.1f}mm).")
                    self.held = width
                    log.info(f"잡았습니다: 폭 {width:.1f}mm")
                else:
                    if not self.ready_for("책상에 놓기 전에 확인하고 벌리기", move.path[-1]):
                        return False
                    self.open_hand()
        except grip.GripError as e:
            raise Stop(str(e)) from e
        log.info("공구를 놓고 홈포즈로 돌아왔습니다.")
        return True


def no_window():
    return bool(os.getenv("SSH_CONNECTION")) or not os.getenv("DISPLAY")


def main():
    parser = argparse.ArgumentParser(prog="board_take", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="+", type=int)
    hung_option(parser)
    step_option(parser)
    parser.add_argument("--spot", nargs=3, type=float, action="append", metavar=("X", "Y", "YAW"))
    parser.add_argument("--scene", default=scene_dir())
    parser.add_argument("--hard", action="store_true", help="순응 제어 없이 빼기")
    a = parser.parse_args()
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    p = Take(settings.load(), hard=a.hard)
    p.go = not a.step
    p.remote = no_window()
    try:
        p.setup(a.tool, a.hooks, a.scene, read_hung(parser, a), a.spot or SPOT)
        p.check() if a.what == "check" else p.run()
    finally:
        p.close()


def cli():
    start(main)
