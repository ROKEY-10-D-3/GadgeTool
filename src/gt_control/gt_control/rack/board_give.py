#!/usr/bin/env python3
"""
걸이판에서 공구를 찾아 재고, 빼서 홈포즈로 가져온 뒤, 사람이 당기면 놓는다.

  ros2 run gt_control board_give run hammer             몇 번 후크인지 사진으로 찾는다. 옆에 걸린 공구도 찾아 피한다
  ros2 run gt_control board_give check hammer 5 6       길만 계산한다. 로봇에 연결하지 않는다.
  ros2 run gt_control board_give run hammer 5 6         처음 한 번 Enter를 누르면 끝까지 간다. 실제 로봇이 움직인다.
  --hung wrench 8                                       번호를 적었을 때만. 이미 걸려 있는 다른 공구를 모두 적는다
  --look                                                찾고 재기까지만 한다. 공구를 건드리지 않는다
  --step                                                단계마다 Enter로 확인한다
  --tug 4                                               수평으로 이만큼(N) 0.3초 넘게 당기면 놓는다

찾기는 overview와 hung_where, 재고 빼기는 board_look, 당기면 놓기는 tool_give의 것을 쓴다. 이동 중에는 q와 Enter, 또는 Ctrl+C로 멈춘다.
로봇이 홈포즈에 멈추고 "당겨 주세요"가 나올 때까지 가까이 가지 않는다. 시험은 플라스틱 모형으로만 한다.
"""
import argparse
import json
import signal
import time
from functools import partial
from itertools import permutations
from pathlib import Path

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from gt_control.common import grip, posture, settings
from gt_control.pick import tool_give
from gt_control.rack import board_take, hang, hung_find, hung_look, overview
from gt_control.common.auto_calib import mat_to_pose
from gt_control.rack.board_look import Look, turning
from gt_control.rack.board_return import LINE, step_option
from gt_control.rack.board_take import ARM_POST, SLIP, SPOT, body, no_window
from gt_control.rack.hang_run import Move, hung_option, read_hung, scene_dir
from gt_control.common.photo_eyes import NoEyes, ToolEyes
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.scene_scan import QUICK, SPIN, SWEEP, reach_of
from gt_control.common.space import between
from gt_control.pick.tool_pick import EMPTY
from gt_control.common.tool_shoot import HOME, HOME_WRIST, TCP_LENGTH

log = get_logger("board_give")


class Touched(Stop):
    """밀어 넣던 손끝이 걸이판에 닿음"""
OFF_HOOK = 6.0                # 구멍 높이에서 자루 가운데가 후크에서 벗어나 보여도 되는 거리. 자루 양옆이 똑같이 생기지 않았다
BELOW_GRIP = 12.0             # 구멍 공구는 잡을 곳에서 이만큼 아래까지만 잰다. 더 보면 벌어진 머리에 선이 끌려간다
STEADY, SURE_WIDTH = 1.0, 1.5 # 폭이 사진마다 달라도 등록한 자리를 믿는 조건: 가운데 선의 차이, 가장 넓게 잰 폭과 등록한 폭의 차이
BUMPY = 3.0                   # 손가락 홈이 파인 손잡이에서 봐주는 굴곡
SHINY = 5.0                   # 쇠 목이 번져 사진마다 달라 보여도 되는 옆 거리. 손가락은 한쪽에 6mm씩 여유가 있다
OFF_RUBBER = 4.0              # 파란 몽키를 후크에서 뺄 때는 책상에서보다 이만큼 머리 쪽을 잡는다. 115mm에서는 손가락이 고무 턱에 걸쳐 빼다가 두 번 놓쳤다(12-30 실기)
FEEL, PRESS, CREEP = 12.0, 4.0, 3.0      # 손끝이 판에 닿을 때까지 더 넣어 볼 거리(mm), 닿은 것으로 보는 힘(N), 넣는 속도(mm/초)
EASE_OFF = 1.5                # 닿은 데서 물러나는 거리. 오므리면 손끝이 이만큼 나와 판에 딱 닿는다
LEDGE, REGRIP = 1.2, 2.0      # 이보다 넓게 잡히면 고무 턱에 걸친 것이라, 벌려서 이만큼 머리 쪽으로 옮겨 다시 잡는다
ROD_BLUR = 5.0                # 깊이 사진에서 후크 막대가 번지는 폭과 지도 오차
LEANS, TIGHT = (30.0, 25.0, 20.0), 1.2       # 휜 후크에서 뺄 때 기울이는 각도와, 점을 건너뛰어도 남겨야 하는 틈
HANDLE_UP = ("monkey_wrench", "monkey_wrench_blue")  # 손잡이 끝이 후크에 걸리는 공구. 나머지는 후크 반대쪽을 사람에게 준다


def handle_up(tool):
    """손잡이 끝이 후크에 걸리는 공구인지. 새로 등록한 공구는 공구 파일의 give(handle/head)를 따른다"""
    from gt_voice.tools import registered
    item = registered().get(tool)
    if item and item.get("give") in ("handle", "head"):
        return item["give"] == "handle"
    return tool in HANDLE_UP
FLIPPED = 177.5               # 뒤집은 손목의 J4. 180이면 쓰기로 한 관절 범위를 넘는다. 손은 2.5도만 기운다
HOLD_BACK, TICK = 50.0, 0.4    # 빼낸 뒤 이만큼(mm)은 똑바로 물러나고 나서 홈포즈 쪽으로 휘기 시작한다. 이어 가는 길의 점 간격(초)
LUMP = 8.0                    # 치수 없는 공구를 채우는 공의 반지름
TOWARD = 20.0                 # 손잡이가 사람 쪽(+y)에서 벗어나도 되는 각도


def lump(P, axes, origin):
    """치수를 모르는 공구가 차지하는 자리를 사진에서 잰 점들(걸이판 좌표)로 만든다. 판에서 앞면까지 꽉 찬 것으로 본다."""
    top = np.percentile(P[:, 2], 95)
    cells = np.unique(np.round(P[:, :2] / 8), axis=0) * 8
    layers = np.arange(max(top - LUMP, 0), -1, -10.0)
    G = np.array([[x, y, z] for x, y in cells for z in layers])
    return G @ axes + origin, LUMP


def sides_at(founds, down):
    """후크에서 down만큼 아래에서 자루 가운데 선이 오른쪽으로 벗어난 거리들"""
    return [f.slope * down + f.offset for f in founds]


def on_hook(shots, rack, hook, tool):
    """구멍으로 건 공구. 구멍은 그늘과 후크에 가려 잘 안 보이지만, 끼워져 있으니 윗면이 후크에 얹힌 자리로 본다.
    사진에서는 자루의 자리, 기울기, 폭, 잡을 곳만 잰다. 값은 hung_look.through_hole과 같은 뜻이다."""
    nan, seen = float("nan"), dict(views=len(shots), depth=0, measured=0)
    end = (hang.points(tool, [hook], rack)[-1][1] - hook[1]) @ rack.n
    down, front = (tool["hole"] - hang.ROD) / 2, nan
    try:
        founds = []
        for shot in shots:
            founds.append(hung_find.find(shot, rack, [hook], tool["grip"] + BELOW_GRIP))
            seen["measured"] = seen["depth"] = len(founds)
        front = float(np.median([f.front for f in founds]) - tool["thick"] / 2 - hung_look.seat(tool, end))
        rolls = [np.degrees(np.arctan(f.slope)) for f in founds]
        at_hole = [f.slope * down + f.offset for f in founds]            # 구멍 높이에서 자루 가운데 선이 후크에서 벗어난 거리
        sides = [f.slope * tool["grip"] + f.offset for f in founds]
        seen.update(roll_range=round(float(np.ptp(rolls)), 2), side_range=round(float(np.ptp(sides)), 2), hole_side=round(float(np.median(at_hole)), 1))
        ring = tool.get("shape") == "ring"
        if np.ptp(rolls) > 3 or np.ptp(sides) > (SHINY if ring else 3):
            raise ValueError("사진마다 공구 위치가 다름")
        if abs(np.median(at_hole)) > OFF_HOOK:
            raise ValueError(f"자루가 후크에서 옆으로 {np.median(at_hole):.1f}mm 벗어나 보임")
        if not -9 <= front <= 10:
            raise ValueError(f"공구가 앞뒤로 {front:.1f}mm 벗어남")
        for even in (hung_look.EVEN, BUMPY):                 # 평평한 곳이 먼저다. 없으면 손가락 홈의 튀어나온 데에 걸쳐 잡는다
            places = hung_look.common([hung_look.grips(f.down - down, f.left, f.right, f.slope, tool, even) for f in founds])
            if places:
                break
        if ring:                                             # 번들거리는 쇠 목은 깊이에서 7mm쯤 넓게 번진다. 자리는 자루 선으로, 폭은 실제로 쥐어 본 값으로 정한다
            places = tuple((tool["grip"] + more, float(np.median([f.slope * (tool["grip"] + more + down) + f.offset for f in founds])), tool["width"]) for more in (OFF_RUBBER, OFF_RUBBER + 2))
        if not places and np.ptp(sides) <= STEADY:           # 회색 렌치의 홈을 가장자리로 보면 폭만 사진마다 다르다. 가운데 선이 잘 맞으면 등록한 자리를 등록한 폭으로 잡는다
            wide = [np.nanmedian((f.right - f.left)[np.abs(f.down - down - tool["grip"]) <= hung_look.PADS]) for f in founds]
            seen["widths"] = np.round(wide, 1).tolist()
            if abs(max(wide) - tool["width"]) <= SURE_WIDTH and min(wide) >= tool["width"] / 2:      # 한 장은 바깥 가장자리를 바르게 봤고, 나머지는 안쪽 홈이다
                places = ((tool["grip"], float(np.median(sides_at(founds, tool["grip"] + down))), tool["width"]),)
        if not places:
            raise ValueError("손끝이 고르게 닿을 곳이 없음")
    except ValueError as e:
        return hung_look.Hung(False, str(e), nan, nan, nan, nan, seen, front)
    width = min(places, key=lambda p: abs(p[0] - tool["grip"]))[2]
    return hung_look.Hung(True, "", 0.0, 0.0, float(np.median(rolls)), width, seen, front, places)


def without_rods(image, depth, K, T, rack):
    """후크 막대가 비치는 화소를 판으로 바꾼 (사진, 깊이). 비스듬히 보면 앞으로 나온 막대가 옆 후크 아래를 가려 공구처럼 보인다."""
    mask = np.zeros(depth.shape, np.uint8)
    for _, at, kind in rack.hooks:
        for out, high in hang.rod(kind)[::3]:
            c = (at + rack.n * out + rack.u * high - T[:3, 3]) @ T[:3, :3]
            if c[2] > 0:
                u, v = (K @ c)[:2] / c[2]
                cv2.circle(mask, (round(u), round(v)), round((hang.ROD / 2 + ROD_BLUR) * K[0, 0] / c[2]), 1, -1)
    v, u = np.nonzero(mask)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) @ T[:3, :3].T
    flat = ((rack.hooks[0][1] - T[:3, 3]) @ rack.n) / (ray @ rack.n)
    image, depth = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA), depth.copy()
    depth[v, u] = np.clip(flat, 0, 65535)
    return image, depth


def room(tool, out, up, deg):
    """구멍 가운데가 후크 자리에서 (out, up)에 있고 deg도 기울었을 때, 둥근 구멍과 막대 사이의 가장 좁은 틈"""
    a, P = np.radians(deg), hang.rod("bent") - [out, up]
    past = np.maximum(np.abs(P @ [np.cos(a), np.sin(a)]) - tool["thick"] / 2, 0)
    near = past < hang.ROD / 2
    if not near.any():
        return np.inf
    return tool["hole"] / 2 - (np.abs(P[near] @ [-np.sin(a), np.cos(a)]) + np.sqrt((hang.ROD / 2) ** 2 - past[near] ** 2)).max()


def tilted(tool, lean):
    """든 자리에서 막대 끝을 벗어날 때까지 멈춰 설 (판에서 나온 거리, 높이, 기울기). 팀원이 만든 끼우는 길(lean_points)을 거꾸로 탄다."""
    plain = hang.Rack(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), [])
    P = np.array([(p[0], p[2], deg) for _, p, deg in hang.lean_points(tool, [("", np.zeros(3), "bent")], plain, hang.BEFORE[0], lean)[:-1]][::-1])
    keep, i = [], 0
    while i < len(P) - 1:                                    # 사이를 곧게 이어도 틈이 줄지 않는 가장 먼 점까지 건너뛴다
        for j in range(len(P) - 1, i, -1):
            way = np.linspace(P[i], P[j], 4 * (j - i) + 1)
            if j == i + 1 or min(room(tool, *w) for w in way) >= min(TIGHT, min(room(tool, *w) for w in P[i:j + 1])):
                break
        keep.append(P[j])
        i = j
    return keep


def sweep(frames):
    """자세들 사이를 4mm, 2도마다 나눈다. 첫 자세는 뺀다."""
    out = []
    for A, B in zip(frames, frames[1:]):
        spin = Rotation.from_matrix(B[:3, :3] @ A[:3, :3].T).as_rotvec()
        n = max(2, int(np.ceil(max(np.linalg.norm(B[:3, 3] - A[:3, 3]) / 4, np.degrees(np.linalg.norm(spin)) / 2))))
        for t in np.linspace(0, 1, n + 1)[1:]:
            C = A.copy()
            C[:3, :3] = Rotation.from_rotvec(spin * t).as_matrix() @ A[:3, :3]
            C[:3, 3] = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * t
            out.append(C)
    return out


def home_ends():
    """홈 자리에서 끝낼 수 있는 손 자세들. 손만 반 바퀴 돌린 것과, 손목을 뒤집은 채 온 것(아랫줄에서 온 길이 짧다)이 있다."""
    wrists = ((0, 90), (FLIPPED, -90), (-FLIPPED, -90)) if HOME_WRIST > 0 else (HOME[3:5], (0, 90))
    return [np.array([*HOME[:3], j4, j5, j6], float) for j4, j5 in wrists for j6 in (0, 180, -180)]


def smooth(back, way, quick):
    """뒤로 물러나는 길(back)과 이어지는 관절 이동(way)을 모퉁이만 둥글려 하나로 잇는다. (TICK초마다의 관절각, 걸리는 시간)

    후크에서 HOLD_BACK까지는 물러나는 길 그대로 간다. 로봇은 점이 촘촘하면 시킨 시간보다 느려져(12-31 에뮬레이터) 점을 성기게 둔다."""
    back, way = np.array(back), np.array(way)
    gone = np.linalg.norm([hang.forward(q)[-1][:3, 3] - hang.forward(back[0])[-1][:3, 3] for q in back], axis=1)
    k = min(int(np.searchsorted(gone, HOLD_BACK)), len(back) - 2)
    m = max(1, min(len(way) - 1, int(len(way) * 0.4)))
    t = np.linspace(0, 1, 21)[:, None]
    bend = (1 - t) ** 2 * back[k] + 2 * t * (1 - t) * way[0] + t ** 2 * way[m]
    path = np.vstack([back[:k], bend, way[m + 1:]])
    path = np.vstack([between(a, b, 0.5)[:-1] for a, b in zip(path, path[1:])] + [path[-1:]])
    step = np.maximum(np.abs(np.diff(path, axis=0)).max(1), 1e-6)                    # 걸음마다 가장 많이 도는 관절(도)
    far = np.linalg.norm(np.diff(reach_of(path), axis=0), axis=2).max(1)
    top = np.minimum(SPIN * min(quick / QUICK, 1.0), SWEEP * step / np.maximum(far, 1e-6))
    slow = np.linalg.norm([hang.forward(q)[-1][:3, 3] - hang.forward(path[0])[-1][:3, 3] for q in path[1:]], axis=1) < HOLD_BACK
    top[slow] = np.minimum(top[slow], 2 * LINE * step[slow] / np.maximum(far[slow], 1e-6))
    v = np.r_[0.0, top, 0.0]                                                          # 걸음 경계의 속도. 빨라지고 느려지는 것도 SPIN(도/초²)까지
    v[1:-1] = np.minimum(top, np.r_[top[1:], top[-1]])
    v = v[:len(path)]
    v[-1] = 0.0
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * SPIN * step[i - 1]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * SPIN * step[i]))
    at = np.r_[0.0, np.cumsum(2 * step / np.maximum(v[:-1] + v[1:], 1e-3))]
    n = int(np.clip(np.ceil(at[-1] / TICK), 4, 99))
    ticks = np.linspace(0, at[-1], n + 1)
    points = np.stack([np.interp(ticks, at, path[:, j]) for j in range(6)], 1)
    fast = np.linalg.norm(np.diff(reach_of(curve(points)), axis=0), axis=2).max() * 8 * n / at[-1]      # 점 사이를 잇는 곡선에서 가장 빠른 곳(mm/초)
    return points, float(at[-1] * max(1.0, fast / SWEEP))


def curve(points):
    """로봇이 점 사이를 부드럽게 이을 때 지나는 길. 점들만 보면 그 사이가 빠지므로 이것으로 여유를 본다."""
    n = len(points)
    return CubicSpline(np.arange(n), points, bc_type="clamped")(np.linspace(0, n - 1, (n - 1) * 8 + 1))


def same_wrist(way):
    """clear_path의 wrist. 가는 동안 손목을 뒤집으면 0"""
    return 0 if way[0, 4] * way[-1, 4] < 0 else 1 if way[-1, 4] > 0 else -1


def spot_tools(folder, board, name, rows=None, eyes=None):
    """걸이판 사진 한 장에서 (name이 걸린 번호, [(다른 공구, 번호)], [(치수 없는 것, 번호, 자리)], 비었는지 모르는 후크).
    hung_where.find와 같은 판정을 쓰되, 상관없는 후크 하나를 모르겠다고 멈추지 않고 사람에게 묻게 돌려준다."""
    from gt_task.board_cycle import detect
    from gt_vision.rack_scan import OUT, SURE, holding, on_board, patch
    data = json.loads((folder / "views.json").read_text())
    view, K = data["views"][-1], np.array(data["K"])
    T, image = np.array(view["camera"]), cv2.imread(str(folder / f"{view['name']}.png"))
    depth = cv2.imread(str(folder / f"{view['name']}_depth.png"), -1)
    rack = board.rack
    axes, origin = np.stack([rack.r, rack.u, rack.n]), rack.hooks[0][1]
    hooks = {n: axes @ (board.hooks[i]["shape"][1] - origin) for n, i in enumerate(board.order, 1)}
    holes = (np.asarray(board.holes).reshape(-1, 3) - origin) @ axes.T
    mine, known, things, used = set(), {}, {}, set()
    for d in sorted(detect(image, eyes) if rows is None else rows, key=lambda d: -d["conf"]):
        if d["conf"] < SURE:
            continue
        mask = np.zeros(depth.shape, np.uint8)
        cv2.fillPoly(mask, [np.int32(d["outline"])], 1)
        P = on_board(depth, mask, K, T, origin, axes)
        P = P[(P[:, 2] > OUT[0]) & (P[:, 2] < OUT[1])]
        held, tool = tuple(holding(P, hooks) or ()), d["name"].removesuffix("(바로)")
        if len(P) < 30 or held and used.issuperset(held):     # 바로 세워 본 사진과 돌려 본 사진에서 두 번 나온다
            continue
        if tool == name:
            if held:
                mine.add(held)
        elif len(held) == (2 if board.sizes.get(tool, {}).get("way") == "head" else 1) and tool in board.sizes and tool not in known:
            known[tool] = list(held)
        else:
            things[tool, held] = lump(P, axes, origin)
        used.update(held)
    if len(mine) > 1:
        raise Stop(f"{name}가 두 곳에 보입니다: {sorted(mine)}")
    clean, flat = without_rods(image, depth, K, T, rack)
    unsure = [n for n, h in hooks.items() if n not in used
              and not all(patch(clean, flat, K, T, origin, axes, h + [0, up, 0], holes)[0] for up in (0, 40))]
    return list(*mine), list(known.items()), [(t, list(h), g) for (t, h), g in things.items()], unsure

SOFT = 10                     # 빈손으로 폭을 다시 맞출 때의 힘(N)
ENTER = 7.0                   # 벌린 폭이 공구보다 적어도 이만큼(mm)은 커야 감싸러 들어간다


class Give(Look):
    """재기와 빼기는 Look과 Take의 것이고, 뺀 뒤에 할 일만 바꾼다."""
    tug = tool_give.PULL
    straight_out = True          # 몽키: 꺾인 데서 구멍 높이가 9mm 필요한데 12mm다. 이미 끼워져 있어 맞출 필요가 없다
    recenter, shift_limit = True, (16.0, board_take.SHIFT_LIMIT[1])      # 두 후크 가운데에서 자루가 후크에 닿는 데까지가 약 14mm다
    waiting = measured = False
    home_first = True
    only_look = False            # 찾고 재기까지만. 공구를 건드리지 않는다
    last = leave = None          # 마지막으로 찍은 자세, 빼러 출발할 자세
    felt = None                  # 판에 닿는 데까지 재고 계획보다 더 들어간 거리. 재지 않았으면 None
    frames = None                # 돌리면서 뺄 때 self.pull의 점마다 손의 자세
    things = ()                  # 치수가 없어 사진에서 잰 모양으로 피하는 공구들
    stand_at = None               # 걸이판 전체를 찍고 서 있는 자세. 번호를 받았으면 None
    plan_text = "공구를 재고 빼서 홈포즈로 가져옵니다. 로봇이 멈출 때까지 가까이 오지 마세요."

    def connect_gripper(self):
        super().connect_gripper()
        self.go_home(self.empty_hand())

    def empty_hand(self):
        """끝까지 닫혀 손가락끼리 닿아도 '잡음' 신호가 켜진다. 폭이 거의 0이면 빈손이다."""
        width = self.rg.width()
        if self.held is None and 0 <= width <= EMPTY:
            self.rg.check_ready()
            return width
        return super().empty_hand()

    def attach(self):
        """잰 뒤에 Look이 자리를 다시 잡아도(choose) 사진에서 잰 공구를 빠뜨리지 않는다."""
        for t in self.things:
            if not any(t is o for o in self.others):
                self.others.append(t)
                self.hung.insert(0, t)

    def setup(self, name, *args, **kw):
        self.tool_name, self.planned = name, False
        super().setup(name, *args, **kw)
        self.attach()

    def guess(self, name, scene):
        """몇 번에 걸렸는지 모를 때, 걸이판 지도만 쓰려고 이 공구를 걸 수 있는 아무 자리나 넣는다."""
        rack, tools = hang.load(scene)
        if name not in tools:
            raise Stop(f"{name} 치수가 없습니다. 있는 것: {', '.join(tools)}")
        n = len(rack.hooks)
        for hooks in [[i] for i in range(1, n + 1)] if tools[name]["way"] == "hole" else [[i, i + 1] for i in range(1, n)]:
            try:
                self.setup(name, hooks, scene)
                return
            except Stop as e:
                why = e
        raise Stop(f"{name}: 걸 수 있는 후크가 없습니다. {why}")

    def rack_way(self, width):
        """홈포즈에서 걸이판 전체가 보이는 자리까지"""
        way = between(HOME, overview.RACK)
        if any(hang.cramped(q, width, self.rack, self.table, self.sticks, []) for q in way):
            raise Stop("걸이판 전체를 보러 가는 길에 여유가 없습니다.")
        return way

    def find_hooks(self, name, scene):
        """걸이판 전체를 한 장 찍어 공구마다 몇 번 후크인지 찾는다. 그만두면 False, 못 찾으면 Stop."""
        try:
            from gt_task.board_cycle import Board
        except ImportError as e:
            raise Stop(f"걸린 공구를 찾는 기능을 불러올 수 없습니다. {e}") from e
        try:
            ToolEyes().close()                               # 팔이 움직이기 전에 인식 모델이 켜지는지부터 본다
        except NoEyes as e:
            raise Stop(f"공구를 알아보는 모델을 쓸 수 없습니다. {e}") from e
        board = Board(scene)
        self.guess(name, scene)
        back = self.begin()
        width = self.empty_hand()
        self.clear_path(back, [width], [])
        way = self.rack_way(width)
        if not self.space.clear(way):                        # 무엇이 걸렸는지 아직 모르니 깊이로 본 빈 곳으로만 간다
            log.warning("걸이판 전체를 보러 가는 길을 카메라로 다 확인하지는 못했습니다.")
            if self.ask("  팔 둘레와 걸이판 앞이 비었으면 Enter = 계속, q = 끝내기: ", "둘레를 확인하세요") != "":
                raise Stop("움직이지 않고 끝냈습니다.")
        if not self.ready_for("둘레를 비우고 홈포즈로", back[0]):
            return False
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        if not self.ready_for("걸이판 전체가 보이는 자리로", HOME):
            return False
        self.travel(way, "이동: 걸이판 전체가 보이는 자리로")
        if not self.ready_for("걸이판 찍고 찾기", way[-1]):
            return False
        self.shots = [self.look("걸이판 찍기")]
        folder = Path(settings.DATA_DIR) / time.strftime("find_%Y%m%d_%H%M%S")
        folder.mkdir()
        self.save(folder)
        log.info(f"걸이판 사진: {folder}")
        try:
            hooks, others, things, unsure = spot_tools(folder, board, name)
        except NoEyes as e:
            raise Stop(f"공구를 알아보는 모델이 꺼졌습니다. {e}") from e
        beside = {t: h for t, h, *_ in [*others, *things]}
        (folder / "found.json").write_text(json.dumps(dict(tool=name, hooks=hooks, beside=beside, unsure=unsure), ensure_ascii=False))
        if not hooks:
            raise Stop(f"걸이판에 {name}가 보이지 않습니다. 찾은 것: {beside or '없음'}")
        board.verify()
        log.info(f"{name}는 {', '.join(map(str, hooks))}번에 있습니다. 옆에 걸린 것: {beside or '없음'}")
        self.things = [g for *_, g in things]
        self.setup(name, hooks, scene, others)
        if unsure and self.ask(f"  {', '.join(map(str, unsure))}번 후크가 비었는지 확실하지 않습니다. 눈으로 보고 비었으면 Enter = 계속, q = 끝내기: ",
                               "후크가 비었는지 보세요") != "":
            raise Stop("움직이지 않고 끝냈습니다.")
        self.stand_at = np.array(way[-1], float)
        return True

    def clear_path(self, path, *args, **kw):
        if self.stand_at is None or not np.allclose(path, self.stand_at):      # 전체를 찍고 이미 서 있는 자리는 길이 아니다
            super().clear_path(path, *args, **kw)

    def come_in(self, way, width):
        """걸이판 전체를 찍는 자리는 원래 FRONT보다 사람 쪽이다. 거기서는 안으로 들어오기만 하면 되고, 들어온 뒤에는 늘 하던 검사를 한다."""
        ys = [max((P[:, 1] + r).max() for P, r in (body(q, ARM_POST), body(q, hang.PARTS))) for q in way]
        inside = next((i for i, y in enumerate(ys) if y <= board_take.FRONT), len(way) - 1)
        if np.diff(ys[:inside + 1]).max(initial=-1) > 1:
            raise Stop("사람 쪽으로 더 나갑니다.")
        if any(hang.cramped(q, width, self.rack, self.table, self.sticks, self.hung) for q in way[:inside]):
            raise Stop("이동 중 팔이나 손가락에 여유가 없습니다.")
        self.clear_path(way[inside:], [width], self.hung, wrist=same_wrist(way))

    def orders(self, qs):
        """찍은 뒤 홈포즈로 돌아가지 않으니, 서 있는 자리에서 다 찍고 공구 앞에 설 때까지 덜 도는 순서로 찍는다."""
        start = HOME if self.stand_at is None else self.stand_at
        ends = self.before_tool() or [HOME]
        return sorted(((min(turning([start, *way, end]) for end in ends), list(way)) for way in permutations(qs)), key=lambda o: o[0])

    def before_tool(self):
        """등록한 치수대로 걸려 있다고 보고 공구 앞에 설 자리. 순서를 고를 때만 쓴다. 갈 길은 잰 뒤에 다시 계산한다."""
        at = hang.points(self.tool, self.hooks, self.rack)[-1][1] + self.rack.n * hang.AWAY
        before = self.wrist, self.camera_up
        self.camera_up = HOME_WRIST < 0
        try:
            for self.wrist in (HOME_WRIST, -HOME_WRIST):                       # plan이 정하는 차례와 같다
                try:
                    q = self.front(at, self.tool, self.over_desk(SPOT[2]))
                    self.clear_path([q], [self.wide], self.hung, wrist=self.wrist)
                    return [q]
                except Stop:
                    continue
            return []
        finally:
            self.wrist, self.camera_up = before

    def views(self, width):
        """마지막 사진을 찍은 뒤 홈포즈로 돌아가지 않는다. 그 자리에서 재고 바로 공구로 간다."""
        self.planned = False                                 # 찍는 자리가 바뀌면 빼러 가는 길도 다시 계산한다
        first, *paths, home = super().views(width)
        if self.stand_at is not None:                         # 전체를 찍은 자리에서 바로 간다. 막히면 홈포즈를 거친다
            way = between(self.stand_at, first[-1])
            try:
                self.come_in(way, width)
                first = way
            except Stop as e:
                log.info(f"전체를 찍은 자리에서 바로 가는 길이 없어 홈포즈를 거칩니다. {e}")
                first = np.vstack([between(self.stand_at, HOME), first[1:]])
        paths = [first, *paths]
        self.last, self.way_home = home[0], home
        return [*paths, home[:1].repeat(2, 0)]

    def preview(self):
        self.views(self.wide)
        for move in self.check():
            log.info(f"{move.name}: {move.path[-1].round(1).tolist()}도")
        log.info("찍은 자리에서 바로 공구로 갑니다." if np.allclose(self.leave, self.last) else "찍은 뒤 홈포즈를 거쳐 공구로 갑니다.")

    def inspect(self, measure):
        return super().inspect(partial(self.measure_near, measure))

    @staticmethod
    def measure_near(measure, shots, rack, hooks, tool):
        """많이 밀려 걸린 망치는 예상한 자리에서 안 재진다. 재는 자리를 옆으로 옮겨 다시 재고, 옮긴 만큼 더한다."""
        if tool["way"] == "hole":
            return on_hook(shots, rack, hooks[0], tool)
        first = measure(shots, rack, hooks, tool)
        if first.ok or tool["way"] != "head":
            return first
        for dx in (8, -8):
            m = measure(shots, rack, [(name, p + dx * rack.r, kind) for name, p, kind in hooks], tool)
            if m.ok:
                return m._replace(side=m.side + dx, spots=tuple((down, x + dx, w) for down, x, w in m.spots))
        return first

    def choose(self, m):
        super().choose(m)
        self.measured = True

    def begin(self):
        """재기 전에는 원래대로 시작하고, 잰 뒤에는 서 있는 자리에서 출발할 자리까지만 간다."""
        if self.measured:
            return between(self.last, self.leave)
        return super().begin() if self.stand_at is None else between(self.stand_at, self.stand_at)

    def wrist_on(self, way):
        """아랫줄 공구는 손목을 뒤집고 찍는다. 거기서 바로 못 가면 손목을 되돌리며 홈포즈로 간다."""
        return same_wrist(way)

    def direct(self, go):
        """찍은 자리에서 손가락을 벌리고 공구 앞으로 바로 가는 길. 막히면 None."""
        if self.last is None:
            return None
        way, side = between(self.last, go[-1]), 1 if self.last[4] > 0 else -1
        try:
            self.clear_path(way[:1], range(int(self.wide + SLIP) + 1), self.hung, wrist=side)
            self.clear_path(way, [self.wide], self.hung, wrist=side if self.last[4] * go[-1, 4] > 0 else 0)
        except Stop as e:
            log.info(f"찍은 자리에서 바로 가는 길이 없어 홈포즈를 거칩니다. {e}")
            return None
        return way

    def tilt_out(self, moves, lean):
        """휜 후크의 꺾인 데에서는 공구를 막대 방향에 맞춰 돌리며 뺀다. 세운 채로 빼면 몽키 구멍이 낀다(12-30 실기에서 후크가 튕김)."""
        lift = moves[2].path
        F, T = hang.forward(lift[-1])[-1], self.carried(lift[-1])
        G = np.linalg.inv(T) @ F                                # 공구에서 본 손
        r, origin = self.rack.r, self.hooks[0][1]
        frames = [F]
        for out, up, deg in tilted(self.tool, lean):
            A = np.eye(4)
            A[:3, :3] = Rotation.from_rotvec(-r * np.radians(deg)).as_matrix() @ T[:3, :3]
            A[:3, 3] = origin + self.rack.n * out + self.rack.u * up + r * ((T[:3, 3] - origin) @ r)
            frames.append(A @ G)
        away = hang.forward(moves[4].path[-1])[-1]              # 후크를 벗어난 뒤에는 다시 세우면서 물러난다
        out, back = sweep(frames), sweep([frames[-1], away])
        out = posture.follow(lift[-1], out)
        back = None if out is None else posture.follow(out[-1], back)
        if back is None or len(out) > 100 or len(back) > 100:
            raise Stop(f"돌리면서 빼는 길이 끊깁니다({'빼는' if out is None else '물러나는'} 중).")
        both = (self.expected, self.wide)
        self.clear_path(out, both, self.others, True, near=True, wrist=self.wrist)
        self.clear_path(back, [self.expected], self.others, True, wrist=self.wrist)
        self.pull = np.array([self.pull[0], *[f[:3, 3] + TCP_LENGTH * f[:3, 2] for f in frames]])
        self.frames = [None, *frames]
        return [*moves[:3], moves[3]._replace(path=out), moves[4]._replace(path=back)]

    def fingers(self, width):
        if self.tool.get("feel") and self.held is None and self.felt is None and width < self.expected:
            return self.deep_grip(width)
        return super().fingers(width)

    def deep_grip(self, width):
        """걸이판까지의 거리는 계산과 3~6mm 달랐다. 감싼 채 판에 닿을 때까지 밀어 보고, 닿은 데서 잡는다."""
        self.feel_board()
        for left in (2, 1, 0):
            got = super().fingers(width)
            if not got[1] or got[0] <= self.expected + LEDGE or not left:
                return got
            log.info(f"폭 {got[0]:.1f}mm로 넓게 잡혀, 벌리고 {REGRIP:.0f}mm 머리 쪽으로 옮겨 다시 잡습니다.")
            wide, stuck = super().fingers(self.wide)
            if stuck or abs(wide - self.wide) > 5:
                raise Stop(f"손가락이 {self.wide:.0f}mm로 벌어지지 않았습니다(지금 {wide:.1f}mm).")
            z = hang.forward(self.robot.posj())[-1][:3, 2]
            down = -self.rack.u + z * (self.rack.u @ z)
            self.creep(down / np.linalg.norm(down) * REGRIP, CREEP)

    def feel_board(self):
        time.sleep(0.5)                                      # 팔이 선 다음의 힘을 기준으로 삼는다
        F = hang.forward(self.robot.posj())[-1]
        z, force = F[:3, 2], self.robot.push()
        try:
            self.creep(z * FEEL, CREEP, force)
        except Touched:
            end = time.monotonic() + 3
            while self.robot.busy():
                if time.monotonic() > end:
                    raise Stop("판에 닿은 뒤 팔이 멈추지 않습니다.") from None
                time.sleep(0.05)
        else:
            raise Stop(f"{FEEL:.0f}mm를 더 넣어도 걸이판에 닿지 않아 잡지 않았습니다.")
        far = float((hang.forward(self.robot.posj())[-1][:3, 3] - F[:3, 3]) @ z)
        self.creep(-z * EASE_OFF, 5.0)
        self.felt = far - EASE_OFF
        self.glide = None                                    # 쥔 자리가 계획과 달라졌다. 여유를 본 길이 아니므로 잇지 않고 한 번 섰다가 간다
        log.info(f"판까지 {far:.1f}mm 더 들어갔습니다. 계획보다 {self.felt:.1f}mm 깊이 잡습니다.")

    def creep(self, v, speed, base=None):
        """손 방향은 그대로 두고 v만큼 천천히 곧게 간다. base를 주면 거기서 PRESS만큼 힘이 달라질 때 Touched"""
        q, mm = self.robot.posj(), float(np.linalg.norm(v))
        F, poses = hang.forward(q)[-1], []
        for part in np.linspace(0, 1, max(3, int(mm / 0.5) + 1))[1:]:
            T = F.copy()
            T[:3, 3] += v * part
            poses.append(T)
        path = posture.follow(q, poses)
        if path is None:
            raise Stop("손끝을 더 넣을 길이 없습니다.")
        there, seconds = self.left(path[-1]), mm / speed + 1

        def left():
            if base is not None:
                force = float(np.linalg.norm(self.robot.push() - base))
                if force > PRESS:
                    log.info(f"걸이판에 닿았습니다({force:.1f}N).")
                    raise Touched("걸이판에 닿았습니다.")
            return there()
        self.watch(lambda: self.robot.start_spline(path[1:], seconds), left, seconds * 2 + 8, "이동: 손끝 깊이 맞추기")

    def soft_pull(self, lift, out):
        """더 깊이 잡은 만큼 빼는 길도 옮긴다. 마지막 점은 그대로 두어 원래 계산한 자리에서 끝난다."""
        if self.felt is not None:
            now = hang.forward(self.robot.posj())[-1]
            moved = now[:3, 3] - hang.forward(lift.path[0])[-1][:3, 3]
            self.pull = np.array([*(np.array(self.pull[:-1]) + moved), self.pull[-1]])
        super().soft_pull(lift, out)

    def missed(self, way):
        """도로 벌리고 들어온 길로 뒤로 빠진다. 공구는 후크에 걸린 그대로다."""
        width, got = self.fingers(self.wide)
        if got or not abs(width - self.wide) <= 5:
            raise Stop(f"헛잡은 뒤 손가락이 다 벌어지지 않아 그 자리에 멈췄습니다({width:.0f}mm).")
        self.follow([self.robot.posj(), *way[::-1]], "이동: 뒤로 빠지기")
        log.info("헛잡아서 뒤로 빠졌습니다. 공구는 걸린 그대로입니다. 다시 말하면 홈포즈부터 다시 합니다.")

    def pull_goal(self, k, goal, b):
        if self.frames is None:
            return super().pull_goal(k, goal, b)
        return [*b, *mat_to_pose(self.frames[k], goal)[3:]]

    def plan(self, spot):
        """책상에 놓는 길에서 빼는 데까지만 쓰고, 거기서 바로 홈포즈로 온다."""
        self.frames = None
        moves = super().plan(spot)
        moves = moves[:[m.name for m in moves].index("뒤로 물러나기") + 1]
        if "error" in self.tool and self.hooks[0][2] == "bent":
            straight = moves
            for lean in LEANS:                               # 30도에서 틈이 가장 넓다. 팔이 안 닿으면 덜 기울인다
                try:
                    moves = self.tilt_out(straight, lean)
                    break
                except Stop as e:
                    why = e
            else:
                raise why
        way = self.bring(moves[-1].path[-1])
        self.glide = self.join(moves[-1].path, way)
        way_in = self.direct(moves[0].path)
        self.leave = np.array(HOME, float) if way_in is None else self.last
        if way_in is not None:
            moves[0] = moves[0]._replace(path=way_in)
        return [*moves, Move("공구를 들고 홈포즈로", way, False, self.release)]

    # 손목을 뒤집은 홈에서는 손을 대지 않아도 힘 센서가 옆으로 4.3N을 가리켰다(12-30 실기). 3N까지만 받으면 끝없이 기준을 못 잡는다
    calm = dict(rest=8.0, measure=2.0)

    def join(self, back, way):
        """물러나기와 홈포즈로 가기를 이은 길. 이어서 여유가 모자라면 None이고, 그때는 전처럼 한 번 섰다가 간다."""
        if self.quick <= 1:
            return None
        glide = smooth(back, way, self.quick)
        path = curve(glide[0])
        try:
            self.clear_path(path, [self.expected], self.others, True, wrist=same_wrist(path))
        except Stop as e:
            log.info(f"이어서 가기에는 여유가 모자라 한 번 섰다가 갑니다. {e}")
            return None
        return glide

    def bring(self, q):
        """q에서 홈 자리로 가져오는 길. 손잡이가 사람 쪽을 보는 손목 자세 가운데 손끝이 가장 덜 움직이는 것을 쓴다."""
        side, ways, why = 1 if handle_up(self.tool_name) else -1, [], "홈포즈에서 손잡이가 사람 쪽을 보지 않습니다."
        for end in home_ends():
            if side * self.carried(end)[1, 1] < np.cos(np.radians(TOWARD)):
                continue
            way = between(q, end)
            tips = np.array([(F := hang.forward(p)[-1])[:3, 3] + TCP_LENGTH * F[:3, 2] for p in way])
            ways.append((round(np.linalg.norm(np.diff(tips, axis=0), axis=1).sum()), np.abs(end - q).max(), len(ways), way))
        for *_, way in sorted(ways, key=lambda w: w[:3]):
            try:
                self.clear_path(way, [self.expected], self.others, True, wrist=same_wrist(way))
                self.clear_path(way[-1:], range(max(0, int(self.expected) - 3), int(self.release) + 4), self.others, wrist=same_wrist(way[-1:]))
                back = between(way[-1], HOME)                # 건넨 뒤 빈손으로 홈포즈까지
                self.clear_path(back, [self.release], self.others, wrist=same_wrist(back))
                return way
            except Stop as e:
                why = e
        raise Stop(why)

    def check(self):
        if self.planned:                                     # 잡을 곳을 고르며 이미 계산했다. 그 뒤로 바뀐 것이 없다
            return self.moves
        self.moves, why = None, ""
        self.attach()
        for self.wrist in (HOME_WRIST, -HOME_WRIST):
            self.camera_up = HOME_WRIST < 0                  # 지금 홈은 카메라가 아래여야, 새 홈은 위여야 홈포즈에서 손잡이가 사람 쪽을 본다
            try:
                self.moves = self.plan(SPOT)
                self.planned = True
                return self.moves
            except Stop as e:
                why = e
        raise Stop(f"빼서 건넬 길이 없습니다. {why}")

    def ready_for(self, name, q, prompt=None):
        stay = self.last is not None and self.leave is not None and np.allclose(self.leave, self.last)
        if name == "홈포즈로 복귀" or name == "둘레를 비우고 홈포즈로" and (stay if self.measured else self.stand_at is not None):
            return True                                      # 움직이지 않으니 묻지 않는다
        if name == "걸린 공구 재기":
            q = self.last
        elif name == "손가락 벌리기":
            q = self.leave
        elif name.startswith("책상에 놓기"):
            name = "당기면 놓기"
        if self.felt is not None and name.startswith("위로 들고"):      # 재고 옮긴 만큼 계획과 다르다
            q = self.robot.posj()
        return super().ready_for(name, q, prompt)

    def check_held(self):
        super().check_held()
        if self.waiting:
            self.check_stop()                                # 기다리는 동안에도 q로 멈춘다. 공구는 쥔 채다

    def open_hand(self):
        """빼기 전에는 그냥 벌리고, 공구를 쥐고 있으면 사람이 당길 때까지 기다렸다가 벌린다."""
        holding = self.held is not None
        if holding:
            self.waiting = True
            try:
                tool_give.wait_pull(self, self.tug)
            finally:
                self.waiting = False
        if not holding:
            return self.spread()
        super().open_hand()
        self.finish(self.moves[-1].path[-1])

    def spread(self):
        """그리퍼는 세게 조금만 움직이면 3mm쯤 지나친다(12-30 실기: 25.5mm로 보냈는데 22.3mm). 약하게 다시 맞춘다."""
        usual = self.force
        for force in (usual, SOFT, SOFT):
            self.force = force
            try:
                width, got = self.fingers(self.wide)
            finally:
                self.force = usual
            if not got and abs(width - self.wide) < SLIP:
                return
            log.info(f"손가락 폭 {width:.1f}mm. {self.wide:.1f}mm로 다시 맞춥니다.")
        if got or not self.expected + ENTER <= width < self.wide + SLIP:      # 좁은 쪽은 공구가 들어갈 만큼이면 된다
            raise Stop(f"손가락이 {self.wide:.0f}mm로 벌어지지 않았습니다(지금 {width:.1f}mm).")

    def finish(self, q):
        """놓은 뒤에는 팔이 저절로 움직이지 않는다. 손목이 홈포즈와 다르면 사람이 비킨 것을 확인받고 되돌린다."""
        if np.allclose(q, HOME):
            self.ask("  공구를 빼고 손을 치운 뒤 Enter: ", "공구를 가져가세요")
            return
        how = "손목이 제자리에서 돕니다" if q[4] * HOME_WRIST > 0 else "손목을 뒤집느라 팔이 앞으로 크게 나갔다 옵니다"
        if self.ask(f"  공구를 빼고 떨어진 뒤 Enter = 홈포즈로({how}), q = 이대로 끝내기: ", "공구를 가져가고 떨어져 주세요") != "":
            log.info("손목을 되돌리지 않고 끝냅니다. 다음에 시작할 때 먼저 홈포즈로 돌아갑니다.")
            return
        self.travel(between(q, HOME), "이동: 홈포즈로")

    def run(self):
        self.pull, self.measured, self.last, self.leave = not self.only_look, False, None, None
        self.felt = None
        try:
            done = super().run()
            if done and self.only_look:                      # 이 길은 views가 확인했다
                if not self.ready_for("재기를 마쳤으니 홈포즈로", self.last):
                    return False
                self.travel(self.way_home, "이동: 홈포즈로")
            return done
        finally:
            self.stand_at = None

    def find_and_run(self, name, scene):
        self.measured, self.last, self.leave, self.stand_at = False, None, None, None
        self.things = ()
        self.plan_text = "걸이판에서 공구를 찾고, 재고, 빼서 홈포즈로 가져옵니다. 로봇이 멈출 때까지 가까이 오지 마세요."
        return self.find_hooks(name, scene) and self.run()


def main():
    parser = argparse.ArgumentParser(prog="board_give", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="*", type=int, help="후크 번호. 안 적으면 사진으로 찾는다")
    hung_option(parser)
    step_option(parser)
    parser.add_argument("--tug", type=tool_give.parse_pull, default=tool_give.PULL, help="놓을 때까지 당기는 힘(N)")
    parser.add_argument("--look", action="store_true", help="찾고 재기까지만 하고 잡지 않는다")
    a = parser.parse_args()
    hung = read_hung(parser, a)
    if not a.hooks and (hung or a.what == "check"):
        parser.error("check와 --hung에는 후크 번호가 있어야 합니다.")
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    board_take.FRONT = np.inf                                # 사람 쪽으로 나가는 한계(y 400)를 끈다. 켜 두면 두 몽키(6, 8번)는 빼서 건넬 길이 없다(계산). 작업 중에는 사람이 떨어져 있어야 한다
    p = Give(settings.load())
    p.quick = QUICK
    p.go, p.tug, p.remote, p.only_look = not a.step, a.tug, no_window(), a.look
    try:
        if not a.hooks:
            p.find_and_run(a.tool, scene_dir())
            return
        p.setup(a.tool, a.hooks, scene_dir(), hung)
        p.preview() if a.what == "check" else p.run()
    except grip.GripError as e:
        raise Stop(str(e)) from e
    finally:
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    raise SystemExit(cli())
