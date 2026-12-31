"""잡은 공구를 후크에 걸 수 있는지 판단하고, 거는 동안의 팔 자세를 계산한다. 로봇은 움직이지 않는다. 길이는 mm.

  ros2 run gt_control hang                   모든 공구와 후크의 결과를 보여 준다
  ros2 run gt_control hang --scene 폴더       scene.json과 hooks.json이 있는 폴더. 기본은 docs/scene. 공구 치수는 tools.json에서 읽는다

거는 방법은 세 가지다. hole은 공구의 구멍을 후크 하나에 끼우고, head는 머리를 후크 두 개에 얹고,
fork는 벌어진 두 손잡이 사이로 후크 하나를 넣어 갈라진 곳을 얹는다(롱노즈). fork만 손잡이를 옆에서 비스듬히 잡는다.
공구는 손잡이를 잡았고, 거는 쪽이 위이며, 공구의 넓은 면이 손의 방향과 수직이라고 본다.
카메라가 손 아래쪽에 있으면 후크와 공구의 구멍이 화면 밖으로 나간다. 후크 앞에서 눈으로 맞추는 공구만 위쪽을 먼저 쓰고,
나머지는 board_return과 hang_run이 위와 아래를 견줘 팔이 덜 도는 쪽을 쓴다(easier).
구멍 위치는 잡은 점에서 계산하므로 카메라로 다시 보지 않는다. 손안에서 미끄러지면 그만큼 틀린다."""
import argparse
import json
import os
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from rclpy.logging import get_logger
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from gt_control.common.auto_calib import forward
from gt_control.common.grasp import RUBBER, tip_length
from gt_control.common.posture import FLOOR, LIMIT, SELF, floor_gap, follow, problem, solutions, turn
from gt_control.common.space import ARM, balls, between, body, own_gap
from gt_control.common.tool_shoot import HOME, TCP_LENGTH
from gt_voice.tools import known

log = get_logger("hang")
SIZES = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../docs/scene/tools.json"))

# 후크 치수. 자를 댄 사진 6장에서 쟀다(1mm쯤 오차). FLAT, REACH는 걸이판 면에서 잰 길이라 반달판 두께가 들어 있다.
# 곧은 후크는 휜 후크를 꺾이기 전에서 자른 것이다. 자른 길이를 재면 고친다
# 휜 끝은 45도로 꺾여 있다(2026-12-28 옆에서 찍은 사진으로 43~45도를 재고 45도로 정함). 꺾인 부분의 길이 13.6mm는 그대로다
ROD, FLAT, REACH, RISE, PLATE = 5.5, 43.5, 53.1, 9.6, 4.0
BOW = 0.0                     # 곧은 후크의 끝이 들린 높이. 판에서 직각으로 나온다(사진의 0~2.5도는 자가 기울어 나온 값). 실제로 들렸으면 적는다
LEANS = (30.0, 20.0, 0.0)     # 휜 후크에 구멍을 끼울 때 기울이는 각도. 팔이 안 닿으면 다음 것
STAND = (2.5, -5.5)           # 꺾인 곳에서 막대를 따라 이만큼 바깥부터 이만큼 안쪽까지 공구를 세운다
ERROR = 4.0                   # 구멍이 한쪽으로 이만큼 빗나가도 들어가야 한다. 실기로 재서 고친다
BEFORE = (20.0, 60.0, 100.0)  # 후크 끝에서 이만큼 앞까지 한 번에 간다. 공구가 걸릴 것 같으면 더 멀리서 곧게 들어간다
ENTER = 15.0                  # fork를 넣을 때 갈라진 곳이 후크 끝보다 이만큼 높다. 손잡이 사이는 아래로 갈수록 넓다
DROP = 3.0                    # fork는 후크보다 이만큼 위에서 놓는다. 갈라진 점을 몇 mm 틀려도 후크를 누르지 않는다
OVER = 8.0                    # 머리를 얹을 때 후크 끝보다 이만큼 높이 넘어간다
SPARE = 5.0                   # 공구와 후크 판 사이에 남기는 거리
AWAY = 120.0                  # 놓은 뒤 뒤로 빠지는 거리
CLOSE = 20.0                  # 손, 팔이 걸이판과 후크에서 떨어져 있어야 하는 거리
TOOL_CLOSE = 12.0             # 든 공구가 걸이판과 후크, 걸려 있는 공구에서 떨어져 있어야 하는 거리
BESIDE = 6.0                  # 후크에 들어간 뒤 옆의 후크와 공구에서 떨어져 있어야 하는 거리
OPEN = 12.0                   # 놓을 때 공구 폭보다 이만큼 더 벌린다
WEIGHT = np.array([2, 2, 2, 1, 1, 0.5])      # 팔을 크게 움직이는 관절일수록 덜 돌린다. 제자리에서 도는 J6이 가장 싸다
WORTH = 0.85                  # 관절이 도는 합계(turned)가 이만큼보다 적어야 다른 길로 바꾼다
RANGE = np.array([*LIMIT[:5], 200.0])          # J6만 조금 넓게 쓴다. 180도에서 막으면 50도 돌 것을 팔 전체로 돌아간다. 실제 한계는 360도다
ROOM = 2.0                    # 쓰기로 한 관절 범위 끝까지 적어도 이만큼(도) 남긴다. 로봇의 실제 한계는 더 넓다
TURNS = (0, 10, -10, 20, -20, 30, -30, 40, -40)       # 정면으로 안 닿을 때 손을 좌우로 트는 각도
TABLE_WIDTH = 1.0             # table_z를 잴 때의 손가락 폭. ruler_hold.yaml의 table_width와 같은 값
# 벌어진 롱노즈의 뼈대(가로, 갈라진 곳에서 위로). 날 끝에서 손잡이 끝까지. 2026-12-29에 자를 대고 찍은 사진 한 장에서 어림했다
SHAPE = (13, 68), (11, 40), (9, 8), (20, -20), (33, -42), (39, -60), (40, -74)
PARTS = balls([p for p in ARM if p[0] >= 2] + [(5, (0, 0, 20), (0, 0, 120), 55), (5, (-30, 78, 15), (95, 78, 15), 50)])
FINGER = 14.5                 # 손가락을 감싸는 반지름. RG2 모형의 폭 20, 두께 11.4에 손끝 고무를 더해 감싼다


class Rack(NamedTuple):
    n: np.ndarray             # 판에서 로봇 쪽으로
    r: np.ndarray             # 판을 따라 수평. 로봇이 볼 때 오른쪽(열 번호가 커지는 쪽)
    u: np.ndarray             # 판을 따라 위로
    hooks: list               # [(이름, 막대가 시작하는 점, 종류)]


class Fit(NamedTuple):
    ok: bool
    margin: float             # 위아래나 좌우로 빗나가도 되는 거리
    why: str


class Step(NamedTuple):
    name: str
    q: np.ndarray
    tool: np.ndarray          # 공구 자세(4x4). 원점은 구멍 중심이나 머리 밑면, 축은 (가로, 위, 판 바깥)
    held: bool


def written(folder):
    """파일에 적힌 (공구 치수, 읽은 파일). 폴더의 tools.json, hooks.json 안의 "tools"(시험용과 옛 스캔), 위 폴더의 tools.json 차례로 찾는다. 없으면 ({}, None)"""
    folder = os.path.abspath(folder)
    for where, name in ((folder, "tools.json"), (folder, "hooks.json"), (os.path.dirname(folder), "tools.json")):
        path = os.path.join(where, name)
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            if name == "tools.json":
                return data, path
            if "tools" in data:
                return data["tools"], path
    return {}, None


def sizes(folder):
    """(공구 치수, 읽은 파일). docs/scene의 tools.json을 쓰는 폴더면 MongoDB의 값이 먼저다(docs/tool_db.md).
    MongoDB에 아직 없는 공구만 파일의 값을 쓴다. 치수 파일을 따로 둔 연습용, 시험용 폴더는 그 파일만 본다."""
    tools, path = written(folder)
    if path is None or os.path.realpath(path) != SIZES:
        return tools, path
    gone, new = known()
    stored = {name + end: item[key] for name, item in new.items() for key, end in (("hang", ""), ("hang_small", "_small"))      # wrench 문서에 wrench_small도 있다
              if isinstance(item.get(key), dict) and item[key].get("way")}
    left = {name: v for name, v in tools.items() if name.removesuffix("_small") not in gone | set(new)}
    merged = left | stored
    return {name: merged[name] for name in [*tools, *stored] if name in merged}, path


def stamp(folder):
    """쓰는 치수가 같으면 같은 값(bytes). 파일이든 MongoDB든 치수가 바뀌었는지 볼 때 쓴다."""
    return json.dumps(sizes(folder)[0], ensure_ascii=False, sort_keys=True).encode()


def load(folder):
    """(걸이판, 공구 치수). folder에 scene.json이 없으면 위 폴더의 것을 쓴다. docs/scene/layout1처럼 후크 배치만 따로 둔 폴더"""
    where = folder if os.path.exists(os.path.join(folder, "scene.json")) else os.path.dirname(os.path.normpath(folder))
    with open(os.path.join(where, "scene.json")) as f:
        scene = json.load(f)
    with open(os.path.join(folder, "hooks.json")) as f:
        setup = json.load(f)
    tools, path = sizes(folder)
    if path is None:
        raise FileNotFoundError(f"공구 치수 파일 tools.json이 없습니다: {folder}")
    hole = {(h["row"], h["col"]): np.array(h["xyz"], float) for h in scene["holes"]["list"]}
    n = np.array(scene["rack"]["normal"], float)
    n /= np.linalg.norm(n)
    r = np.cross([0, 0, 1.0], n)
    r /= np.linalg.norm(r)
    hooks = [(f"{h['row']}행 {h['cols'][0]}-{h['cols'][1]}열", np.mean([hole[h["row"], c] for c in h["cols"]], 0), h["type"]) for h in setup["hooks"]]
    return Rack(n, r, np.cross(n, r), hooks), tools


@lru_cache(maxsize=None)
def rod(kind):
    """옆에서 본 막대: 공들의 (판에서 나온 거리, 높이)"""
    lines = [[(0, 0), (FLAT, 0), (REACH, RISE)]] if kind == "bent" else [[(0, 0), (FLAT, 0)], [(0, 0), (FLAT, BOW)]]
    return np.array([np.add(a, np.subtract(b, a) * t) for knots in lines for a, b in zip(knots, knots[1:]) for t in np.linspace(0, 1, 60)])


def through(tool, kinds, depth):
    """공구의 가운데가 판에서 depth만큼 나와 있을 때, 공구 두께 안에 든 막대의 (아래, 위). 닿지 않으면 끝의 높이를 쓴다."""
    low, high = [], []
    for kind in kinds:
        P = rod(kind)
        away = np.maximum(np.abs(P[:, 0] - depth) - tool["thick"] / 2, 0)
        near = away < ROD / 2
        P, up = (P[near], np.sqrt((ROD / 2) ** 2 - away[near] ** 2)) if near.any() else (P[-1:], np.array([ROD / 2]))
        low.append((P[:, 1] - up).min())
        high.append((P[:, 1] + up).max())
    return min(low), max(high)


def depths(tool, hooks, before=BEFORE[0]):
    """공구의 가운데가 지나는, 판에서 나온 거리들. 바깥에서 안으로"""
    end = max(REACH if h[2] == "bent" else FLAT for h in hooks) + ROD / 2
    half = tool["thick"] / 2
    return np.arange(end + before + half, PLATE + SPARE + half - 1e-6, -1.0).tolist() + [PLATE + SPARE + half]


def fit(tool, hooks):
    """hooks: hole과 fork면 후크 하나, head면 (왼쪽, 오른쪽) 두 개. 로봇이 볼 때의 왼쪽이다."""
    if tool["way"] == "hole":
        tall = max(b - a for a, b in (through(tool, [hooks[0][2]], d) for d in depths(tool, hooks)))
        margin = (tool["hole"] - tall) / 2
        if "error" in tool and hooks[0][2] == "bent":            # 후크 앞에서 사람이 맞추는 공구. 기울여 끼울 때의 여유로 본다
            margin = lean_room(tool, LEANS[0])
            return Fit(margin >= tool["error"], margin, f"구멍 {tool['hole']:.0f}, {LEANS[0]:.0f}도 기울여")
        return Fit(margin >= ERROR, margin, f"구멍 {tool['hole']:.0f}, 지나는 막대 높이 {tall:.0f}")
    if tool["way"] == "fork":
        margin = (tool["gap"] - ROD) / 2
        return Fit(margin >= ERROR, margin, f"손잡이 사이 {tool['gap']:.0f}")
    half = np.linalg.norm(hooks[0][1] - hooks[1][1]) / 2
    between_rods = half - ROD / 2 - tool["neck"] / 2             # 손잡이가 막대에 닿기까지
    on_rods = min(tool["left"], tool["right"]) - half            # 머리가 막대 가운데를 벗어나기까지
    margin = min(between_rods, on_rods)
    return Fit(margin >= ERROR, margin, f"손잡이 옆 {between_rods:.0f}, 머리가 걸치는 여유 {on_rods:.0f}")


def slack(tool, hooks, shift, roll=0.0):
    """걸린 공구가 오른쪽으로 shift만큼 치우치고 자루 끝이 오른쪽으로 roll도 기울었을 때 옆으로 남는 여유. 음수면 그렇게 걸려 있을 수 없다."""
    if tool["way"] == "hole":
        return fit(tool, hooks).margin - abs(shift)
    half = np.linalg.norm(hooks[0][1] - hooks[1][1]) / 2
    lean = (OVER + ROD) * np.tan(np.radians(abs(roll)))          # 들고 나오는 동안 막대 옆을 지나는 자루가 기운 만큼
    beside = half - ROD / 2 - tool["neck"] / 2 - abs(shift) - lean
    on_rods = min(tool["left"] - shift, tool["right"] + shift) - half     # 머리는 양쪽 길이가 다르다
    return min(beside, on_rods)


def points(tool, hooks, rack, before=BEFORE[0]):
    """공구의 거는 점이 지나는 [(이름, 위치)]. 휜 막대의 모양을 따라 들어가고, 마지막에 내려 얹는다."""
    o, kinds = np.mean([h[1] for h in hooks], 0), [h[2] for h in hooks]
    out = []
    for d in depths(tool, hooks, before):
        low, high = through(tool, kinds, d)
        out.append((d, (low + high) / 2 if tool["way"] == "hole" else high + (ENTER if tool["way"] == "fork" else OVER)))
    keep = corners(out)
    rest = ROD / 2 + {"hole": -tool.get("hole", 0) / 2, "head": 0, "fork": DROP}[tool["way"]]
    o = o + rack.r * tool.get("aside", 0.0)                  # 두 후크의 가운데에서 오른쪽으로 치우쳐 걸 거리
    at = lambda d, up: o + rack.n * d + rack.u * up
    return [("밀어 넣기" if k else "후크 앞", at(*p)) for k, p in enumerate(keep)] + [("내려 걸기", at(keep[-1][0], rest))]


def lean_points(tool, hooks, rack, before=BEFORE[0], lean=0.0):
    """휜 후크의 꺾인 끝에서 구멍 공구를 lean도 기울여 끼우고 꺾인 곳을 지나며 세우는 [(이름, 위치, 기울기)].
    세운 채로 밀면 꺾인 곳에서 구멍의 위아래 여유가 4mm인데, 30도 기울이면 7mm를 넘는다(계산).
    공구를 움직이는 방향에 맞춰 돌리는 생각은 SKT-Hang(arXiv 2312.04936)을 참고했다."""
    o, bend = hooks[0][1], np.array([FLAT, 0.0])
    tip = np.array([REACH, RISE]) - bend
    length = np.linalg.norm(tip)
    tip, half, P = tip / length, tool["thick"] / 2, rod("bent")
    last, out = PLATE + SPARE + half, []
    for s in [*np.arange(FLAT + length + ROD / 2 + before + half, last, -2.0), last]:      # 막대를 따라 잰 거리
        deg = lean * float(np.clip((s - FLAT - STAND[1]) / (STAND[0] - STAND[1]), 0, 1))
        a = np.radians(deg)
        n, u = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])         # 공구의 두께 방향, 위 방향
        c = np.array([s, 0.0]) if s <= FLAT else bend + tip * (s - FLAT)
        away = np.maximum(np.abs((P - c) @ n) - half, 0)
        near = away < ROD / 2
        if near.any():                                       # 두께 안에 든 막대의 가운데에 구멍 가운데를 맞춘다
            v, w = (P[near] - c) @ u, np.sqrt((ROD / 2) ** 2 - away[near] ** 2)
            c = c + u * ((v - w).min() + (v + w).max()) / 2
        out.append(("밀어 넣기" if out else "후크 앞", o + rack.n * c[0] + rack.u * c[1], deg))
    return out + [("내려 걸기", o + rack.n * last + rack.u * (ROD - tool["hole"]) / 2, 0.0)]


def lean_room(tool, lean):
    """lean도 기울여 휜 후크에 끼우는 동안 구멍이 막대에서 가장 가까워질 때의 거리"""
    rack = Rack(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), [])
    P, room = rod("bent"), np.inf
    for _, at, deg in lean_points(tool, [("", np.zeros(3), "bent")], rack, BEFORE[0], lean)[:-1]:
        a = np.radians(deg)
        Q = P - at[[0, 2]]
        away = np.maximum(np.abs(Q @ [np.cos(a), np.sin(a)]) - tool["thick"] / 2, 0)
        near = away < ROD / 2
        if near.any():
            high = np.abs(Q[near] @ [-np.sin(a), np.cos(a)]) + np.sqrt((ROD / 2) ** 2 - away[near] ** 2)
            room = min(room, tool["hole"] / 2 - high.max())
    return float(room)


def leans(tool, hooks):
    """써 볼 기울기. 좋은 것부터"""
    if "error" in tool and hooks[0][2] == "bent":            # 덜 기울이면 여유가 모자란 공구
        return tuple(a for a in LEANS if lean_room(tool, a) >= tool["error"])
    return LEANS if tool["way"] == "hole" and hooks[0][2] == "bent" else (0.0,)


def corners(P, slack=0.7):
    """꺾은선에서 slack 안으로 곧은 곳의 점을 뺀다. 로봇이 덜 멈춘다."""
    P = np.asarray(P, float)
    a, b = P[0], P[-1]
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    off = np.abs((P[:, 0] - a[0]) * d[1] - (P[:, 1] - a[1]) * d[0])
    k = int(off.argmax())
    return [a, b] if off[k] <= slack or len(P) < 3 else corners(P[:k + 1], slack)[:-1] + corners(P[k:], slack)


def solid(tool):
    """공구를 덮는 (점들, 반지름). 좌표는 (가로, 위, 판 바깥), 원점은 거는 점. down은 거는 점에서 반대쪽 끝까지다.
    foot이 있으면 구멍 반대쪽 끝에 그 폭의 머리가 매달린다(몽키)."""
    r, down = tool["thick"] / 2, tool.get("down", 160.0)
    if tool["way"] == "hole":
        ring = tool["hole"] / 2 + 4
        P = [(ring * np.cos(a), ring * np.sin(a), 0) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        wide = tool.get("body", tool["width"]) / 2           # 가는 곳을 잡아도 자루 전체는 등록한 폭으로 본다
        P += [(x, -y, 0) for x in (-wide, wide) for y in np.arange(ring, down, 8)]
        P += [(ring * np.cos(a), ring * np.sin(a) - down + ring, 0) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        if "foot" in tool:
            wide = tool["foot"] / 2 - r
            P += [(x, -y, 0) for x in np.linspace(-wide, wide, 5) for y in np.arange(down - 50, down - r + 1, 10)]
    elif tool["way"] == "fork":                              # 갈라진 곳 위의 날과 아래로 벌어지는 두 손잡이
        P = []
        for a, b in zip(SHAPE, SHAPE[1:]):
            n = max(2, int(np.hypot(*np.subtract(b, a)) / 7) + 2)
            P += [(s * x, y, 0) for x, y in np.linspace(a, b, n) for s in (-1, 1)]
    else:
        P = [(x, y, 0) for x in np.linspace(-tool["left"], tool["right"], 9) for y in (r, 30 - r)]
        P += [(0, -y, 0) for y in np.arange(8, down, 8)]
    return np.array(P, float), r


def tool_gap(T, tool, rack, sticks, others=()):
    """든 공구가 (걸이판, 후크와 걸려 있는 공구들)에서 떨어진 거리. others는 [(점들, 반지름)]"""
    P, r = solid(tool)
    P = P @ T[:3, :3].T + T[:3, 3]
    board = float(((P - rack.hooks[0][1]) @ rack.n).min() - r)
    side = [np.inf] + [float(np.linalg.norm(P[:, None] - Q[None], axis=2).min() - r - q) for Q, q in [(sticks, ROD / 2), *others] if len(Q)]
    return board, min(side)


def hung(tool, hooks, rack):
    """이미 걸려 있는 공구의 (점들, 반지름)"""
    P, r = solid(tool)
    return P @ np.stack([rack.r, rack.u, rack.n]) + points(tool, hooks, rack)[-1][1], r


def reach(tool):
    """플랜지에서 공구 두께의 가운데까지"""
    return TCP_LENGTH + tip_length(tool["width"], TABLE_WIDTH) - tool.get("deep", 0.0)


def hand(spot, tool, rack, angle, flip, lean=0.0):
    """거는 점이 spot에 있을 때의 (플랜지 자세, 공구 자세). angle: 위 축으로 튼 각도, flip: 카메라가 위인지,
    lean: 공구 위쪽을 판으로 기울인 각도. fork는 집을 때 잰 hold를 써서 손잡이를 비스듬히 잡은 그대로 간다."""
    R = Rotation.from_rotvec(rack.u * np.radians(angle)).as_matrix()
    n, r, a = R @ rack.n, R @ rack.r, np.radians(lean)
    n, u = np.cos(a) * n + np.sin(a) * rack.u, np.cos(a) * rack.u - np.sin(a) * n
    if tool["way"] == "fork":
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.stack([r, u, n], 1), spot
        return T @ tool["hold"], T
    x = -r if flip else r                                        # 손가락이 오므라드는 방향
    F, T = np.eye(4), np.eye(4)
    F[:3, :3] = np.stack([x, np.cross(-n, x), -n], 1)
    F[:3, 3] = spot - u * tool["grip"] + n * reach(tool)
    T[:3, :3], T[:3, 3] = np.stack([r, u, n], 1), spot
    return F, T


def rods(rack, but=()):
    """후크들의 점. but에 든 후크는 뺀다."""
    out = []
    for name, o, kind in rack.hooks:
        if name in but:
            continue
        knots = [o, o + rack.n * FLAT] + ([o + rack.n * REACH + rack.u * RISE] if kind == "bent" else [])
        out += [a + (b - a) * t for a, b in zip(knots, knots[1:]) for t in np.linspace(0, 1, 12)]
    return np.array(out).reshape(-1, 3)


def gap(q, rack, sticks, others=()):
    """손과 팔이 걸이판(끝없는 면으로 봄)과 후크, 걸려 있는 공구들에서 떨어진 거리"""
    c, r = body(q, PARTS)
    board = ((c - rack.hooks[0][1]) @ rack.n - r).min()
    return float(min(board, *[(cdist(c, Q) - r[:, None]).min() - w for Q, w in [(sticks, 0.0), *others]]))


def fingers(q, wide):
    """두 손가락과 그 위 마디를 감싸는 공의 중심들. 반지름은 FINGER. wide: 벌린 폭"""
    F, end = forward(q)[-1], TCP_LENGTH + tip_length(wide, TABLE_WIDTH)
    side = (wide + RUBBER) / 2                                    # 고무를 뺀 손가락의 안쪽 면
    P = [(side + 5.7, z) for z in np.linspace(end - 75, end - FINGER, 7)] + [(side + 14, z) for z in np.linspace(end - 85, end - 45, 5)]
    return np.array([(s * x, 0, z) for s in (-1, 1) for x, z in P]) @ F[:3, :3].T + F[:3, 3]


def finger_gap(q, wide, rack, sticks, others=()):
    """두 손가락이 (걸이판, 후크와 걸려 있는 공구들)에서 떨어진 거리"""
    P = fingers(q, wide)
    board = float(((P - rack.hooks[0][1]) @ rack.n).min() - FINGER)
    near = [np.inf] + [float(cdist(P, Q).min() - FINGER - r) for Q, r in [(sticks, ROD / 2), *others] if len(Q)]
    return board, min(near)


def cramped(q, wide, rack, table, sticks, others=()):
    """길을 가는 동안 팔이나 손가락이 걸이판, 후크, 걸린 공구, 책상, 자기 몸에 너무 가까운지"""
    return (gap(q, rack, sticks, others) < CLOSE or min(finger_gap(q, wide, rack, sticks, others)) < TOOL_CLOSE
            or fingers(q, wide)[:, 2].min() - FINGER - table < TOOL_CLOSE or floor_gap(q, table) < FLOOR or own_gap(q) < SELF)


def carry(q, spot, tool):
    """집은 순간의 관절각과 그때 거는 점의 위치(로봇 좌표)로 (잡은 거리와 깊이를 넣은 공구, 카메라가 위인지, 옆으로 어긋난 거리).
    deep은 손끝이 공구 두께의 가운데를 지나 더 들어간 거리다.
    손을 돌려도 머리 쪽은 바뀌지 않으므로, 걸 때 카메라가 어느 쪽일지는 집을 때 정해진다."""
    F = forward(q)[-1]
    tip = F[:3, 3] + F[:3, 2] * (TCP_LENGTH + tip_length(tool["width"], TABLE_WIDTH))
    side, along, back = F[:3, :3].T @ (np.asarray(spot, float) - tip)
    return {**tool, "grip": float(abs(along)), "deep": float(-back)}, bool(along > 0), float(side)


def carry_fork(q, seat, mid, tool):
    """한쪽 손잡이를 집은 순간의 관절각과 갈라진 곳(gt_vision.plier.Seat)으로 (hold를 넣은 공구, 카메라가 위인지).
    hold는 공구에서 본 플랜지의 자세(4x4)다. mid는 공구 두께 가운데의 높이."""
    u, n = np.array([*seat.way, 0.0]), np.array([0, 0, 1.0])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([np.cross(u, n), u, n], 1), [*seat.point, mid]
    hold = np.linalg.inv(T) @ forward(q)[-1]
    return {**tool, "hold": hold, "gap": seat.gap}, bool(hold[1, 1] > 0)


def nominal(tool, side=1, flip=True):
    """아직 집지 않은 fork 공구를 사진에서 어림한 자리(갈라진 곳에서 옆 29, 아래 34mm, 40도)로 잡았다고 본 공구. 닿는지 미리 볼 때 쓴다."""
    a = np.radians(40.0) * side
    along = np.array([-np.sin(a), np.cos(a), 0])              # 손잡이를 따라 날 쪽
    y = along if flip else -along
    hold = np.eye(4)
    hold[:3, :3] = np.stack([np.cross(y, [0, 0, -1.0]), y, [0, 0, -1.0]], 1)
    hold[:3, 3] = [29.0 * side, -34.0, reach(tool)]
    return {**tool, "hold": hold}


def held(q, tool, flip):
    """관절각 q에서 손에 든 공구의 자세(4x4)"""
    if tool["way"] == "fork":
        return forward(q)[-1] @ np.linalg.inv(tool["hold"])
    F, T = forward(q)[-1], np.eye(4)
    r, u = (-F[:3, 0], F[:3, 1]) if flip else (F[:3, 0], -F[:3, 1])
    T[:3, :3] = np.stack([r, u, -F[:3, 2]], 1)
    T[:3, 3] = F[:3, 3] + F[:3, 2] * reach(tool) + u * tool["grip"]
    return T


def wrap(q):
    """J6을 -180~180으로 바꾼 관절각. 한 바퀴 돌아도 팔 모양은 같다. J6의 범위는 RANGE로 따로 본다."""
    return np.array([*q[:5], (q[5] + 180) % 360 - 180])


def travel(path):
    """팔이 도는 양. 크게 움직이는 관절에 무게를 둔다."""
    return float((np.abs(np.diff(path, axis=0)) * WEIGHT).sum())


def turned(path):
    """관절들이 도는 각도를 모두 더한 값(도). 눈에 보이는 회전과 걸리는 시간을 견줄 때 쓴다."""
    return float(np.abs(np.diff(path, axis=0)).sum())


def easier(new, old):
    """new가 old보다 뚜렷하게 덜 도는지. 비슷하면 먼저 찾은(실기에서 해 본) 길을 그대로 쓴다."""
    return new < old * WORTH


def plan(tool, hooks, rack, table, now=HOME, flips=(True, False), others=(), lean=0.0):
    """(걸고 빠질 때까지의 Step들, 설명). 갈 수 없으면 (None, 이유). others는 이미 걸려 있는 공구들(hung).

    lean은 휜 후크의 꺾인 끝에서 구멍 공구를 기울이는 각도다(lean_points).
    flips는 써 볼 카메라 방향(True면 위)을 좋은 것부터 적는다. 앞의 것으로 되면 뒤의 것은 보지 않는다.
    이미 집었으면 carry가 알려 준 방향만 넣는다. 되는 길 가운데 팔이 가장 덜 도는 것을 고른다."""
    sticks, rest = rods(rack), rods(rack, [h[0] for h in hooks])
    reasons = []
    for flip in flips:
        for angle in TURNS:
            for before in BEFORE:
                found = []
                spots = lean_points(tool, hooks, rack, before, lean) if lean else [(k, p, 0.0) for k, p in points(tool, hooks, rack, before)]
                names, stops, tools = [], [], []
                for (_, a, tilt), (name, b, to) in zip(spots, spots[1:]):
                    # 제자리에서 기울기만 바뀔 때도 1.5도마다 나눈다. 한 칸에 크게 돌면 그 순간 관절이 빨라진다
                    for t in np.linspace(0, 1, max(2, int(max(np.linalg.norm(b - a) / 4, abs(to - tilt) / 1.5)) + 1))[1:]:
                        F, T = hand(a + (b - a) * t, tool, rack, angle, flip, tilt + (to - tilt) * t)
                        names, stops, tools = names + [name], stops + [F], tools + [T]
                last = stops[-1]
                for t in np.linspace(0, 1, 25)[1:]:
                    F = last.copy()
                    F[:3, 3] -= last[:3, 2] * AWAY * t
                    names, stops, tools = names + ["놓고 빠지기"], stops + [F], tools + [tools[-1]]
                first, T0 = hand(spots[0][1], tool, rack, angle, flip, spots[0][2])
                for name, q in solutions(first):
                    why, line, start, near = check(q, stops, names, tools, now, tool, rack, table, sticks, rest, others, flip)
                    if why:
                        reasons.append(why)
                        continue
                    steps = [Step("후크 앞으로", p, None, True) for p in start]
                    steps += [Step(n, p, T, n != "놓고 빠지기") for n, p, T in zip(["후크 앞"] + names, line, [T0] + tools)]
                    text = f"손을 {abs(angle)}도 틀어서" if angle else "정면으로"
                    text += f", 끝에서 {lean:.0f}도 기울여" if lean else ""
                    found.append((travel(start) + travel(line), steps, f"{text}, 카메라 {'위' if flip else '아래'}, {name}, {before:.0f}mm 앞에서 진입, "
                                  f"가는 데 관절 합계 {np.abs(start[-1] - start[0]).sum():.0f}도, 손과 판까지 {near:.0f}mm"))
                if found:
                    return min(found, key=lambda f: f[0])[1:]
    return None, max(set(reasons), key=reasons.count) if reasons else "팔이 닿지 않음"


def check(q, stops, names, tools, now, tool, rack, table, sticks, rest, others, flip):
    """한 팔 자세로 걸 수 있는지: (안 되는 이유, 거는 동안의 관절각, 후크 앞까지의 관절각, 손과 판의 거리)"""
    fail = lambda why: (why, None, None, 0.0)
    start = between(now, np.add(now, turn(np.array(now, float), q)))
    if (np.abs(start[-1]) > RANGE - ROOM).any():
        return fail("관절 범위 밖")
    why = problem(wrap(start[-1]), table)
    if why:
        return fail(why)
    rough = follow(q, stops[::5] + stops[-1:])                    # 뒤의 검사가 오래 걸려, 관절 범위를 벗어나는 자세는 듬성듬성 보고 먼저 뺀다
    if rough is not None and (np.abs(rough + (start[-1] - rough[0])) > RANGE - ROOM).any():
        return fail("관절 범위 밖")
    P, r = solid(tool)
    lowest = min(TOOL_CLOSE, low_start(now, tool, flip, table))
    for p in start[::-2]:                                         # 후크에 가까운 쪽이 잘 걸리므로 뒤에서부터 본다
        T = held(p, tool, flip)
        if min(tool_gap(T, tool, rack, sticks, others)) < TOOL_CLOSE:
            return fail("후크 앞까지 가는 길에 공구가 걸림")
        if (P @ T[2, :3] + T[2, 3]).min() - r - table < lowest:
            return fail("후크 앞까지 가는 길에 공구가 책상에 닿음")
        if cramped(p, tool["width"], rack, table, sticks, others):
            return fail("후크 앞까지 가는 길에 팔의 여유가 없음")
    line = follow(q, stops)
    if line is None:
        return fail("미는 길이 끊김")
    line = line + (start[-1] - line[0])
    if (np.abs(line) > RANGE - ROOM).any():
        return fail("관절 범위 밖")
    why = next((w for w in (problem(wrap(p), table) for p in line) if w), "")
    if why:
        return fail(why)
    near = min(gap(p, rack, sticks, others) for p in line)
    if near < CLOSE:
        return fail(f"손이 걸이판이나 후크, 옆 공구에 닿음({near:.0f}mm)")
    for name, p, T in zip(names, line[1:], tools):                # 거는 후크에는 가까이 가야 하므로 옆의 것만 본다
        away = name == "놓고 빠지기"
        board, side = tool_gap(T, tool, rack, rest, others)
        if not away and board < SPARE:                            # 손을 틀면 공구의 한쪽이 판으로 다가간다
            return fail("공구가 걸이판에 닿음")
        if not away and side < BESIDE:
            return fail("옆의 후크나 공구에 닿음")
        for wide in {tool["width"], tool["width"] + OPEN} if name != "밀어 넣기" else {tool["width"]}:
            board, side = finger_gap(p, wide, rack, sticks, others)
            if board < 0 or side < BESIDE:
                return fail("손가락이 걸이판이나 후크, 옆 공구에 닿음")
    return "", line, start, near


def low_start(now, tool, flip, table):
    """출발할 때 든 공구가 책상에서 떠 있는 높이. 조금 들기만 한 자세에서도 출발할 수 있게 한다."""
    T, (P, r) = held(np.array(now, float), tool, flip), solid(tool)
    return float((P @ T[2, :3] + T[2, 3]).min() - r - table) - 1.0


def pairs(tool, rack):
    """그 공구를 걸어 볼 후크들. head는 옆으로 이웃한 두 개"""
    if tool["way"] != "head":
        return [[h] for h in rack.hooks]
    out = []                                                 # 같은 높이(행)끼리 따로 줄 세운다. 다른 행의 후크가 끼어들어도 끊기지 않게
    for h in rack.hooks:
        row = sorted((k for k in rack.hooks if abs((k[1] - h[1]) @ rack.u) < 5), key=lambda k: k[1] @ rack.r)
        out += [[a, b] for a, b in zip(row, row[1:]) if a is h]
    return sorted(out, key=lambda p: (-(p[0][1] @ rack.u), p[0][1] @ rack.r))


def main():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../docs/scene")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", default=here if os.path.isdir(here) else "docs/scene")
    parser.add_argument("--table", type=float, default=11.6, help="책상 면의 높이")
    a = parser.parse_args()
    rack, tools = load(a.scene)
    for name, tool in tools.items():
        for hooks in pairs(tool, rack):
            where = " + ".join(f"{h[0]}({'휜' if h[2] == 'bent' else '곧은'} 후크)" for h in hooks)
            f = fit(tool, hooks)
            text = (f"여유 ±{f.margin:.1f}mm" if f.margin > 0 else f"{-f.margin:.1f}mm 모자람") + f" ({f.why})"
            if f.ok:
                ways = [(nominal(tool, s, up), (up,)) for up in (True, False) for s in (1, -1)] if tool["way"] == "fork" else [(tool, (True, False))]
                for one, flips in ways:
                    steps, how = plan(one, hooks, rack, a.table, flips=flips)
                    if steps:
                        break
                text += f" | {'팔 됨: ' if steps else '팔 안 됨: '}{how}"
            log.info(f"{name} -> {where}: {'걸 수 있음' if f.ok else '못 걺'}, {text}")


def cli():
    main()


if __name__ == "__main__":
    cli()
