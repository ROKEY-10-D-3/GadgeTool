"""집은 공구를 세워 꽂이 칸에 넣는 팔 자세를 계산한다. 로봇은 움직이지 않는다. 길이는 mm, 로봇 베이스 좌표.

공구는 손잡이 끝 가까이를 잡고, 손잡이 끝이 손의 카메라 쪽에 있다. 그래야 손을 눕혔을 때 손잡이가 위, 날이 아래로 간다.
손은 로봇 쪽(+y)에서 들어가고, 공구 위쪽을 걸이판 쪽으로 조금 기울인다. 칸이 앞뒤로 길어 기울여도 들어가고 손이 테두리에서 멀어진다."""
import json
import os
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from gt_control.rack import hang
from gt_control.common.auto_calib import forward
from gt_control.common.grasp import PAD, tip_length
from gt_control.common.posture import follow, problem, solutions, turn
from gt_control.common.space import between
from gt_control.common.tool_shoot import HOME, TCP_LENGTH

LEANS = (15.0, 20.0, 10.0, 25.0, 5.0, 30.0)     # 공구 위쪽을 걸이판 쪽으로 기울이는 각도. 앞의 것부터 본다
TURNS = (0.0, 10.0, -10.0, 20.0, -20.0, 30.0, -30.0, 40.0, -40.0)     # 손이 들어가는 방향을 위에서 보아 트는 각도
WALL = 12.0                   # 꽂이 벽의 두께(사진에서 약 10)
OVER = 25.0                   # 넣기 전에 공구 끝을 입구보다 이만큼 위에 둔다
LEFT = 8.0                    # 공구 끝이 칸 바닥에서 이만큼 위일 때 놓는다
SIDE_ROOM = 5.0               # 들어가는 동안 공구와 칸 벽 사이에 남길 거리
HAND_ROOM = 8.0               # 손가락과 꽂이 사이에 남길 거리
TOOL_ROOM = 8.0               # 옮기는 동안 든 공구가 책상, 걸이판, 꽂이에서 떨어져 있을 거리. 칸 위에서 공구 끝이 입구에 가까워 더 못 늘린다
BESIDE = 3.0                  # 넣는 동안 옆 칸에 꽂힌 공구에서 떨어져 있을 거리
OPEN = 12.0                   # 놓을 때 공구 폭보다 이만큼 더 벌린다. 더 벌리면 옆 칸의 공구에 닿는다
AWAY = 110.0                  # 놓은 뒤 뒤로 빠지는 거리
SHALLOW = 50.0                # 적어도 이만큼은 들어간 뒤에 놓는다
PLENTY = 15.0                 # 놓을 깊이가 LEFT까지 내려간 것보다 이만큼 안으로 모자라면 다른 기울기를 더 찾지 않는다


class Slot(NamedTuple):
    id: int
    center: np.ndarray        # 입구 가운데
    inner: tuple              # 안쪽 (좌우 x, 앞뒤 y)
    depth: float


class Tool(NamedTuple):
    width: float              # 잡은 곳의 폭
    grip: float               # 잡은 곳에서 날 끝까지
    tail: float               # 잡은 곳에서 손잡이 끝까지
    half: float               # 가장 굵은 곳의 반지름
    reach: float              # 플랜지에서 공구 가운데까지
    pitch: float = 0.0        # 공구에 직각인 데서 손을 손잡이 끝 쪽으로 든 각도. 손가락이 오므라드는 축으로 돈 것이라 무는 것은 같다
    flip: bool = False        # 손잡이 끝이 카메라 반대쪽에 있다(카메라가 아래로 간다)


class Put(NamedTuple):
    go: list                  # 들어 올린 자리에서 칸 위까지 차례로 들를 관절각들. 사이는 관절로 곧게 간다
    down: np.ndarray          # 공구를 따라 내려가는 관절각들
    out: np.ndarray           # 놓고 뒤로 빠지는 관절각들
    back: np.ndarray          # 홈포즈까지
    deep: float               # 놓을 때 공구 끝이 입구에서 들어간 깊이
    lean: float
    side: float


def load(folder):
    """holders.json의 (칸들, 확인했는지)"""
    with open(os.path.join(folder, "holders.json")) as f:
        h = json.load(f)["holders"][0]
    return {s["id"]: Slot(s["id"], np.array(s["center"], float), tuple(s["inner"]), float(s["depth"])) for s in h["slots"]}, bool(h.get("checked"))


def walls(slots, table):
    """꽂이 벽을 덮는 (점들, 반지름)"""
    low = np.min([s.center[:2] - np.array(s.inner) / 2 for s in slots.values()], 0) - WALL
    high = np.max([s.center[:2] + np.array(s.inner) / 2 for s in slots.values()], 0) + WALL
    top, r = max(s.center[2] for s in slots.values()), WALL / 2
    z = np.append(np.arange(table + r, top - r, 9.0), top - r)
    xs, ys = np.linspace(low[0] + r, high[0] - r, 18), np.linspace(low[1] + r, high[1] - r, 14)
    a, b = sorted(slots.values(), key=lambda s: s.center[0])[:2] if len(slots) > 1 else (None, None)
    mid = [((a.center[0] + a.inner[0] / 2) + (b.center[0] - b.inner[0] / 2)) / 2] if a else []
    flat = [(x, y) for x in xs for y in (ys[0], ys[-1])] + [(x, y) for x in (xs[0], xs[-1], *mid) for y in ys]
    return cKDTree([(x, y, h) for x, y in flat for h in z]), r


def standing(slot, tall, half=16.0):
    """그 칸에 이미 꽂힌 공구가 입구 위로 나올 수 있는 곳을 덮는 (점들, 반지름). 놓으면 좌우 벽이나 걸이판 쪽으로 기대므로 위로 갈수록 넓게 본다"""
    z = np.arange(0, tall - half + 1, 10.0)
    return cKDTree([slot.center + [k * (8 + 0.2 * h), -lean * h, h] for h in z for k in (-1, 0, 1) for lean in (0.0, 0.25, 0.5)]), half


def hand(at, lean, side, reach):
    """공구의 잡은 곳이 at에 오는 (플랜지 자세, 공구의 위쪽 방향)"""
    a, s = np.radians([lean, side])
    out = np.array([-np.sin(s) * np.cos(a), np.cos(s) * np.cos(a), np.sin(a)])      # 공구에서 손 쪽으로
    up = np.array([np.sin(s) * np.sin(a), -np.cos(s) * np.sin(a), np.cos(a)])
    F = np.eye(4)
    F[:3, :3] = np.stack([np.cross(up, -out), up, -out], 1)
    F[:3, 3] = at + out * reach
    return F, up


def tool_points(q, tool):
    """든 공구의 뼈대 점들. 날 끝부터 손잡이 끝까지"""
    F, a = forward(q)[-1], np.radians(tool.pitch)
    c = F[:3, 3] + F[:3, 2] * tool.reach
    return c + np.arange(-tool.grip, tool.tail + 1, 8.0)[:, None] * (F[:3, 1] * (-1 if tool.flip else 1) * np.cos(a) - F[:3, 2] * np.sin(a))


def apart(P, things):
    """점들이 꽂이와 꽂힌 공구들에서 떨어진 거리. 점마다"""
    return np.min([tree.query(P)[0] - r for tree, r in things], axis=0) if things else np.full(len(P), np.inf)


def room(q, tool, rack, table, things):
    """든 공구가 책상, 걸이판, 꽂이들에서 떨어진 거리"""
    P = tool_points(q, tool)
    return min(P[:, 2].min() - table, float(((P - rack.hooks[0][1]) @ rack.n).min()), apart(P, things).min()) - tool.half


def hand_room(q, wide, things):
    """손가락과 손, 팔이 꽂이에서 떨어진 거리"""
    c, r = hang.body(q, hang.PARTS)
    return float(min((apart(c, things) - r).min(), apart(hang.fingers(q, wide), things).min() - hang.FINGER))


def line(tool, slot, lean, side):
    """칸에 넣는 동안 공구의 잡은 곳이 지나는 (처음, 끝)과 들어간 깊이의 끝값. 안 들어가면 None"""
    _, up = hand(slot.center, lean, side, tool.reach)
    flat = up[:2] / up[2]                                    # 1mm 올라갈 때 옆으로 가는 거리
    if (slot.depth * np.abs(flat) / 2 + tool.half + SIDE_ROOM > np.array(slot.inner) / 2).any():
        return None
    c = slot.center + [*(flat * slot.depth / 2), 0.0]        # 깊이의 가운데에서 칸 한가운데를 지나게
    return c + up * (tool.grip + OVER / up[2]), c + up * (tool.grip - (slot.depth - LEFT) / up[2]), up


def insert(tool, slot, lean, side, rack, table, things, sticks):
    """[(칸 위에서의 관절각, 내려가는 관절각들, 빠지는 관절각들, 깊이)]"""
    got, others = line(tool, slot, lean, side), things[1:]    # things의 처음은 꽂이 벽이다. 벽과 공구의 거리는 line이 본다
    if got is None:
        return []
    top, end, up = got
    far, wide, out = np.linalg.norm(end - top), tool.width + OPEN, []
    steps = np.append(np.arange(0, far, 5.0), far)
    poses = [hand(top - up * d, lean, side, tool.reach)[0] for d in steps]
    for _, q in solutions(poses[0]):
        path = follow(q, poses[1:])
        if path is None:
            continue
        last = len(path)
        for i, p in enumerate(path):
            if (problem(hang.wrap(p), table) or (np.abs(p) > hang.RANGE - hang.ROOM).any() or hand_room(p, wide, things) < HAND_ROOM
                    or apart(tool_points(p, tool), others).min() - tool.half < BESIDE or hang.cramped(p, wide, rack, table, sticks)):
                last = i
                break
        deep = (steps[last - 1] - OVER / up[2]) * up[2] if last else -1
        if deep < SHALLOW:
            continue
        path = path[:last]
        F = forward(path[-1])[-1]
        back = []
        for d in np.append(np.arange(10.0, AWAY, 10.0), AWAY):
            B = F.copy()
            B[:3, 3] -= F[:3, 2] * d
            back.append(B)
        away = follow(path[-1], back)
        if away is None or any(problem(hang.wrap(p), table) or hand_room(p, wide, things) < HAND_ROOM - 1 or hang.cramped(p, wide, rack, table, sticks) for p in away[1:]):
            continue
        out.append((path[0], path, away, float(deep)))
    return out


def near_turns(q, now):
    """같은 자세 가운데 지금 관절각에서 덜 도는 것"""
    near = np.asarray(now) + turn(np.asarray(now, float), q)
    return near if (np.abs(near) <= hang.RANGE - hang.ROOM).all() else np.asarray(q, float)


def tight(p, tool, wide, rack, table, sticks, things, held=True):
    """옮기는 길의 관절각 p에서 손이나 든 공구가 무엇에 너무 가까운지"""
    return hand_room(p, wide, things) < HAND_ROOM - 1 or held and room(p, tool, rack, table, things) < TOOL_ROOM or hang.cramped(p, wide, rack, table, sticks)


def plan(tool, slot, slots, rack, table, now, beside=(), first=None):
    """now(공구를 들어 올린 관절각)에서 넣고 홈포즈로 돌아오는 (Put, 설명). 없으면 (None, 까닭).
    beside: 옆 칸에 꽂혀 있다고 볼 공구 {칸 번호: 입구 위로 나온 높이}, first: 먼저 볼 (기울기, 트는 각도). 다시 찍어 확인할 때 앞에서 된 것을 준다"""
    sticks, wide = hang.rods(rack), tool.width + OPEN
    things = [walls(slots, table), *(standing(slots[i], tall) for i, tall in dict(beside).items() if i != slot.id)]
    enough = slot.depth - LEFT - PLENTY
    best, why = None, "그 칸에 손을 눕혀 넣을 자세가 없습니다"
    for lean, sides in [*([(first[0], (first[1],))] if first else []), *((a, TURNS) for a in LEANS)]:
        for side in sides:
            for start, down, out, deep in insert(tool, slot, lean, side, rack, table, things, sticks):
                near = near_turns(start, now)
                down, out = down + (near - start), out + (near - start)
                if (np.abs(np.r_[down, out]) > hang.RANGE - hang.ROOM).any():
                    continue
                back = between(out[-1], HOME, 3.0)
                for mid in ([], [HOME], [np.array([*HOME[:5], near[5]])]):
                    stops = [np.asarray(now, float), *mid, near]
                    way = np.concatenate([between(a, b, 3.0) for a, b in zip(stops, stops[1:])])
                    cost = (deep < enough, hang.travel(way) + hang.travel(back) - 3 * deep)
                    if best is not None and cost >= best[0]:
                        continue
                    if any(tight(p, tool, wide, rack, table, sticks, things) for p in way[1:]):
                        why = "칸 위까지 가는 길에 여유가 없습니다"
                        continue
                    if any(tight(p, tool, wide, rack, table, sticks, things, held=False) for p in back):
                        why = "넣고 돌아오는 길에 여유가 없습니다"
                        break
                    best = cost, Put(stops, down, out, back, deep, lean, side)
                    break
        if best and not best[0][0]:                          # 이 기울기에서 충분히 깊이 들어가면 더 찾지 않는다
            break
    if best is None:
        return None, why
    p = best[1]
    return p, f"{p.lean:.0f}도 기울여 {p.deep:.0f}mm 깊이까지 넣고 놓음"


# ---- 빼기. 기대 선 공구의 축을 재서 그 기울기대로 잡고 뽑는다.
# 똑바로 위로 드는 것을 먼저 본다. 벽에 기댄 공구는 위로 들수록 기댄 벽에서 멀어지고, 손이 걸이판 쪽으로 가지 않는다. 안 되면 기운 축을 따라 뽑는다
TAKE_WIDE = 24.0              # 잡으러 갈 때 공구 폭보다 이만큼 더 벌린다. 기운 정도를 조금 잘못 재도 손가락이 공구를 치지 않게
FREE = (55.0, 45.0, 35.0, 30.0, 25.0, 20.0)     # 손잡이 끝에서 잡을 곳까지. 멀수록 사람이 잡을 데가 많이 남아 앞의 것부터 본다
PITCHES = (0.0, 15.0, 30.0, 45.0)         # 손을 손잡이 끝 쪽으로 드는 각도. 들수록 손이 꽂이 테두리에서 멀어진다
AROUND = tuple(range(-180, 180, 15))     # 뽑을 때 손이 들어가는 방향. 사람 쪽으로 기운 공구는 앞이 아니라 뒤쪽 위에서 들어가야 팔이 적게 돈다
MOST = 120.0                  # 한 번 옮길 때 관절 하나가 이보다 많이(도) 도는 길은 쓰지 않는다
HIGHER = (40.0, 80.0)         # 날 끝이 나온 뒤에 더 들어 올려 볼 높이
SLANT = 45.0                  # 이보다 누워 있으면 빼지 않는다


class Stuck(NamedTuple):
    top: np.ndarray           # 손잡이 끝(축 위의 점)
    up: np.ndarray            # 축의 위쪽 방향
    width: float


class Take(NamedTuple):
    go: list                  # 출발한 자리에서 공구 앞까지 차례로 들를 관절각들
    enter: np.ndarray         # 공구로 다가가는 관절각들
    pull: np.ndarray          # 뽑는 관절각들
    bring: list               # 뽑은 자리에서 건네줄 자리까지 차례로 들를 관절각들
    tail: float
    side: float
    pitch: float


def grasp_pose(at, up, side, reach, pitch=0.0, flip=False):
    """기운 공구(위쪽 방향 up)의 at을 잡는 플랜지 자세. 손은 side만큼 튼 로봇 쪽에서, 축에 직각인 데서 pitch만큼 들고 들어간다.
    flip이면 손을 반 바퀴 돌려 카메라가 아래로 간다"""
    s = np.radians(side)
    out = np.array([-np.sin(s), np.cos(s), 0.0])
    out -= up * (out @ up)
    out, a = out / np.linalg.norm(out), np.radians(pitch)
    out, y = np.cos(a) * out + np.sin(a) * up, np.cos(a) * up - np.sin(a) * out
    F = np.eye(4)
    F[:3, :3], F[:3, 3] = np.stack([np.cross(y, -out), y, -out], 1), at + out * reach
    if flip:
        F[:3, :2] *= -1
    return F


def moved(F, off):
    out = F.copy()
    out[:3, 3] += off
    return out


def plan_take(stuck, length, slot, slots, rack, table, ends, others=(), start=HOME):
    """others: 옆 칸에 꽂힌 것들 [(KD 트리, 반지름)]. start에서 출발해 stuck을 뽑아 ends(건네줄 관절각들) 가운데 하나로 가져가는 (Take, 설명). 없으면 (None, 까닭)"""
    if stuck.up[2] < np.cos(np.radians(SLANT)):
        return None, f"공구가 {np.degrees(np.arccos(stuck.up[2])):.0f}도나 누워 있습니다"
    sticks, wide = hang.rods(rack), stuck.width + TAKE_WIDE
    things = [walls(slots, table), *others]
    mine = cKDTree(stuck.top - stuck.up * np.arange(0, length, 5.0)[:, None]), stuck.width / 2     # 앞에 다가갈 때까지는 뽑을 공구도 피한다
    reach, why = TCP_LENGTH + tip_length(stuck.width, hang.TABLE_WIDTH) - PAD, "꽂이에 닿지 않고 잡을 자세가 없습니다"

    def bad(p, width, tool=None):
        return (problem(hang.wrap(p), table) or (np.abs(p) > hang.RANGE - hang.ROOM).any() or hand_room(p, width, things) < HAND_ROOM
                or hang.cramped(p, width, rack, table, sticks) or tool and apart(tool_points(p, tool), things[1:]).min() - tool.half < BESIDE)

    def goal_ends(flip):
        """날 쪽이 사람(+y)을 향하는 끝 자세. 손잡이 끝을 잡아 손잡이 쪽은 조금만 남으므로 긴 쪽을 준다(12-31 사용자 결정)"""
        return [e for e in ends if (-1 if flip else 1) * forward(e)[-1][1, 1] < -0.9]

    goals = {flip: goal_ends(flip) for flip in (False, True)}

    def coarse(path):
        """막힌 길을 빨리 알도록 띄엄띄엄 먼저 보고 사이를 채운다. 보는 자세는 모두 같다"""
        n = len(path)
        return [path[k] for k in sorted(range(n), key=lambda k: (k % 8 != 0, k % 4 != 0, k % 2 != 0, k))]

    ways = []
    for tail in FREE:
        for pitch, side, flip in [(p, t, f) for p in PITCHES for t in AROUND for f in (False, True)]:
            F = grasp_pose(stuck.top - stuck.up * tail, stuck.up, side, reach, pitch, flip)
            for _, q in solutions(F):
                q = near_turns(q, start)
                if np.abs(q - start).max() <= MOST:
                    back = min((hang.travel(np.array([q, e])) for e in goals[flip]), default=np.inf)
                    ways.append((hang.travel(np.array([start, q])) + back, len(ways), tail, pitch, side, flip, F, q))
    # 팔이 적게 도는 것부터 본다. 크게 돌아 사람 쪽으로 휘두른 길에서 부딪혀 멈췄다(12-31 실기)
    if not ways:
        why = f"관절 하나가 {MOST:.0f}도 안으로 돌아 닿을 자세가 없습니다"
    for _, _, tail, pitch, side, flip, F, q in sorted(ways, key=lambda w: w[:2]):
        rise = slot.center[2] + OVER - (stuck.top - stuck.up * length)[2]       # 날 끝이 입구 위로 나올 때까지
        tool = Tool(stuck.width, length - tail, tail, stuck.width / 2 + 1, reach, pitch, flip)
        if bad(q, wide):
            continue
        enter = follow(q, [moved(F, -F[:3, 2] * d) for d in np.append(np.arange(10.0, AWAY, 10.0), AWAY)])
        if enter is None or any(bad(p, wide) for p in enter[1:]):
            why = "다가가는 길에 여유가 없습니다"
            continue
        for how, way in (("똑바로 위로", np.array([0, 0, 1.0])), ("기운 축을 따라", stuck.up / stuck.up[2])):
            pull = follow(q, [moved(F, way * d) for d in np.append(np.arange(5.0, rise, 5.0), rise)])
            if pull is not None and not any(bad(p, wide, tool) for p in pull[1:]):
                break
        else:
            why = "뽑는 길에 여유가 없습니다"
            continue
        near = near_turns(enter[-1], start)
        enter, pull = enter[::-1] + (near - enter[-1]), pull + (near - enter[-1])
        if np.abs(near - start).max() > MOST:
            continue
        stops = [[start, near], [start, HOME, near]]     # 바로 가 보고, 길이 없을 때만 홈포즈를 거친다
        go = next((g for g in stops if not any(tight(p, tool, wide, rack, table, sticks, [*things, mine], held=False)
                                               for a, b in zip(g, g[1:]) for p in coarse(between(a, b, 3.0)[1:]))), None)
        if (np.abs(np.r_[enter, pull]) > hang.RANGE - hang.ROOM).any() or go is None:
            why = "공구 앞까지 가는 길에 여유가 없습니다"
            continue
        # 더 들어 올린 뒤에 도는 길까지 견줘 팔이 가장 덜 도는 것을 고른다. 낮은 데서 짧게 돌면 날 끝이 꽂이에 걸린다
        rises = [pull]
        for more in HIGHER:
            F0 = forward(pull[-1])[-1]
            up = follow(pull[-1], [moved(F0, np.array([0, 0, d])) for d in np.arange(10.0, more + 1, 10.0)])
            if up is None or any(bad(p, wide, tool) for p in up[1:]):
                break
            rises.append(np.concatenate([pull, up[1:]]))
        for path, end in sorted(((r, e) for r in rises for e in goals[flip] if np.abs(e - r[-1]).max() <= MOST), key=lambda c: hang.travel(np.array([c[0][-1], c[1]]))):
            if not any(tight(p, tool, wide, rack, table, sticks, things) for p in coarse(between(path[-1], end, 3.0)[1:])):
                return Take(go, enter, path, [path[-1], end], tail, side, pitch), f"손잡이 끝에서 {tail:.0f}mm를 {pitch:.0f}도 들고, 카메라를 {'아래' if flip else '위'}로 하고 잡아 {how} {rise:.0f}mm 뽑음"
        why = "뽑은 공구를 들고 건네줄 자리로 가는 길에 여유가 없습니다"
    return None, why


def leaning(slot, length, width, back=15.0, aside=0.0):
    """칸 안에 기대 선 공구를 어림한 Stuck. 축이 칸 높이의 가운데에서 칸 한가운데를 지난다고 본다. back: 걸이판 쪽(-y), aside: +x 쪽으로 기운 각도"""
    up = np.array([np.tan(np.radians(aside)), -np.tan(np.radians(back)), 1.0])
    up /= np.linalg.norm(up)
    middle = slot.center - [0, 0, slot.depth / 2]
    return Stuck(middle + up * (length - (slot.depth / 2 - width / 4) / up[2]), up, width)
