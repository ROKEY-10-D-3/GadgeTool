#!/usr/bin/env python3
"""
꽂이에 기대 선 드라이버나 쇠줄을 뽑아 홈포즈로 가져온 뒤, 사람이 당기면 놓는다. (두산 M0609 + RG2 + D435I)

  ros2 run gt_control holder_take look screwdriver     꽂이를 찍어 기운 정도를 재고 뽑는 길까지 계산한다. 팔은 찍으러 움직이지만 공구는 건드리지 않는다
  ros2 run gt_control holder_take run screwdriver      뽑아서 건네준다
  ros2 run gt_control holder_take run file
  --pull 4      수평으로 이만큼(N) 0.3초 넘게 당기면 놓는다
  --off 2 -3    holder_put에 준 값과 같게 준다. 꽂이 자리(holders.json)를 이만큼 옮겨 본다

어느 칸인지는 공구마다 정해져 있다(holder_put의 PLACE). 이름을 사진으로 확인하지는 않는다.
  1. 꽂이를 세 방향에서 찍어, 깊이로 어느 칸에 무엇이 있는지 보고, 진녹색 손잡이의 중심선을 세 사진에서 찾아 축을 잰다. 옆 칸에 꽂힌 것도 피한다.
  2. 찍은 자리에서 바로 손가락을 벌리고 공구 앞까지 가서, 멈추지 않고 다가가 잡는다. --step을 붙이면 그 앞에서 묻는다.
  3. 똑바로 위로 뽑는다. 기댄 벽에서 멀어지므로 걸리지 않는다. 길이 없으면 기운 축을 따라 뽑는다. PUSH만큼 힘이 걸리면 멈춘다.
  4. 긴 쪽(날 쪽)이 사람 쪽(+y)으로 오게 홈포즈로 가져온다. "당겨 주세요"가 나올 때까지 가까이 가지 않는다. 시험은 플라스틱 모형으로만 한다.
찍은 사진은 DATA_DIR의 take_날짜 폴더에 남는다. 손잡이가 진녹색인 공구만 잰다.
"""
import argparse
import json
import os
import signal
import sys
import time

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from gt_control.common import grip, settings
from gt_control.holder import holder_look, holder_plan
from gt_control.pick import tool_give
from gt_control.rack.board_give import home_ends
from gt_control.rack.board_return import LINE, OTHER, step_option
from gt_control.rack.hang_run import scene_dir
from gt_control.holder.holder_put import LENGTH, PLACE, PUSH, Put, job
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.scene_scan import QUICK
from gt_control.common.space import between
from gt_control.pick.tool_pick import EMPTY, Pick
from gt_control.common.tool_shoot import HOME, Web

log = get_logger("holder_take")
LOOKS = (103, 105, 107)       # holder_look의 자세 가운데 +x 쪽, 로봇 쪽, -x 쪽
ABOVE_RIM = 10.0              # 입구에서 이만큼 위부터 공구로 본다. 테두리가 번진 점을 빼려고
TALLEST = 150.0
JUMP = 6.0                    # 옆 화소와 깊이가 이만큼 다르면 모서리가 번진 점이라 버린다
JOIN = 6.0                    # 이만큼 안에 있는 점들을 한 덩어리로 본다
FEW = 60                      # 2mm 간격으로 솎은 점이 이보다 적으면 재지 않는다
THICK = (10.0, 40.0)          # 손잡이 굵기의 범위
FAST, NEAR = 60.0, 3          # 공구로 다가가는 속도(mm/초)와, LINE으로 늦춰 가는 마지막 칸 수(한 칸 10mm)
GREEN = (75, 110), 40, 90      # 진녹색 손잡이의 색상 범위, 진하기, 밝기(HSV). 그늘지면 진하기는 50까지 옅어지지만 밝기는 늘 50~70이다(12-31 사진 18장)
HANDLE = 75.0                 # 손잡이에서 입구 아래로 내려가 있을 수 있는 길이(손잡이 길이 85에서). 이보다 낮은 것은 손잡이가 아니다
MATCH = 0.5                   # 깊이로 본 손잡이 점의 이만큼은 그 색 안에 있어야 한다
SPREAD = 6.0                  # 사진 한 장을 뺐을 때 축이 이만큼(도) 넘게 바뀌면 믿지 않는다
END_SPREAD = 20.0             # 사진마다 잰 손잡이 끝이 이만큼 넘게 다르면 가려진 것으로 본다
OFF_FLOOR, CLEAR = 15.0, 6.0  # 길이로 가릴 때 날 끝이 칸 바닥에서 벗어나도 되는 높이(mm)와, 다른 공구보다 이만큼은 더 맞아야 하는 차이. 두 공구는 22mm 넘게 다르게 나온다
KO = {"screwdriver": "드라이버", "file": "쇠줄"}
APART = 8.0                   # 색으로 잰 축이 깊이로 본 손잡이에서 이만큼(mm) 넘게 벗어나면 믿지 않는다


def above(shots, slots):
    """사진들 [(깊이, K, 카메라 자세, 컬러)]에서 꽂이 입구 위로 나온 점들. 2mm로 솎는다"""
    low = np.min([s.center[:2] - np.array(s.inner) / 2 for s in slots.values()], 0) - 40
    high = np.max([s.center[:2] + np.array(s.inner) / 2 for s in slots.values()], 0) + 40
    rim, out = max(s.center[2] for s in slots.values()), []
    for depth, K, T, *_ in shots:
        z = np.asarray(depth, float)
        v, u = np.mgrid[:z.shape[0], :z.shape[1]]
        step = np.maximum(np.abs(np.diff(z, axis=0, prepend=z[:1])), np.abs(np.diff(z, axis=1, prepend=z[:, :1])))
        smooth = cv2.dilate((step > JUMP).astype(np.uint8), np.ones((3, 3))) == 0
        ok = (z > 0) & np.isfinite(z) & smooth
        P = np.stack([(u[ok] - K[0, 2]) / K[0, 0] * z[ok], (v[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok]], 1) @ T[:3, :3].T + T[:3, 3]
        out.append(P[(P[:, :2] > low).all(1) & (P[:, :2] < high).all(1) & (P[:, 2] > rim + ABOVE_RIM) & (P[:, 2] < rim + TALLEST)])
    P = np.concatenate(out)
    if not len(P):
        return P
    return P[np.unique(np.round(P / 2), axis=0, return_index=True)[1]]


def lumps(P):
    """서로 붙은 점들끼리 나눈다. 너무 작은 것은 뺀다"""
    if len(P) < FEW:
        return []
    _, name = connected_components(cKDTree(P).sparse_distance_matrix(cKDTree(P), JOIN))
    return [P[name == k] for k in np.unique(name) if (name == k).sum() >= FEW]


def pixels(P, K, T):
    X = (np.atleast_2d(P) - T[:3, 3]) @ T[:3, :3] @ np.asarray(K).T
    return X[:, :2] / X[:, 2:]


def green(bgr, seeds, low_down=None):
    """seeds(픽셀)가 가장 많이 든 진녹색 덩어리. 뚜렷하지 않으면 None. low_down: 손잡이보다 한참 낮은 화소(책상 위의 초록 물건이 손잡이와 겹쳐 보인다)"""
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    (low, high), rich, light = GREEN
    mask = ((h > low) & (h < high) & (s > rich) & (v < light)).astype(np.uint8)
    if low_down is not None:
        mask[low_down] = 0
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9))), cv2.MORPH_OPEN, np.ones((5, 5)))
    count, name = cv2.connectedComponents(mask)
    uv = np.int32(np.rint(seeds))
    uv = uv[(uv >= 0).all(1) & (uv[:, 0] < mask.shape[1]) & (uv[:, 1] < mask.shape[0])]
    if count < 2 or not len(uv):
        return None
    hits = np.bincount(name[uv[:, 1], uv[:, 0]], minlength=count)
    hits[0] = 0
    return name == hits.argmax() if hits.max() >= MATCH * len(uv) else None


def center_line(shots, P):
    """손잡이 겉면의 점들 P가 가리키는 손잡이의 holder_plan.Stuck. 사진마다 손잡이 윤곽의 중심선을 찾고, 중심선과 카메라를 잇는 면들이 만나는 선을 축으로 본다.
    깊이로는 입구 위로 나온 짧은 부분만 재게 되어 기울기가 20도까지 틀렸다(12-31 쇠줄). 색으로는 입구 아래의 손잡이까지 다 보인다."""
    N, C, masks = [], [], []
    for depth, K, T, bgr in shots:
        z = np.asarray(depth, float)
        v, u = np.mgrid[:z.shape[0], :z.shape[1]]
        high = ((u - K[0, 2]) / K[0, 0] * T[2, 0] + (v - K[1, 2]) / K[1, 1] * T[2, 1] + T[2, 2]) * z + T[2, 3]
        mask = green(bgr, pixels(P, K, T), (z > 0) & (high < P[:, 2].min() - HANDLE))
        if mask is None:
            continue
        v, u = np.nonzero(mask)
        Q = np.stack([u, v], 1).astype(float)
        mid, way = Q.mean(0), np.linalg.svd(Q - Q.mean(0), full_matrices=False)[2][0]
        rays = [np.linalg.solve(K, [*(mid + way * t), 1.0]) for t in (-50, 50)]
        n = T[:3, :3] @ np.cross(*rays)
        N.append(n / np.linalg.norm(n))
        C.append(T[:3, 3])
        masks.append((mask, K, T, abs((Q - mid) @ [-way[1], way[0]])))
    if len(N) < 3:
        raise ValueError(f"진녹색 손잡이가 사진 {len(N)}장에서만 보임")
    N, C = np.array(N), np.array(C)
    up = np.linalg.svd(N)[2][2]
    up = up * np.sign(up[2])
    for k in range(len(N)):
        d = np.linalg.svd(np.delete(N, k, 0))[2][2]
        if np.degrees(np.arccos(min(abs(d @ up), 1.0))) > SPREAD:
            raise ValueError("사진마다 손잡이 방향이 다름")
    at = np.linalg.lstsq(N, (N * C).sum(1), rcond=None)[0]
    at = at + up * ((P.mean(0) - at) @ up)
    if np.linalg.norm(np.cross(P.mean(0) - at, up)) > APART + THICK[1] / 2:
        raise ValueError("색으로 본 손잡이와 깊이로 본 손잡이의 자리가 다름")
    t, ends, wide = np.arange(150.0, -20.0, -0.5), [], []
    for mask, K, T, off in masks:
        uv = np.int32(np.rint(pixels(at + up * t[:, None], K, T)))
        ok = (uv >= 0).all(1) & (uv[:, 0] < mask.shape[1]) & (uv[:, 1] < mask.shape[0])
        inside = np.nonzero(ok)[0][mask[uv[ok, 1], uv[ok, 0]]]
        wide.append(2 * np.percentile(off, 95) * ((at - T[:3, 3]) @ T[:3, 2]) / K[0, 0])
        if len(inside):
            back = (T[:3, 3] - at) / np.linalg.norm(T[:3, 3] - at)
            lean = max(back @ up, 0.0)                       # 비스듬히 보면 끝 면까지 보여 길게 잰다. 끝이 평평하면 반지름 * lean / 옆, 둥글면 거의 0이라 그 가운데를 뺀다
            ends.append(t[inside[0]] - wide[-1] / 4 * lean / np.sqrt(max(1 - lean ** 2, 0.1)))
    if len(ends) < 3 or np.ptp(ends) > END_SPREAD:
        raise ValueError("손잡이 끝이 사진마다 다름")
    width = float(np.median(wide))
    if not THICK[0] <= width <= THICK[1]:
        raise ValueError(f"굵기가 {width:.0f}mm로 보임")
    return holder_plan.Stuck(at + up * float(min(ends)), up, width)     # 길게 재는 쪽으로만 틀리므로 가장 짧은 것을 쓴다


def in_slot(stuck, slots):
    """축을 입구 높이까지 늘려 어느 칸에 들어가는지. 없으면 None"""
    for s in slots.values():
        at = stuck.top - stuck.up * (stuck.top[2] - s.center[2]) / stuck.up[2]
        if (np.abs(at - s.center)[:2] < np.array(s.inner) / 2 + 3).all():
            return s.id
    return None


def named(stuck, slot):
    """날 끝이 칸 바닥에 닿아 있다고 보고 길이로 가린 공구 이름. 뚜렷하지 않으면 None"""
    floor = slot.center[2] - slot.depth
    miss = sorted((abs((stuck.top - stuck.up * length)[2] - floor), name) for name, length in LENGTH.items())
    return miss[0][1] if miss[0][0] <= OFF_FLOOR and miss[0][0] + CLEAR < miss[1][0] else None


def measure(shots, slots, name):
    """(name의 Stuck, 꽂힌 칸 번호, 나머지 것들 [(KD 트리, 반지름)]). 어느 칸에 있든 찾는다. 없거나 못 재면 Stop"""
    found, rest, why = None, [], "꽂이 위로 나온 공구가 보이지 않습니다"
    for part in lumps(above(shots, slots)):
        near = cKDTree(part), 4.0                            # 보이는 겉면의 점이라 조금만 부풀린다
        try:
            s = center_line(shots, part)
            at = in_slot(s, slots)
            who = named(s, slots[at]) if at else None
            if who == name and found is None:
                found = s, at
                continue
            why = f"{at}번 칸에는 {KO[who]}{'가' if who == 'screwdriver' else '이'} 있습니다" if who else "꽂이에 무언가 있지만 길이로 드라이버인지 쇠줄인지 가리지 못했습니다"
        except ValueError as e:
            why = f"꽂이 위로 무언가 보이지만 재지 못했습니다({e}). 손잡이가 가려지거나 진녹색이 아니면 재지 못합니다"
        rest.append(near)
    if found is None:
        raise Stop(f"꽂이에서 {KO[name]}{'를' if name == 'screwdriver' else '을'} 찾지 못했습니다. {why}.")
    return *found, rest


class Take(Put):
    pull = tool_give.PULL
    calm = {"timeout": 120.0}      # 당기기를 기다리는 시간(초). 15초는 사람이 다가오는 사이에 끝났다(12-31 실기)
    tail = 0.0

    def target(self, name):
        self.kind, self.slot = name, self.slots[PLACE[name]]
        things = [self.walls, *(holder_plan.standing(s, 95.0) for s in self.slots.values())]
        self.others = [(np.asarray(tree.data), r) for tree, r in things]     # 재기 전이라 두 칸 다 찬 것으로 보고 피한다

    def photos(self):
        """꽂이를 LOOKS에서 이어서 찍고 마지막 자리에 그대로 있는다. 자세 사이에 여유가 없을 때만 홈포즈를 거친다. [(깊이, K, 카메라 자세, 컬러)]"""
        rim = np.mean([s.center for s in self.slots.values()], 0) + [0, 0, 30.0]
        at, legs = np.asarray(HOME, float), {}               # legs: {자세 번호: 거기까지 차례로 갈 길들}
        views = {}
        for i, _, q in holder_look.poses(self.X, rim, self.rack, holder_plan.hang.rods(self.rack), LOOKS):
            if self.open_way(between(HOME, q)):              # 언제든 홈포즈로 돌아올 수 있는 자세만 쓴다
                views.setdefault(i, []).append(q)
        while views:
            _, i, k = min((float(np.abs(q - at).max()), i, k) for i, qs in views.items() for k, q in enumerate(qs))
            q = views.pop(i)[k]
            way = between(at, q)
            legs[i] = [way] if self.open_way(way) else [between(at, HOME), between(HOME, q)]
            at = q
        if len(legs) < 2:
            raise Stop("꽂이를 두 방향 넘게 찍을 자세가 없습니다.")
        folder = os.path.join(settings.DATA_DIR, time.strftime("take_%m%d_%H%M%S"))
        os.makedirs(folder)
        shots, views = [], []
        for i, ways in legs.items():
            for way in ways:
                self.travel(way, "이동: 꽂이 보러")
            bgr, dep, q = self.look("꽂이 찍는 중")
            T = self.camera(q)
            shots.append((dep, self.K, T, bgr))
            cv2.imwrite(f"{folder}/{i}.png", bgr)
            cv2.imwrite(f"{folder}/{i}_depth.png", np.clip(np.nan_to_num(dep), 0, 65535).astype(np.uint16))
            views.append({"name": str(i), "camera": T.tolist(), "joints": q.tolist()})
        with open(f"{folder}/views.json", "w") as f:
            json.dump({"K": np.asarray(self.K).tolist(), "table": self.table, "views": views}, f)
        log.info(f"사진: {folder}")
        return shots

    def aim_take(self, shots):
        stuck, at, rest = measure(shots, self.slots, self.kind)
        self.slot = self.slots[at]
        log.info(f"{self.kind}: {at}번 칸, 수직에서 {np.degrees(np.arccos(stuck.up[2])):.0f}도 기울고 굵기 {stuck.width:.0f}mm, 손잡이 끝은 입구에서 {stuck.top[2] - self.slot.center[2]:.0f}mm 위"
                 + (f". 옆에 {len(rest)}개가 더 보여 피합니다" if rest else ""))
        plan, how = holder_plan.plan_take(stuck, LENGTH[self.kind], self.slot, self.slots, self.rack, self.table, home_ends(), rest, self.robot.posj())
        if plan is None:
            raise Stop(f"뽑을 수 없습니다: {how}.")
        log.info(f"뽑기: {how}")
        self.stuck, self.plan = stuck, plan
        self.wide = stuck.width + holder_plan.TAKE_WIDE

    def open_to(self, width):
        now, got = self.fingers(width)
        if got or not abs(now - width) <= 5:
            raise Stop(f"손가락이 {width:.0f}mm로 벌어지지 않았습니다(지금 {now:.0f}mm).")

    def back_off(self):
        """못 잡았을 때 벌리고 왔던 길로 돌아간다."""
        self.open_to(self.wide)
        self.follow(self.plan.enter[::-1], "이동: 뒤로 빠지기")
        self.joint_to(HOME, "이동: 홈포즈로")

    def take_out(self):
        p = self.plan
        self.step("공구 앞으로", p.go[0])
        self.open_to(self.wide)
        for q in p.go[1:]:
            self.joint_to(q, "이동: 공구 앞으로")
        # 묻지 않고 바로 잡는다(12-31 사용자 결정). --step을 붙이면 묻는다
        if not self.go and self.ask("  손이 손잡이를 똑바로 향하고 두 손가락 사이에 손잡이가 들어오는지 보세요. Enter = 잡기, q = 그만두기: ", "공구 앞") != "":
            self.joint_to(HOME, "이동: 홈포즈로")
            return False
        limit, self.push_limit = self.push_limit, PUSH
        try:
            self.follow(p.enter[:-NEAR], "이동: 공구로 다가가기", FAST)
            self.follow(p.enter[-NEAR - 1:], "이동: 공구로 다가가기", LINE)
            width, gripped = self.fingers(max(self.stuck.width - 2 * OTHER, 0.0))
            if not gripped or width <= EMPTY or abs(width - self.stuck.width) > OTHER:
                self.push_limit = limit
                self.back_off()
                raise Stop(f"잡지 못했습니다(오므린 폭 {width:.1f}mm, 잰 굵기 {self.stuck.width:.0f}mm). 놓고 홈포즈로 돌아왔습니다.")
            log.info(f"잡았습니다: 폭 {width:.1f}mm")
            self.held = width
            self.follow(p.pull, "이동: 뽑기", LINE)
        finally:
            self.push_limit = limit
        for q in p.bring[1:]:
            self.joint_to(q, "이동: 공구를 들고 홈포즈로")
        return True

    def give(self):
        tool_give.wait_pull(self, self.pull)
        self.held = None
        self.open_to(self.wide)
        away = np.abs(self.robot.posj() - HOME).max() > 0.5
        if self.ask("  공구를 빼고 손을 치운 뒤 Enter" + (" = 손목을 돌려 홈포즈로, q = 이대로 끝내기: " if away else ": "), "공구를 가져가세요") == "" and away:
            self.joint_to(HOME, "이동: 홈포즈로")

    def run(self, name, touch=True):
        """건네고 홈포즈로 돌아왔을 때만 True. touch가 거짓이면 재고 계산하는 데서 끝낸다."""
        self.target(name)
        self.connect_gripper()
        self.go_home(self.empty_hand())
        back = self.begin()
        if not self.ready_for("둘레를 비우고 홈포즈로", back[0]):
            return False
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        shots = self.photos()
        try:
            self.aim_take(shots)
        except Stop:
            self.back_to(HOME, "이동: 홈포즈로")
            raise
        if not touch:
            self.back_to(HOME, "이동: 홈포즈로")
            log.info("재고 계산만 했습니다. 공구는 건드리지 않았습니다.")
            return True
        if not self.take_out():
            return False
        self.give()
        log.info("다 끝났습니다.")
        return True


def main():
    parser = argparse.ArgumentParser(prog="holder_take", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("look", "run"))
    parser.add_argument("tool", type=job, help="screwdriver(드라이버)나 file(쇠줄)")
    parser.add_argument("--pull", type=tool_give.parse_pull, default=tool_give.PULL, help=f"놓을 때까지 당기는 힘(N), 기본 {tool_give.PULL:g}")
    parser.add_argument("--off", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"), help="칸을 옮길 거리(mm, 로봇 좌표). 10까지")
    parser.add_argument("--force", type=grip.parse_force, default=Pick.force, help=f"쥐는 힘(N), 3~40. 기본 {Pick.force}")
    parser.add_argument("--scene", default=scene_dir(), type=scene_dir, help="hooks.json과 holders.json이 있는 폴더")
    parser.add_argument("--web", action="store_true")
    step_option(parser)
    a = parser.parse_args()
    if not max(map(abs, a.off)) <= 10:
        parser.error("--off는 10mm까지입니다. 더 어긋나면 꽂이를 다시 스캔하세요")
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(errors="replace")
    p = Take(settings.load())
    p.go, p.force, p.pull = not a.step, a.force, a.pull
    p.home_first, p.quick = True, QUICK
    p.begun = p.go                                           # 3초 알리고 움직이므로 시작할 때 Enter를 또 받지 않는다
    try:
        p.setup(a.scene, a.off)
        if a.web or os.getenv("SSH_CONNECTION"):
            p.web = Web(p.ros.node)
        p.run(a.tool, a.what == "run")
    except grip.GripError as e:
        raise Stop(str(e)) from e
    finally:
        p.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
