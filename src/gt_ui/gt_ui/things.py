"""3D의 '물건만' 보기. 책상, 걸이대, 꽂이, 후크로 설명되는 점을 가려내고 나머지를 남긴다. 보기만 하는 것이고 움직임 판단에는 쓰지 않는다."""
import json

import numpy as np

from gt_control.holder import holder_plan
from gt_ui import hooks

FLAT = 8.0                    # 책상 면에서 이보다 낮으면 책상으로 본다(mm). 그만큼 납작한 물건은 안 보인다
BOARD = 12.0                  # 걸이판 면에서 이만큼 앞까지는 걸이판으로 본다
ROUND = 12.0                  # 후크 막대에서 이만큼
EDGE = 12.0                   # 꽂이와 받침의 바깥으로 이만큼
FOOT = 35.0                   # 걸이대 아래턱은 앞으로 이만큼 더 나와 찍힌다
FEW, NEAR = 8, 20.0           # NEAR 크기 칸과 그 둘레에 점이 FEW개보다 적으면 튄 점으로 본다


def bench(P, height):
    """찍힌 책상 면에서 잰 높이. 카메라 자세 오차로 조금 기울어 찍히므로 그때그때 면을 맞춘다."""
    up = P[:, 2] - height
    A = np.column_stack([P[:, :2] / 1000, np.ones(len(P))])
    for reach in (15.0, 8.0):
        on = np.abs(up) < reach
        if on.sum() < 300 or np.ptp(P[on, :2], axis=0).min() < 150:     # 책상이 조금만 보이면 저장한 높이를 쓴다
            break
        fit = np.linalg.lstsq(A[on], P[on, 2] - height, rcond=None)[0]
        if np.abs(fit[:2]).max() > 30 or abs(np.median(A[on] @ fit)) > 10:   # 1m에 30mm 넘게 기울면 책상이 아니다
            break
        up = P[:, 2] - height - A @ fit
    return up


def lonely(P):
    """둘레에 점이 거의 없는 점"""
    if not len(P):
        return np.zeros(0, bool)
    cell = np.floor(P / NEAR).astype(np.int64)
    cell -= cell.min(0) - 1
    size = cell.max(0) + 2
    step = np.array([size[1] * size[2], size[2], 1])
    keys, of, n = np.unique(cell @ step, return_inverse=True, return_counts=True)
    total = np.zeros(len(keys), int)
    for shift in np.stack(np.meshgrid(*[(-1, 0, 1)] * 3), -1).reshape(-1, 3) @ step:
        at = np.minimum(np.searchsorted(keys, keys + shift), len(keys) - 1)
        total += np.where(keys[at] == keys + shift, n[at], 0)
    return total[of.ravel()] < FEW


class Things:
    def __init__(self, folder, floor):
        """floor는 책상이 찍힌 [[x, y], [X, Y]](mm)"""
        scene = json.loads((folder / "scene.json").read_text())
        self.table, rack = scene["bench"]["height"], scene["rack"]
        # 걸이판은 책상 끝보다 뒤에 있다. 걸린 공구가 책상 밖으로 빠지지 않게 넓힌다
        self.floor = np.array([np.minimum(floor[0], rack["low"][:2]), np.maximum(floor[1], rack["high"][:2])], float)
        self.point = np.array(scene["rack"]["point"], float)
        self.out, self.up = hooks.axes(scene["rack"])
        self.holes = {(h["row"], h["col"]): np.array(h["xyz"], float) for h in scene["holes"]["list"]}
        self.boxes = [(np.array(o["low"], float) - (EDGE, EDGE, 99), np.array(o["high"], float) + (EDGE, FOOT, EDGE))
                      for o in scene["objects"]]
        if (folder / "holders.json").is_file():
            slots = holder_plan.load(folder)[0].values()
            half = [np.array(s.inner) / 2 + holder_plan.WALL + EDGE for s in slots]
            low = np.min([s.center[:2] - h for s, h in zip(slots, half)], 0)
            high = np.max([s.center[:2] + h for s, h in zip(slots, half)], 0)
            self.boxes.append((np.array([*low, -np.inf]), np.array([*high, max(s.center[2] for s in slots) + EDGE])))

    def known(self, P, spots):
        """P(mm)에서 물건이 아닌 점. spots는 후크의 {(행, 왼쪽 열, 오른쪽 열)}"""
        front = (P - self.point) @ self.out
        gone = (bench(P, self.table) < FLAT) | (front < BOARD)
        gone |= (P[:, :2] < self.floor[0]).any(1) | (P[:, :2] > self.floor[1]).any(1)
        for low, high in self.boxes:
            gone |= ((P > low) & (P < high)).all(1)
        near = np.flatnonzero(~gone & (front < hooks.PLATE + hooks.REACH + ROUND))
        for row, a, b in spots:
            if (row, a) not in self.holes or (row, b) not in self.holes:
                continue
            base = (self.holes[row, a] + self.holes[row, b]) / 2
            start = base + self.out * hooks.PLATE
            bend = start + self.out * hooks.BEND
            tip = start + self.out * hooks.REACH + self.up * hooks.RISE
            for p, q in ((start, bend), (bend, tip)):
                t = np.clip((P[near] - p) @ (q - p) / ((q - p) @ (q - p)), 0, 1)
                gone[near[np.linalg.norm(P[near] - p - t[:, None] * (q - p), axis=1) < ROUND]] = True
        left = np.flatnonzero(~gone)
        gone[left[lonely(P[left])]] = True
        return gone

    def mark(self, data, row, spots):
        """(물건이 아닌 점의 빈칸에 1을 적은 자료, 남은 물건 점의 수). row는 space3d.ROW"""
        points = np.frombuffer(data, row).copy()
        gone = self.known(points["p"].astype(float) * 1000, spots)
        points["c"][:, 3] = gone
        return points.tobytes(), int((~gone).sum())
