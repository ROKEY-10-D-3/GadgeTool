"""버튼 하나를 로봇이 갈 목표로 바꾸고, 저장한 위치를 관리한다. 로봇에 연결하지 않는다. 길이는 mm, 각도는 도."""
import json
import os
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation

from gt_control.common.auto_calib import forward
from gt_control.common.posture import floor_gap
from gt_control.common.robot import pose_to_mat
from gt_control.common.tool_shoot import HOME as HOME_JOINTS

# ---------------------------------------------------------------- 저장한 로봇 위치
# 관리자가 저장한 로봇 위치. 기록 폴더의 ui_points.json에 남는다.
HOME = "처음 자세"


class Points:
    def __init__(self, file):
        self.file, self.lock, self.items = file, threading.Lock(), {}
        if os.path.exists(file):
            with open(file, encoding="utf-8") as f:
                self.items = json.load(f)

    def all(self):
        with self.lock:
            return [self.home(), *self.items.values()]

    @staticmethod
    def home():
        return {"name": HOME, "posj": [float(v) for v in HOME_JOINTS], "posx": None, "tcp": "", "saved": "", "fixed": True}

    def get(self, name):
        if name == HOME:
            return self.home()
        with self.lock:
            if name not in self.items:
                raise Refused(f"저장한 위치가 없습니다: {name}")
            return self.items[name]

    def save(self, name, posj, posx, tcp, replace=False):
        name = str(name or "").strip()
        if not 1 <= len(name) <= 20:
            raise Refused("이름은 1~20자로 쓰세요.")
        with self.lock:
            if name == HOME or (name in self.items and not replace):
                raise Refused(f"이미 있는 이름입니다: {name}")
            self.write({**self.items, name: {
                "name": name, "posj": [round(float(v), 3) for v in posj], "posx": [round(float(v), 3) for v in posx],
                "tcp": tcp, "saved": time.strftime("%Y-%m-%d %H:%M")}})

    def delete(self, name):
        with self.lock:
            if name not in self.items:
                raise Refused(f"지울 수 없는 위치입니다: {name}")
            self.write({k: v for k, v in self.items.items() if k != name})

    def write(self, items):
        """쓰다가 꺼져도 앞의 파일이 남게 새 파일을 다 쓴 뒤 바꾼다."""
        with open(self.file + ".new", "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=1)
        os.replace(self.file + ".new", self.file)
        self.items = items


# ---------------------------------------------------------------- moves
TIP_LENGTH = 208.4 + 31.0      # 플랜지에서 닫힌 손끝까지(tool_shoot의 TCP_LENGTH + TIP)
FAR = 100.0                    # 한 번 눌러서 가는 최대 거리. 서버가 죽어도 여기서 멈춘다
TURN = 30.0                    # 한 번 눌러서 도는 최대 각도
STEPS = (1.0, 5.0, 10.0)       # 조금씩 움직일 때 고를 수 있는 값(mm 또는 도)
LINE_SPEED, JOINT_SPEED, TURN_SPEED = 100.0, 20.0, 20.0      # 속도 100%일 때(mm/s, 도/s, 도/s)
JOINT_LIMIT = np.array([355, 355, 145, 355, 355, 355.0])     # M0609의 관절 한계에서 5도 안쪽
TIP_MARGIN, ARM_MARGIN = 3.0, 10.0      # 닫힌 손끝과 팔이 책상에서 떨어져 있어야 하는 거리


class Refused(Exception):
    """로봇을 움직이지 않은 이유. 화면에 그대로 보여 준다."""


def tip(q):
    """닫힌 손끝의 위치. TCP 설정과 상관없이 관절각으로만 구한다."""
    F = forward(q)[-1]
    return F[:3, :3] @ [0, 0, TIP_LENGTH] + F[:3, 3]


def mat_to_pose(T):
    import warnings
    with warnings.catch_warnings():          # 손이 똑바로 아래를 보면 첫째, 셋째 각이 하나로 정해지지 않지만 자세는 같다
        warnings.simplefilter("ignore")
        return [*map(float, T[:3, 3]), *map(float, Rotation.from_matrix(T[:3, :3]).as_euler("ZYZ", degrees=True))]


def amount(axis, step):
    """축과 고른 간격에 맞는 이동량"""
    if step is not None and step not in STEPS:
        raise Refused(f"간격은 {', '.join(f'{s:g}' for s in STEPS)} 가운데 고르세요.")
    return step or (FAR if axis < 3 else TURN)


def shorten(heights, floors):
    """바닥에 가까워지다 floors보다 낮아지기 직전의 번호. 이미 낮아도 올라가는 길은 막지 않는다."""
    for i in range(1, len(heights)):
        if heights[i] < floors and heights[i] < heights[i - 1] - 1e-6:
            return i - 1
    return len(heights) - 1


def joint_path(q, goal, table):
    """goal까지 가는 길 가운데 책상에 닿지 않는 데까지. (목표 관절각, 끝까지 가는지)"""
    q, goal = np.asarray(q, float), np.asarray(goal, float)
    path = np.linspace(q, goal, max(2, int(np.abs(goal - q).max()) + 1))
    last = len(path) - 1
    if table is not None:
        last = min(shorten([tip(p)[2] - table for p in path], TIP_MARGIN),
                   shorten([floor_gap(p, table) for p in path], ARM_MARGIN))
    return path[last], last == len(path) - 1


def joint_goal(q, axis, way, step, table):
    goal = np.array(q, float)
    goal[axis] = np.clip(goal[axis] + way * amount(3, step), -JOINT_LIMIT[axis], JOINT_LIMIT[axis])
    if (goal[axis] - q[axis]) * way < 0.05:
        raise Refused(f"J{axis + 1}이 움직일 수 있는 끝에 있습니다. 반대쪽으로 움직이세요.")
    goal, _ = joint_path(q, goal, table)
    if np.abs(goal - q).max() < 0.05:
        raise Refused("책상에 닿을 수 있어 움직이지 않았습니다. 먼저 팔을 올리세요.")
    return goal


def line_goal(posx, q, frame, axis, way, step, table):
    """frame이 base면 로봇 기준, tool이면 손끝 기준. 회전은 지금 TCP를 중심으로 한다."""
    T, size = pose_to_mat(posx), way * amount(axis, step)

    def at(f):
        G = T.copy()
        if axis < 3:
            shift = np.eye(3)[axis] * size * f
            G[:3, 3] += shift if frame == "base" else T[:3, :3] @ shift
        else:
            R = Rotation.from_euler("xyz"[axis - 3], size * f, degrees=True).as_matrix()
            G[:3, :3] = R @ T[:3, :3] if frame == "base" else T[:3, :3] @ R
        return G

    parts = np.linspace(0, 1, 51)
    last = 1.0
    if table is not None:
        end = np.linalg.inv(T) @ [*tip(q), 1.0]                   # TCP에서 본 손끝
        last = parts[shorten([(at(f) @ end)[2] - table for f in parts], TIP_MARGIN)]
    if last == 0:
        raise Refused("책상에 닿을 수 있어 움직이지 않았습니다. 먼저 팔을 올리세요.")
    return mat_to_pose(at(last))


def speeds(percent):
    """(직선 mm/s, 관절 도/s, 회전 도/s)"""
    f = min(100.0, max(1.0, float(percent))) / 100
    return LINE_SPEED * f, JOINT_SPEED * f, TURN_SPEED * f
