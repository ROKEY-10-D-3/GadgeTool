"""책상에 누운 공구를 위에서 어떻게 잡을지 계산한다. 로봇을 움직이지 않는다. 길이는 mm, 각도는 도.

공구 윤곽(로봇 좌표의 XY)에서 손잡이 방향과 머리 쪽을 찾고, 잡을 점과 폭을 정한다.
그리퍼 높이는 gt_control의 grasp.py가 계산한다.
잡을 점은 좌표가 아니라 "머리 끝에서 전체 길이의 몇 배"(ratio)로 다룬다. 공구가 어떻게 놓여도 다시 쓸 수 있다.
"""
from typing import NamedTuple

import cv2
import numpy as np

PX = 0.5                      # 윤곽을 살필 때 한 칸의 크기(mm)
HEAD = 1.3                    # 한쪽 끝이 반대쪽보다 이만큼 넓어야 머리로 본다
THIN = 1.4                    # 가운데 폭의 이 배수까지를 손잡이로 본다
NECK = 20.0                   # 비율을 모를 때 머리에서 이만큼 떨어진 손잡이를 잡는다. 손끝 폭의 절반과 여유
SPARE = 15.0                  # 내려갈 때 공구와 손가락 사이의 한쪽 여유
SQUEEZE = 10.0                # 공구 폭보다 이만큼 더 오므리라고 해야 힘이 걸린다
WIDEST = 100.0                # 고무를 붙인 RG2가 벌릴 수 있는 폭


class CannotGrasp(Exception):
    """잡으면 안 되거나 어디를 잡을지 알 수 없음"""


class Grasp(NamedTuple):
    point: tuple              # 잡을 점 (x, y)
    handle_deg: float         # 손잡이에서 머리로 가는 방향. 머리를 못 가리면 0~180
    close_deg: float          # 손가락이 오므라드는 방향. 손잡이와 직각
    width: float              # 잡을 곳의 폭
    ratio: float              # 머리 끝에서의 거리 / 전체 길이. 성공하면 DB에 남길 값
    length: float
    open_to: float            # 내려가기 전에 벌릴 폭
    close_to: float           # 오므리라고 명령할 폭
    head: bool                # 어느 쪽이 머리인지 알아냈는지


def to_plane(pixels, K, T, z):
    """픽셀을 높이 z인 수평면 위의 로봇 좌표 XY로 바꾼다. K는 카메라 행렬, T는 로봇에서 본 카메라(4x4)."""
    uv = np.asarray(pixels, float).reshape(-1, 2)
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T @ T[:3, :3].T
    return T[:2, 3] + rays[:, :2] * ((z - T[2, 3]) / rays[:, 2])[:, None]


def _profile(P, mid, deg):
    """손잡이 방향을 가로축으로 돌려 칸마다 (가로 위치, 폭, 가운데의 세로 위치)를 구한다."""
    a = np.radians(deg)
    Q = (P - mid) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    low = Q.min(0) - 2 * PX
    size = np.ceil((Q.max(0) - low) / PX).astype(int) + 3
    img = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(img, [np.round((Q - low) / PX).astype(np.int32)], 1)
    n = img.sum(0).astype(float)
    x = np.nonzero(n)[0]
    y = (img * np.arange(size[1])[:, None]).sum(0)[x] / n[x]
    return x * PX + low[0], n[x] * PX, y * PX + low[1]


def plan(outline, ratio=None):
    """윤곽 -> Grasp. ratio를 모르면(None) 머리 바로 옆 손잡이를, 머리가 없는 공구는 가운데를 잡는다."""
    P = np.asarray(outline, float).reshape(-1, 2)
    if len(P) < 3 or ratio is not None and not 0 < ratio < 1:
        raise CannotGrasp("윤곽이나 비율이 잘못되었습니다")
    mid, (w, h), deg = cv2.minAreaRect(P.astype(np.float32))
    mid = np.array(mid)
    deg += 90 if h > w else 0
    if max(w, h) < 30 or max(w, h) < 1.5 * min(w, h):
        raise CannotGrasp("길쭉하지 않아 손잡이 방향을 알 수 없습니다")
    for _ in range(4):                                 # 머리를 빼고 손잡이의 가운뎃줄에 방향을 맞춘다
        x, wide, y = _profile(P, mid, deg)
        thin = wide <= THIN * np.median(wide)
        deg += np.degrees(np.arctan(np.polyfit(x[thin], y[thin], 1)[0]))

    x, wide, y = _profile(P, mid, deg)
    n = max(len(x) // 4, 1)
    left, right = wide[:n].mean(), wide[-n:].mean()
    known = max(left, right) >= HEAD * min(left, right)
    if known and left > right:                         # 머리가 늘 +x 쪽에 오게 뒤집는다
        deg += 180
        x, wide, y = _profile(P, mid, deg)
    length = float(x[-1] - x[0] + PX)
    if not known and ratio is not None and abs(ratio - 0.5) > 0.05:
        raise CannotGrasp("어느 쪽이 머리인지 알 수 없습니다")

    if ratio is None:
        ratio = 0.5
        if known:
            head = np.nonzero(wide[len(x) // 2:] > THIN * np.median(wide))[0]
            if len(head):
                ratio = (x[-1] - x[len(x) // 2 + head[0]] + NECK) / length
    near = np.abs(x - (x[-1] - ratio * length)) <= 8   # 손끝이 닿는 앞뒤 8mm
    if not near.any():
        raise CannotGrasp("잡을 점이 공구 밖입니다")
    width = float(wide[near].max())
    if width + 2 * SPARE > WIDEST:
        raise CannotGrasp(f"잡을 곳의 폭이 {width:.0f}mm라 손가락이 들어갈 자리가 모자랍니다")
    a = np.radians(deg)
    at = np.array([x[-1] - ratio * length, y[near].mean()])
    point = mid + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ at
    deg = float(deg % (360 if known else 180))
    return Grasp(tuple(map(float, point)), deg, (deg + 90) % 180, width, float(ratio), length,
                 width + 2 * SPARE, max(width - SQUEEZE, 0.0), bool(known))


def holding(measured, grasp):
    """오므린 뒤 그리퍼가 알려 준 폭으로 공구를 잡았는지 판단한다."""
    return measured > grasp.close_to + 2 and abs(measured - grasp.width) < 8
