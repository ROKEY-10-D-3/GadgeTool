"""웹캠에서 찾은 공구 윤곽(픽셀)을 로봇 베이스 좌표로 바꾼다. ROS와 로봇 없이 쓴다. 길이는 mm, 각은 도.

공구의 방향(heading)은 위에서 보아 베이스 X축에서 Y축 쪽으로 돌아간 각이다. 앞뒤를 가리지 않으므로 0~180으로 쓴다.
"""
from typing import NamedTuple

import cv2
import numpy as np

EDGE_ON = 60.0                # 웹캠이 공구의 옆에서 이보다 비껴 보면(도) 기울기를 재지 않는다
SHORT = 40.0                  # 이보다 짧게 보이면(mm) 기울기를 재지 않는다


class Lying(NamedTuple):
    """판에 누운 공구"""
    x: float
    y: float
    heading: float
    length: float


class Tilt(NamedTuple):
    """든 공구. degrees가 +면 heading 쪽 끝이 올라가고 반대쪽 끝이 내려간 것이다."""
    degrees: float
    length: float


def lying(outline, webcam, tall=15.0):
    """판에 누운 공구의 가운데와 방향. tall은 공구의 두께로, 그 절반 높이에 윤곽이 있다고 본다.

    웹캠이 비스듬히 보므로, 앞뒤로 놓인 공구는 두께의 2~3배만큼 길게 나온다. 가운데와 방향은 거의 그대로다."""
    P = webcam.to_world(outline, webcam.z + tall / 2)
    if not np.isfinite(P).all():
        return None
    (x, y), (w, h), a = cv2.minAreaRect(P.astype(np.float32))
    return Lying(float(x), float(y), float((a if w >= h else a + 90) % 180), float(max(w, h)))


def eye(webcam):
    """웹캠이 있는 자리"""
    return -webcam.pose[:3, :3].T @ webcam.pose[:3, 3]


def turn_to_side(heading, x, y, webcam):
    """공구의 옆모습이 웹캠에 보이도록 돌릴 각. 위에서 보아 반시계가 +이고, 늘 90도 이하다."""
    e = eye(webcam)
    side = np.degrees(np.arctan2(e[1] - y, e[0] - x)) + 90
    return float((side - heading + 90) % 180 - 90)


def tilt(outline, webcam, x, y, heading):
    """(x, y) 위에 들린 공구가 수평에서 기운 각. 볼 수 없는 방향이면 None.

    공구가 heading 방향의 세로 평면 안에서만 기운다고 보고, 윤곽의 시선을 그 평면과 만나게 한다.
    그래서 웹캠이 위에서 비스듬히 봐도 화면의 각이 아니라 실제 각이 나온다."""
    if abs(turn_to_side(heading, x, y, webcam)) > EDGE_ON:
        return None
    a, e = np.radians(heading), eye(webcam)
    along, normal = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0])
    uv = webcam.flatten(np.asarray(outline, float).reshape(-1, 2))
    rays = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(webcam.K).T @ webcam.pose[:3, :3]
    far = (np.array([x, y, 0]) - e) @ normal / (rays @ normal)
    if not np.isfinite(far).all() or (far <= 0).any():
        return None
    P = e + rays * far[:, None]
    flat = np.c_[(P - [x, y, 0]) @ along, P[:, 2]].astype(np.float32)
    m = cv2.moments(flat.reshape(-1, 1, 2))                  # 점의 수가 아니라 넓이로 재어, 윤곽이 들쭉날쭉해도 덜 흔들린다
    if abs(m["m00"]) < 1:
        return None
    angle = np.degrees(0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    if m["m00"] < 0:
        angle = np.degrees(0.5 * np.arctan2(-2 * m["mu11"], m["mu02"] - m["mu20"]))
    length = float(np.ptp(flat @ [np.cos(np.radians(angle)), np.sin(np.radians(angle))]))
    return None if length < SHORT else Tilt(float(angle), length)
