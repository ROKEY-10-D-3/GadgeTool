"""YOLO가 찾은 공구 조각들을 공구 하나의 윤곽으로 합친다. merge는 무슨 공구인지 보지 않고, merge_named는 조각들의 이름을 모아 함께 돌려준다.

같은 공구도 이미지 크기에 따라 손잡이나 머리의 일부가 빠진다. 여러 크기로 찾아 겹치는 것을 합치면 빠진 곳이 메워진다.
"""
from typing import NamedTuple

import cv2
import numpy as np

# ---------------------------------------------------------------- 웹캠 윤곽을 로봇 좌표로
# 웹캠에서 찾은 공구 윤곽(픽셀)을 로봇 베이스 좌표로 바꾼다. ROS와 로봇 없이 쓴다. 길이는 mm, 각은 도.
#
# 공구의 방향(heading)은 위에서 보아 베이스 X축에서 Y축 쪽으로 돌아간 각이다. 앞뒤를 가리지 않으므로 0~180으로 쓴다.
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


# ---------------------------------------------------------------- tool_outline
SAME = 0.3                    # 작은 쪽 넓이의 이 배수보다 많이 겹치면 같은 공구로 본다
GAP = 15                      # 한 공구의 조각 사이를 메우는 폭(픽셀)


def merge(masks, confs):
    """[(확신도, 윤곽 Nx2)]. masks는 같은 크기의 0/1 영상들, confs는 그 확신도. 확신도가 높은 것부터."""
    return [(conf, line) for conf, line, _ in merge_named(masks, confs)]


def merge_named(masks, confs, names=None):
    """[(확신도, 윤곽 Nx2, {이름: 그 이름으로 답한 조각의 가장 높은 확신도})]. names는 조각마다의 이름(없으면 빈 사전).
    합친 공구 하나를 여러 이름으로 답할 수 있다(몽키를 커터칼로도 답하는 것처럼). 어느 이름을 믿을지는 받는 쪽이 정한다."""
    names = [None] * len(masks) if names is None else list(names)
    groups = []
    for conf, mask, name in sorted(zip(confs, masks, names), key=lambda m: -m[0]):
        mask = np.asarray(mask) > 0
        if not mask.any():
            continue
        votes = {} if name is None else {name: float(conf)}
        same = [g for g in groups if (g[1] & mask).sum() > SAME * min(g[1].sum(), mask.sum())]
        for g in same:
            mask, conf = mask | g[1], max(conf, g[0])
            for n, c in g[2].items():
                votes[n] = max(c, votes.get(n, 0.0))
            groups = [h for h in groups if h is not g]
        groups.append((conf, mask, votes))
    out = []
    for conf, mask, votes in sorted(groups, key=lambda g: -g[0]):
        whole = cv2.morphologyEx(np.pad(mask, GAP).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((GAP, GAP)))
        line = max(cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0] - GAP
        if len(line) > 10:
            out.append((float(conf), line, dict(sorted(votes.items(), key=lambda v: -v[1]))))
    return out
