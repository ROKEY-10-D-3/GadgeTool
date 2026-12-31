"""새 공구를 등록할 때 보여 줄 추천 이름을 만든다. 공구 모델이 준 종류에 윤곽 안의 색을 붙인다. 카메라와 모델 없이 계산만 한다.

  suggest("pliers", bgr, outline)                       Name(kind='pliers', color='black', ko='검은 플라이어', name='pliers_black')
  suggest("pliers", bgr, outline, ["검은 플라이어"])     이미 있는 이름이면 '검은 플라이어 2', 'pliers_black_2'

색이 애매하면 color가 None이고 이름은 종류만이다. 추천일 뿐이므로 사용자가 고르거나 고친 뒤에 저장한다.
'워터펌프'나 '롱노즈' 같은 세부 종류와, 전에 등록한 공구인지는 알지 못한다.
"""
from collections import namedtuple

import cv2
import numpy as np

KINDS = dict(hammer="망치", cutter="커터칼", ruler="쇠자", screwdriver="드라이버", monkey_wrench="몽키", wrench="렌치", file="쇠줄",
             square="직각자", saw="톱", pliers="플라이어", nut_plate="너트 플레이트", bolt="볼트")
COLORS = dict(red="빨간", orange="주황", yellow="노란", green="초록", blue="파란", purple="보라", black="검은", silver="은색")
# 색상(H)의 끝값. 청록과 파랑은 조명에 따라 오가서 둘 다 파랑으로 부른다
HUES = (8, "red"), (18, "orange"), (38, "yellow"), (80, "green"), (130, "blue"), (165, "purple"), (181, "red")
VIVID, DARK = 90, 75      # 채도가 VIVID보다 높으면 색이 있는 곳, 아니면서 밝기가 DARK 이하면 검은 곳, 나머지는 쇠
WHITE = 230               # 둘레의 흰 책상을 이 밝기로 맞춘 뒤에 잰다
ENOUGH = 0.15             # 색이 있는 곳이 윤곽의 이만큼은 되어야 색 이름을 붙인다
MOST = 0.5                # 쇠를 뺀 나머지에서 그 색이 이만큼은 되어야 한다
BLACK, METAL = 0.35, 0.8  # 검은 곳이나 쇠가 이만큼이면 검은, 은색
FEW = 0.35                # 검은 공구에 섞여도 되는 다른 색(쇠를 뺀 나머지에서)
RING = 25                 # 둘레로 볼 폭(px)
DIM = 40                  # 둘레가 이보다 어두우면(0~255) 색을 믿지 않는다

Name = namedtuple("Name", "kind color ko name")


def shares(bgr, outline):
    """{색 이름: 윤곽에서 차지하는 비율}. black과 silver(쇠)도 들어 있다. 잴 수 없으면 None"""
    points = np.asarray(outline, np.float64).reshape(-1, 2)
    if len(points) < 3:
        return None
    # 윤곽 둘레만 잘라서 본다
    (x0, y0), (x1, y1) = np.maximum(points.min(0) - RING - 10, 0).astype(int), points.max(0).astype(int) + RING + 10
    bgr = bgr[y0:y1, x0:x1]
    if not bgr.size:
        return None
    mask = cv2.fillPoly(np.zeros(bgr.shape[:2], np.uint8), [np.rint(points - [x0, y0]).astype(np.int32)], 1)
    inside = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    near = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    ring = (cv2.dilate(near, np.ones((2 * RING + 1,) * 2, np.uint8)) > 0) & (near == 0)
    if inside.sum() < 200 or ring.sum() < 200:
        return None
    value = bgr.max(axis=2)
    white = np.median(bgr[ring & (value >= np.percentile(value[ring], 60))], axis=0)      # 옆에 놓인 다른 공구보다 책상이 밝다
    if white.max() < DIM:
        return None
    fixed = np.clip(bgr[inside] / np.maximum(white, 1) * WHITE, 0, 255).astype(np.uint8)
    h, s, v = cv2.cvtColor(fixed[None], cv2.COLOR_BGR2HSV)[0].T
    vivid = (s > VIVID) & (v > DIM)
    which = np.searchsorted([end for end, _ in HUES], h, side="right")
    out = dict.fromkeys(COLORS, 0.0)
    for i, (_, color) in enumerate(HUES):
        out[color] += float((vivid & (which == i)).mean())
    out["black"] = float((~vivid & (v <= DARK)).mean())
    out["silver"] = float((~vivid & (v > DARK)).mean())
    return out


def color_of(bgr, outline):
    """공구를 부를 색의 이름(COLORS의 키). 애매하거나 잴 수 없으면 None"""
    part = shares(bgr, outline)
    if part is None:
        return None
    if part["silver"] >= METAL:
        return "silver"
    painted = 1 - part["silver"]                    # 공구 대부분에 있는 쇠는 빼고 비교한다
    best = max((c for c in part if c not in ("black", "silver")), key=part.get)
    if part[best] >= ENOUGH and part[best] >= MOST * painted:
        return best
    if part["black"] >= BLACK and painted - part["black"] <= FEW * painted:
        return "black"
    return None


def suggest(kind, bgr, outline, taken=()):
    """추천 이름. kind는 모델이 준 이름, taken은 이미 쓰는 이름들(ko와 name을 섞어 주어도 된다)."""
    color = color_of(bgr, outline)
    ko, name = KINDS.get(kind, kind), kind
    if color:
        ko, name = f"{COLORS[color]} {ko}", f"{kind}_{color}"
    taken = {str(t).replace(" ", "") for t in taken}                    # '검은플라이어'로 등록했어도 같은 이름이다
    number, end, tail = 1, "", ""
    while (ko + end).replace(" ", "") in taken or name + tail in taken:
        number += 1
        end, tail = f" {number}", f"_{number}"
    return Name(kind, color, ko + end, name + tail)
