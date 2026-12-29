"""걸이 자리마다 공구가 있는지 판단한다. 카메라와 모델 없이 계산만 한다(docs/scene_scan.md).

공구를 못 찾았다는 것만으로 비었다고 하지 않는다. 등록해 둔 빈 자리 사진과 같아 보여야 비어 있음이고, 나머지는 확인 못 함이다.
"""
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

PRESENT, EMPTY, OTHER, UNKNOWN = "있음", "비어 있음", "다른 공구", "확인 못 함"

SURE = 0.5                # 이 점수부터 공구로 믿는다
WEAK = 0.2                # 이 점수부터는 뭔가 있을 수 있다고 본다. 모델도 이 값으로 돌린다
INSIDE = 0.5              # 공구의 이만큼이 자리 안에 있으면 그 자리의 공구다
TOUCH = 0.1               # 이보다 많이 걸치면 그 자리를 비었다고 하지 않는다
FRAMES = 5                # 판단에 필요한 최소 장수
AGREE = 0.8               # 이 비율 이상의 장에서 같은 결과가 나와야 한다
CHANGED = 20              # 빈 자리 사진과 밝기가 이만큼(0~255) 다르면 달라진 곳이다
SAME = 0.01               # 달라진 곳이 이 비율보다 적으면 빈 자리 사진과 같다


@dataclass
class Slot:
    name: str
    tool: str                          # 원래 있어야 할 공구
    box: tuple                         # 화면 속 영역 x0, y0, x1, y1
    empty: np.ndarray = None           # 비었을 때의 사진(영역만). 없으면 비어 있음을 판단하지 않는다


@dataclass
class Seen:
    """한 장에서 모델이 찾은 공구 하나. mask는 화면 전체가 아니라 box 안의 윤곽이다."""
    tool: str
    conf: float
    box: tuple
    mask: np.ndarray

    @classmethod
    def of(cls, tool, conf, mask):
        x, y, w, h = cv2.boundingRect(mask)
        return cls(tool, conf, (x, y, x + w, y + h), mask[y:y + h, x:x + w].copy())

    def part_in(self, box):
        """공구 가운데 box 안에 있는 비율"""
        x, y = self.box[:2]
        x0, y0, x1, y1 = max(box[0] - x, 0), max(box[1] - y, 0), max(box[2] - x, 0), max(box[3] - y, 0)
        return np.count_nonzero(self.mask[y0:y1, x0:x1]) / max(np.count_nonzero(self.mask), 1)


@dataclass
class State:
    slot: Slot
    state: str
    seen: str = ""                     # 자리에서 본 공구
    why: str = ""                      # 확인하지 못한 이유
    agree: float = 0.0                 # 같은 결과가 나온 장의 비율


def changed(crop, empty):
    """빈 자리 사진과 달라진 곳의 비율. 전체 밝기의 차이는 맞춘 뒤에 비교한다."""
    if crop.shape != empty.shape:
        return 1.0
    a, b = (cv2.GaussianBlur(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY), (7, 7), 0).astype(float) for i in (crop, empty))
    gain = np.median(b) / max(np.median(a), 1.0)
    if not 0.7 < gain < 1.4:           # 조명이 크게 바뀌었거나 다른 물건이 자리를 덮었다
        return 1.0
    return float((np.abs(a * gain - b) > CHANGED).mean())


def look(slot, bgr, seen):
    """한 장으로 본 자리의 (상태, 공구, 이유)"""
    here = [s for s in seen if s.part_in(slot.box) >= INSIDE]
    sure = {s.tool for s in here if s.conf >= SURE}
    if len(sure) > 1:
        return UNKNOWN, "", "공구가 둘 이상으로 보임"
    if sure:
        tool = sure.pop()
        return (PRESENT if tool == slot.tool else OTHER), tool, ""
    if here:
        return UNKNOWN, "", "공구 같지만 점수가 낮음"
    if any(s.part_in(slot.box) > TOUCH for s in seen):
        return UNKNOWN, "", "공구가 자리에 걸쳐 있음"
    if slot.empty is None:
        return UNKNOWN, "", "빈 자리 사진이 없음"
    x0, y0, x1, y1 = slot.box
    if changed(bgr[y0:y1, x0:x1], slot.empty) > SAME:
        return UNKNOWN, "", "무언가 있거나 가려짐"
    return EMPTY, "", ""


def judge(slots, frames, need=FRAMES):
    """frames는 같은 자세에서 찍은 (사진, [Seen])의 목록. 자리마다 State 하나를 낸다."""
    states = []
    for slot in slots:
        if len(frames) < need:
            states.append(State(slot, UNKNOWN, why=f"사진이 모자람({len(frames)}/{need})"))
            continue
        votes = Counter(look(slot, bgr, seen) for bgr, seen in frames)
        (state, tool, why), n = votes.most_common(1)[0]
        agree = n / len(frames)
        if agree < AGREE and state != UNKNOWN:
            state, tool, why = UNKNOWN, "", "장마다 결과가 다름"
        states.append(State(slot, state, tool, why, agree))
    return states


def outside(slots, frames):
    """어느 자리에도 속하지 않은 공구. 절반이 넘는 장에서 보인 것만 (공구, 마지막 위치)로 낸다."""
    count, last = Counter(), {}
    for _, seen in frames:
        stray = {s.tool: s.box for s in seen if s.conf >= SURE and all(s.part_in(slot.box) < INSIDE for slot in slots)}
        count.update(stray.keys())
        last.update(stray)
    return [(tool, last[tool]) for tool, n in sorted(count.items()) if n > len(frames) / 2]
