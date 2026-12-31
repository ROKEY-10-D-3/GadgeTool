#!/usr/bin/env python3
"""
처음 보는 공구를 몇 번 옮겨 잡아 무게중심을 찾는다. 공구 이름, 무게, 모양을 미리 몰라도 된다. 로봇이 움직인다.

  python3 -m gt_control.measure.tool_balance check --tool spanner                처음 잡을 곳만 본다. 로봇은 움직이지 않는다
  robot-run python3 -m gt_control.measure.tool_balance run --tool spanner        가운데 근처부터 잡아 본다. 옮길 때마다 Enter를 눌러야 움직인다
  robot-run python3 -m gt_control.measure.tool_balance run --webcam --tool spanner   잡을 때마다 웹캠으로 처진 쪽을 보고 그쪽으로 옮겨 잡는다
  --weight-g 290           저울로 잰 무게. 계산에는 쓰지 않고, 느껴진 무게가 맞았는지 비교만 한다
  --center 22              미리 아는 무게중심(가운데에서 화살표 쪽으로 mm). 계산에는 쓰지 않고, 끝난 뒤 비교만 한다
  --webcam                 webcam_tilt처럼 옆 웹캠으로도 기울기를 본다. 웹캠으로 끝이 바닥에 닿았으면 그곳은 계산에서 빼고,
                           토크와 웹캠(또는 저울 무게)으로 균형이 확인되면 거기서 끝낸다
  --no-ask                 등록된 공구인지 가리지 않는다(시험용)

처음 잡기 전에 등록된 공구인지 가른다(tool_known). YOLO가 답한 종류와 손목 카메라로 잰 길이, 폭이 맞는 등록 공구가 없으면
"공구 등록을 진행할까요?"를 묻고, y일 때만 잡는다. 크기가 맞는 등록 공구가 있으면 들어서 무게까지 견준다. 무게도 같으면 끝내고,
다르면 새로 등록할지 다시 묻는다. 같은 스패너라도 재질과 무게가 다르면 다른 공구로 본다.
등록하기로 했으면 끝나고 홈포즈로 돌아온 뒤 이름을 묻고(Enter = wrench_01처럼 다음 번호), 길이, 폭, 무게, 무게중심, 쥐는 힘과
기록 위치를 ~/gadgetool_data/tools/이름.json에 남긴다.
등록할 때는 처음 잡기 전에 내려다본 사진에서 구멍도 찾아(register_hole) 걸 때 쓸 값(hang)을 함께 남긴다. 구멍을 찾으면 사진(hole.png)을
보고 맞는지 묻고, 구멍 가운데에서 무게중심까지의 거리를 grip으로 남긴다. 구멍이 없으면 머리를 걸칠지(h), 갈라진 사이를 얹을지(f) 묻는다. 다음 실행부터 이 파일로 같은 공구를 알아본다. DB에는 아직 넣지 않는다.

한 곳을 잡아 들고 재는 순서는 tool_tilt와 같다. 잴 때마다 무게중심을 '잡은 곳 + 기우는 힘 / 무게'로 어림하고, 아직 잡아 보지 않은 쪽으로
20~40mm 옮긴다. 무게중심의 양쪽을 다 잡아 보았고 그 근처도 잡아 보았으면 끝낸다.
공구 끝이 바닥에 닿으면 무게가 덜 느껴지고 기우는 힘도 작아져, 한 곳만 재면 균형이 맞은 것으로 잘못 볼 수 있다. 그래서 여러 곳의
무게를 견주어, 가장 무겁게 느껴진 곳들만 계산에 쓴다.
놓치면 그 자리를 건너뛰어 너머를 잡는다. 너머가 너무 멀거나 잡을 수 없으면 앞쪽을 잡는다.
윤곽은 찍을 때마다 끝이 빠질 수 있어, 처음 본 폭의 모양에 맞춰 보고 같은 자리를 같은 숫자로 센다. 결과는 가장 길게 찾은 윤곽의 가운데가 기준이다.
결과는 docs/devlog/files/날짜-시각-balance-이름/ 에 남는다. 영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지.
"""
import argparse
import csv
import json
import os
import re
import signal
import sys
import time
from datetime import datetime
from typing import NamedTuple

import cv2
import numpy as np
from gt_vision.grasp import FACE, PLENTY, SOFT, SPARE, WIDEST, _profile, to_plane
from gt_vision.tool_outline import merge
from rclpy.logging import get_logger

from gt_control.common import grip, settings, torque_log
from gt_control.measure import register_hole
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import note, start
from gt_control.measure.tool_known import center_spot, good_id, identify, kind_of, ko, load, next_id, save_item, weight_ok
from gt_control.pick.tool_pick import WHOLE, Dropped, find, grip_options
from gt_control.common.tool_shoot import Web
from gt_control.measure.tool_tilt import LIFT, LIGHT, MIN_MOMENT, SMALL, STRAY, Point, Tilt

log = get_logger("tool_balance")

STEP = 20.0, 40.0             # 한 번에 옮기는 거리의 처음과 끝(mm)
NEAR = 8.0                    # 이만큼(mm) 안이면 같은 자리로 본다
FULL = 0.9                    # 가장 무겁게 느껴진 곳의 이 배수를 넘어야, 공구가 온전히 들린 것으로 본다. 가상 시험으로 정한 임시값
INWARD = 0.025                # Nm. 맨 끝에서 잰 모멘트가 이만큼 안쪽을 가리키면 그 너머는 보지 않아도 된다. 임시값
SLACK = 15.0                  # 정한 자리에서 이만큼(mm) 안의 폭이 고른 곳을 잡는다
HOP = 15.0                    # 놓친 곳에서 이만큼(mm)은 떨어져 잡는다
FAR = 70.0                    # 놓친 곳을 건너뛸 때도 이미 잰 곳에서 이보다(mm) 멀리 가지 않는다
CLOSE = 320.0                 # 구멍을 볼 때 카메라에서 공구 윗면까지(mm). 깊이는 28cm보다 가까우면 비어 나온다. 처음 사진(약 54cm)의 1.7배로 크게 보인다
ONE_SHOT = 190.0              # 이보다 짧은 공구는 가운데 위에서 한 장, 길면 양 끝 위에서 한 장씩 찍는다
WIDEN = 12.0                  # 가까이 찍은 사진에서 구멍을 찾을 윤곽을 이만큼(mm) 넓힌다. 깊이 윤곽은 끝이 20mm쯤 덜 잡혔다(17:53 실기)
BY = {"color": "컬러", "depth": "깊이", "color+depth": "컬러와 깊이"}
SHOTS = 3                     # 윤곽을 찾는 횟수. 합쳐서 빠진 곳을 메운다
YES = ("y", "yes", "ㅛ")
TRIES = 7                     # 놓친 것까지 합쳐 잡아 보는 횟수의 끝
LEVEL, AGREE = 3.0, 8.0       # 도. 웹캠 기울기가 LEVEL보다 작으면 수평, 두 번 잰 것이 AGREE보다 다르면 믿지 않는다. webcam_tilt의 TILTED, AGREE와 같다. 임시값
TOUCH = 3.0                   # 도. 끝이 바닥에 닿는 각보다 이만큼 덜 기울어도 닿은 것으로 본다. 웹캠 오차를 감안한 임시값


class Next(NamedTuple):
    goal: float               # 다음에 잡을 곳. 가운데에서 화살표 쪽으로 mm. 다 했으면 None
    center: float             # 지금까지 어림한 무게중심
    weight: float             # N. 온전히 들린 곳들의 평균 무게
    checked: tuple            # 무게중심의 (화살표 반대쪽, 화살표 쪽)을 잡아 보았는지


def decide(points, lost=(), walls=(), grounded=()):
    """잰 곳들(Point), 놓친 곳들(mm), 손가락이 들어가지 않는 곳들(mm)로 다음에 잡을 곳을 정한다.
    grounded: 웹캠으로 끝이 바닥에 닿은 것을 본 곳들(mm). 무게가 덜 느껴지지 않았어도 계산에서 뺀다."""
    top = max(p.weight for p in points)
    free = [p for p in points if p.weight >= FULL * top]
    free = [p for p in free if p.offset not in grounded] or free      # 다 빠지면 어림이라도 한다
    weight = float(np.mean([p.weight for p in free]))
    center = float(np.mean([p.offset + p.moment / weight * 1000 for p in free]))
    checked, goals = [], []
    for end, way in zip((min(points), max(points)), (-1, 1)):
        ok = way * (end.offset - center) >= NEAR
        if end.weight == top and way * end.moment > -INWARD:
            ok = False                                       # 맨 끝이 가장 무거웠으면 그 너머가 더 무거울 수 있다
        checked.append(ok)
        goals.append(None if ok else beyond(end.offset, way, center, lost, walls))
    order = (1, 0) if points[-1].moment >= 0 else (0, 1)     # 방금 무거웠던 쪽부터 본다
    goal = next((goals[k] for k in order if goals[k] is not None), None)
    if goal is None and all(checked) and min(abs(v - center) for v in [*(p.offset for p in points), *lost, *walls]) > NEAR:
        goal = center
    return Next(goal, center, weight, tuple(checked))


def beyond(end, way, center, lost, walls):
    """맨 끝에서 잰 곳(end)의 바깥쪽에서 다음에 잡을 곳. 더 잡을 곳이 없으면 None"""
    def far(v):
        return way * (v - end)
    goal = end + way * float(np.clip(far(center), *STEP))
    slipped = sorted((v for v in lost if far(v) > 0), key=far)
    for v in slipped:                                        # 가까운 곳부터 차례로 건너뛴다
        if abs(goal - v) < HOP:
            goal = v + way * HOP
    wall = min((far(v) for v in walls if far(v) > 0), default=np.inf)
    if far(goal) < wall and (far(goal) <= FAR or not slipped):
        return goal
    front = min([wall, *map(far, slipped)]) / 2              # 너머로 못 가면 그 앞을 잡는다
    return None if front < NEAR else end + way * front


def climb(judged, lost=(), walls=()):
    """웹캠을 쓸 때 다음에 잡을 곳. judged: 잡은 차례대로 (Point, Call).
    방향은 웹캠으로 본 내려간 쪽이다(웹캠이 토크보다 먼저다). 웹캠으로 못 보았으면 토크가 가리키는 쪽이다.
    거리는 늘 토크의 크기로 정한다: 기우는 힘(Nm) ÷ 무게(N) = 무게중심까지의 거리. 끝이 바닥에 닿았으면 토크가 작게 나오므로
    적어도 STEP[0]은 더 옮긴다. 처진 쪽이 서로 다른 두 곳이 생기면 그 사이에서 기울기(없으면 기우는 힘)가 0이 되는 곳을 잡는다.
    처진 쪽을 모르면 None(토크만으로 정한다)."""
    point, c = judged[-1]
    full = [p for p, k in judged if k.state != "grounded"]
    weight = float(np.mean([p.weight for p in full or [p for p, _ in judged]]))
    def guess(p):
        return p.offset + p.moment / weight * 1000
    if c.state == "balanced":                                # 확인된 균형이면 끝, 토크만으로 본 균형이면 토크 방식에 맡긴다
        return Next(None, guess(point), weight, (True, True)) if c.sure else None
    def side(k):
        return eye_side(k) or k.side
    low = max((p for p, k in judged if side(k) > 0), default=None, key=lambda p: p.offset)    # 무게중심이 이보다 화살표 쪽
    high = min((p for p, k in judged if side(k) < 0), default=None, key=lambda p: p.offset)   # 무게중심이 이보다 반대쪽
    if low and high and low.offset < high.offset:
        sure = {p.offset: k.state != "grounded" for p, k in judged}
        tilt = {p.offset: k.tilt for p, k in judged}
        a, b = tilt[low.offset], tilt[high.offset]
        if sure[low.offset] and sure[high.offset] and a is not None and b is not None and a < 0 < b:
            center = low.offset + (high.offset - low.offset) * a / (a - b)     # 웹캠 기울기가 0이 되는 곳
        elif sure[low.offset] and sure[high.offset] and low.moment > 0 > high.moment:
            center = low.offset + (high.offset - low.offset) * low.moment / (low.moment - high.moment)   # 기우는 힘이 0이 되는 곳
        else:
            center = (low.offset + high.offset) / 2
        center = float(np.clip(center, low.offset, high.offset))
        if high.offset - low.offset < 2 * NEAR or min(abs(center - p.offset) for p, _ in judged) < NEAR / 2:
            return Next(None, center, weight, (True, True))
        return Next(center, center, weight, (True, True))
    way = side(c)
    if way == 0:
        return None
    step = abs(point.moment) / weight * 1000                 # 방향과 상관없이 토크의 크기만 쓴다
    step = float(np.clip(step + (STEP[0] if c.state == "grounded" else 0), NEAR, STEP[1]))
    goal = point.offset + way * step
    for v in sorted((v for v in lost if way * (v - point.offset) > 0), key=lambda v: way * (v - point.offset)):
        if abs(goal - v) < HOP:                              # 놓친 곳은 건너뛴다
            goal = v + way * HOP
    wall = min((way * (v - point.offset) for v in walls if way * (v - point.offset) > 0), default=np.inf)
    if way * (goal - point.offset) >= wall:
        goal = point.offset + way * (wall - HOP)
        if way * (goal - point.offset) < NEAR:
            goal = None                                      # 더 옮겨 잡을 수 없다
    checked = (high is not None, low is not None)
    return Next(goal, guess(point), weight, checked)


NAMES = {"balanced": "균형", "grounded": "끝이 바닥에 닿음", "heavy": "한쪽이 무거움"}


class Call(NamedTuple):
    state: str                # "balanced" 균형, "grounded" 끝이 바닥에 닿음, "heavy" 한쪽이 무거움
    side: int                 # 무거운 쪽. 화살표 쪽 1, 반대쪽 -1, 모르면 0
    sure: bool                # 웹캠이나 저울 무게로도 확인했는지. 토크만으로 정했으면 거짓
    why: str                  # 그렇게 본 까닭
    tilt: float = None        # 웹캠으로 두 번 잰 기울기의 평균(도, 화살표 쪽이 올라가면 +). 못 쟀거나 둘이 다르면 None


def webcam_mean(webcam):
    """돌리기 전과 180도 돌린 뒤의 기울기가 AGREE 안에서 같으면 그 평균, 아니면 None"""
    a, b = webcam
    return (a + b) / 2 if a is not None and b is not None and abs(a - b) <= AGREE else None


def eye_side(c):
    """웹캠이 본 무거운 쪽. 화살표 쪽이 내려갔으면 1, 반대쪽이 내려갔으면 -1, 수평이거나 못 쟀으면 0"""
    return 0 if c.tilt is None or abs(c.tilt) <= LEVEL else (1 if c.tilt < 0 else -1)


def call(point, top, webcam=(None, None), weight_g=None, length=None, lift=LIFT):
    """judge의 판단에 웹캠으로 잰 기울기의 평균(tilt)을 붙인다."""
    return judge_spot(point, top, webcam, weight_g, length, lift)._replace(tilt=webcam_mean(webcam))


def judge_spot(point, top, webcam=(None, None), weight_g=None, length=None, lift=LIFT):
    """한 곳을 들어 잰 것(Point)으로, 그 자리가 균형인지, 끝이 바닥에 닿았는지, 어느 쪽이 무거운지 정한다.
    top: 지금까지 가장 무겁게 느껴진 무게(N). webcam: 돌리기 전과 180도 돌린 뒤 웹캠으로 본 기울기(도, 화살표 쪽이 올라가면 +, 못 쟀으면 None).
    length: 공구 길이(mm). 주면 웹캠 기울기로 끝이 바닥에 닿았는지 본다. lift: 든 높이(mm).
    끝이 바닥에 닿으면 토크로는 기우는 힘이 작게 나와 균형처럼 보인다. 그래서 무게가 덜 느껴지거나,
    웹캠으로 끝이 바닥에 닿을 만큼 기울었으면 균형으로 보지 않는다."""
    moment, limit = point.moment, point.limit
    torque_side = 0 if abs(moment) <= limit else (1 if moment > 0 else -1)
    notes = []
    a, b = webcam
    mean = None
    if a is not None and b is not None:
        if abs(a - b) <= AGREE:
            mean = (a + b) / 2                               # 180도 돌리면 웹캠의 일정한 오차는 부호가 바뀌어 빠진다
        else:
            notes.append(f"웹캠으로 두 번 잰 기울기가 서로 다름({a:+.1f}, {b:+.1f}도)")
    elif a is not None or b is not None:
        notes.append("웹캠으로 한 번만 잼")
    eye_side = 0 if mean is None or abs(mean) <= LEVEL else (1 if mean < 0 else -1)   # 화살표 쪽이 내려가면 화살표 쪽이 무겁다

    if mean is not None and length:
        reach = length / 2 - point.offset if mean < 0 else length / 2 + point.offset   # 잡은 곳에서 내려간 쪽 끝까지
        touch = np.degrees(np.arcsin(min(1.0, lift / max(reach, 1e-6))))
        if abs(mean) >= touch - TOUCH:
            return Call("grounded", eye_side, True, "; ".join([f"웹캠: {abs(mean):.0f}도 기울어 끝이 바닥에 닿았음(닿는 각 {touch:.0f}도)", *notes]))
    felt = point.weight / 9.80665e-3
    if point.weight < FULL * top:
        return Call("grounded", torque_side, bool(weight_g), "; ".join([f"느껴진 무게 {felt:.0f}g가 가장 무거웠던 곳의 {point.weight / top:.0%}", *notes]))
    if weight_g and felt < LIGHT * weight_g:
        return Call("grounded", torque_side, True, "; ".join([f"느껴진 무게 {felt:.0f}g가 저울 {weight_g:g}g의 {felt / weight_g:.0%}", *notes]))

    if mean is not None and abs(mean) <= LEVEL:              # 웹캠으로 수평이면 성공으로 본다. 토크 기준은 balance_log.csv를 모아 정한다
        other = "" if not torque_side else f", 토크는 {'화살표' if torque_side > 0 else '반대'} 쪽이 무겁다고 봄"
        return Call("balanced", 0, True, "; ".join([f"웹캠 {mean:+.1f}도로 수평, 기우는 힘 {moment:+.3f}Nm{other}", *notes]))
    if torque_side:
        if eye_side and eye_side != torque_side:
            return Call("heavy", torque_side, False, "; ".join([f"토크와 웹캠({mean:+.1f}도)이 가리키는 쪽이 다름", *notes]))
        return Call("heavy", torque_side, mean is not None, "; ".join([f"기우는 힘 {moment:+.3f}Nm", *notes]))
    if eye_side:
        return Call("heavy", eye_side, False, "; ".join([f"기우는 힘은 오차보다 작지만 웹캠으로 {mean:+.1f}도 기움", *notes]))
    if mean is not None:
        return Call("balanced", 0, True, "; ".join([f"기우는 힘 {moment:+.3f}Nm, 웹캠 {mean:+.1f}도", *notes]))
    if weight_g:
        return Call("balanced", 0, True, "; ".join([f"기우는 힘 {moment:+.3f}Nm, 느껴진 무게 {felt:.0f}g(저울 {weight_g:g}g)", *notes]))
    return Call("balanced", 0, False, "; ".join([f"기우는 힘 {moment:+.3f}Nm. 웹캠도 저울 무게도 없어 끝이 바닥에 닿았는지는 확인하지 못함", *notes]))


def slide(profile, first):
    """폭의 모양 profile(가로 위치, 폭)이 처음 본 first보다 얼마나 밀려 있는지(mm). 끝이 빠져 있어도 남은 모양으로 맞춘다."""
    x = np.arange(first[0][0] - 45, first[0][-1] + 45, 1.0)
    want = np.interp(x, *first, left=0, right=0)
    moves = np.arange(-40, 40.5, 0.5)
    cost = [np.minimum(np.abs(np.interp(x - m, *profile, left=0, right=0) - want), 8.0).mean() + 0.002 * abs(m) for m in moves]
    return float(moves[np.argmin(cost)])


class Balance(Tilt):
    """공구 하나를 옮겨 잡으며 잰다. 한 곳을 재는 순서는 Tilt와 같다."""
    side_eye = None           # 웹캠을 쓰면 webcam_tilt의 Side가 채운다
    capture_later = True      # 웹캠 화면은 판단까지 적어서 남긴다(Side.save_captures)
    axis = middle = goal = verdict = next = first = None
    dropped = False           # 방금 놓쳤다. begin이 되돌린다
    now_doing = ""            # 화면에 보여 주는 지금 하는 일
    wide_side = 1             # 화살표 쪽이 넓으면 1, 반대쪽이 넓으면 -1
    moved_by = 0.0            # 지금 본 윤곽의 가운데가, 처음 본 윤곽의 가운데에서 화살표 쪽으로 떨어진 거리(mm)
    named_seen = ()           # 마지막으로 찾을 때 YOLO가 답한 [(윤곽, 이름, {이름: 확신도})]
    hole_shot = None          # 처음 잡기 전에 내려다본 사진(컬러, 깊이, 카메라 자세, 찾은 공구). 등록할 때 구멍을 찾는다
    last_shot = None          # 마지막으로 찍은 (깊이, 관절각)
    said_known = None         # 등록된 무게중심부터 잡는다고 알린 자리(mm). 다시 찾을 때마다 같은 말을 하지 않게
    shape = (720, 1280)
    watch_path = False        # 가는 길을 지켜보다 멈추는 것(scene_scan)을 끈다. 너무 예민했다. 2026-12-29 사용자 결정: 깨끗한 작업장에서 돌린다

    def begin(self):
        self.moments, self.lost, self.fell, self.barred, self.heads, self.sizes = [], [], [], [], [], []
        self.dropped = False
        self.calls, self.grounded, self.settled = {}, [], None
        self.match, self.end_now = None, False               # 등록된 공구인지(tool_known.Match). 무게로 확인하면 지운다
        self.registering, self.kind, self.kind_conf, self.ended_ok = False, "", 0.0, False
        return super().begin()

    def spot(self, f, axis):
        a = np.radians(axis)
        return float(np.subtract(f.grasp.point, f.middle) @ [np.cos(a), np.sin(a)])

    def look(self, text):
        shot = super().look(text)
        self.shape = shot[0].shape
        self.last_shot = shot[1], shot[2]
        if self.eyes:                                        # 찍을 때마다 다른 곳이 빠지므로 여러 번 찾아 합친다
            lines, named = list(self.outlines), self.eyes.named()
            for _ in range(SHOTS - 1):
                lines += self.eyes.outlines(time.time(), self.show)
                named += self.eyes.named()
            self.named_seen = named
            masks = [cv2.fillPoly(np.zeros(shot[1].shape, np.uint8), [np.int32(v)], 1) for v in lines]
            self.outlines = [v for _, v in merge(masks, [1.0] * len(masks))]
        return shot

    def widths(self, f, q):
        """윤곽의 (화살표 쪽 위치, 폭). 위치는 그 윤곽의 가운데에서 잰다."""
        flat = to_plane(f.outline, self.K, self.camera(q), f.floor + f.top)
        return _profile(flat, np.array(f.middle), f.grasp.handle_deg)[:2]

    def find(self, dep, q):
        """처음에는 가운데 근처의 넓게 닿는 곳. 그 뒤로는 goal 가까이의 넓게 닿는 곳. 처음의 화살표 쪽과 가운데를 끝까지 기준으로 쓴다."""
        def look(at=None, within=None):
            return find(dep, self.K, self.camera(q), self.table, q, self.roi, self.outlines, at=at, within=within)
        if self.axis is None:
            f = look()
            spot = self.known_spot(f, q)
            if spot is not None:
                try:
                    found = look((spot, f.grasp.handle_deg), (spot - 3, spot + 3))
                    x, wide = self.widths(f, q)
                    self.wide_side = 1 if (x * wide).sum() >= 0 else -1
                    return found
                except Stop as e:
                    log.info(f"등록된 무게중심 {spot:+.0f}mm는 잡을 수 없어 가운데 근처부터 잡습니다: {e}")
            return self.start_spot(f, look, q)
        whole = look((0.0, self.axis), (-1000.0, 1000.0))
        x, wide = self.widths(whole, q)
        self.moved_by = m = slide((x, wide), self.first)
        goal = self.goal or 0.0
        slack = NEAR if not self.moments or self.next and goal == self.next.center else SLACK
        low, high = goal - slack, goal + slack
        for v in [*self.fell, *(p.offset for p in self.moments)]:   # 놓쳤거나 이미 잰 곳으로 되돌아가지 않는다
            if v < goal:
                low = max(low, min(goal, v + NEAR))
            else:
                high = min(high, max(goal, v - NEAR))
        spot = self.even_spot((x + m, wide), goal, low, high)
        f = look((spot - m, self.axis), (max(low, spot - 3) - m - 0.5, min(high, spot + 3) - m + 0.5))
        a = np.radians(f.grasp.handle_deg)
        return f._replace(middle=tuple(np.array(f.middle) - m * np.array([np.cos(a), np.sin(a)])))

    def even_spot(self, profile, goal, low, high):
        """low~high에서 폭이 고르면서 goal에 가까운 곳(mm). 없으면 goal.
        폭이 바뀌는 턱을 물면 들 때 가는 쪽으로 밀려난다. 2026-12-28에 +9, 0mm에서 폭이 3.7, 7.0mm 줄며 놓쳤다."""
        x, wide = profile
        spots = np.arange(max(low, x[0] + FACE / 2), min(high, x[-1] - FACE / 2) + 1e-6, 1.0)
        on = [wide[np.abs(x - v) <= FACE / 2] for v in spots]
        cost = [max(np.ptp(w), SOFT) + 0.05 * abs(v - goal) if w.max() + 2 * SPARE <= WIDEST else np.inf for v, w in zip(spots, on)]
        return float(spots[np.argmin(cost)]) if len(cost) and min(cost) < np.inf else goal

    def known_spot(self, f, q):
        """등록된 공구로 보이면 처음 잡을 곳으로 등록된 무게중심(가운데에서 화살표 쪽 mm). 아니면 None.
        여기서는 묻지 않고 크기와 YOLO 이름만 본다. 등록 여부를 알리고 묻는 것은 처음 잡을 때 recognize가 한다."""
        if not getattr(self.options, "ask", False) or not self.named_seen:
            return None
        items, _ = load()
        if not items:
            return None
        width = float(np.max(self.widths(f, q)[1]))
        m = identify(kind_of(f.outline, self.named_seen, self.shape), f.grasp.length, width, items)
        if m.state != "known":
            return None
        spot = center_spot(m.item, f.grasp.head)
        if spot is None:
            log.info(f"{m.item['id']}로 보이지만 머리 쪽을 알 수 없어 등록된 무게중심을 쓰지 않고 가운데 근처부터 잡습니다.")
        elif spot != self.said_known:
            log.info(f"{m.item['id']}로 보여 등록된 무게중심(가운데에서 머리 쪽 {spot:+.0f}mm)부터 잡습니다.")
            self.said_known = spot
        return spot

    def start_spot(self, f, look, q):
        """처음 잡을 곳. 가운데에서 넓은 쪽으로 HOP 안의 폭이 고른 곳이다. f: 넓게 닿는 곳. 거기를 못 잡으면 f를 잡는다."""
        x, wide = profile = self.widths(f, q)
        self.wide_side = 1 if (x * wide).sum() >= 0 else -1      # 넓은 쪽이 대체로 무겁다. 재고 나면 센서 값을 따른다
        c = self.even_spot(profile, 0.0, *sorted((0.0, self.wide_side * HOP)))
        try:
            return look((c, f.grasp.handle_deg), (c - 3, c + 3))
        except Stop:
            return f

    def next_blind(self):
        """아직 한 번도 못 쟀을 때 다음에 잡을 곳(mm). 넓은 쪽으로 HOP씩 옮기고, 더 갈 수 없으면 반대쪽으로 옮긴다. 다 해 봤으면 None"""
        tried = [at for at, _ in self.lost]
        for way in (self.wide_side, -self.wide_side):
            goal = max([way * v for v in tried], default=0.0) + HOP
            wall = min([way * v for v in self.barred if way * v > 0], default=np.inf)
            end = max(way * self.first[0][0], way * self.first[0][-1]) - FACE / 2 if self.first else np.inf
            if goal < min(wall, end) and goal <= FAR:
                return way * goal
        return None

    def check_held(self):
        """놓치면 무엇을 하다 놓쳤는지 log.txt에도 남긴다. 완전히 빠지지 않아 멈출 때는 폭이 얼마나 변했는지 다른 곳에 남지 않는다."""
        try:
            super().check_held()
        except Dropped as e:
            log.info(f"{e} 하던 일: {self.now_doing}")
            note(f"{e} 하던 일: {self.now_doing}")
            raise

    def watch(self, go, left, limit, text):
        self.now_doing = text
        return super().watch(go, left, limit, text)

    def show(self, text, marks=(), draw=None):
        self.now_doing = text
        return super().show(text, marks, draw)

    def write_row(self, p, c, win):
        """잡을 때마다 한 줄씩 docs/devlog/files/balance_log.csv에 쌓는다. 웹캠으로 수평일 때의 토크 값을 모아 토크만으로 쓸 기준을 정한다."""
        o, (a, b) = self.options, self.webcam_angles()
        mean = (a + b) / 2 if a is not None and b is not None else None
        row = dict(time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g,
                   force=self.force, clear=self.clear, grip_mm=round(p.offset, 1), moment_Nm=round(p.moment, 4), limit_Nm=round(p.limit, 4),
                   felt_g=round(p.weight / 9.80665e-3, 1), webcam_before=a, webcam_after=b, webcam_mean=mean, webcam=bool(self.side_eye),
                   state=c.state, side=c.side, sure=c.sure, success=win, why=c.why)
        file = torque_log.OUT / "balance_log.csv"
        try:
            new = not file.exists()
            with open(file, "a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow({k: "" if v is None else v for k, v in row.items()})
        except OSError as e:
            log.warning(f"balance_log.csv에 쓰지 못했습니다: {e}")

    def called(self, at):
        c = self.calls.get(at)
        if c is None:
            return "-"
        side = "" if c.side == 0 else (", 화살표 쪽" if c.side > 0 else ", 반대쪽")
        return f"{NAMES[c.state]}{side}{'' if c.sure else ' (확인 안 됨)'}"

    def lifted(self):
        """잴 때 잡은 곳이 바닥에서 든 높이(mm). 웹캠으로 끝이 바닥에 닿았는지 볼 때 쓴다"""
        return LIFT

    def webcam_angles(self):
        """돌리기 전과 180도 돌린 뒤 웹캠으로 본 기울기(도). 웹캠을 쓰지 않으면 (None, None)"""
        return None, None

    def aim_near(self, dep, q):
        """정한 자리에 손가락이 못 들어가면 덜 옮긴 자리로 바꾼다. 공구는 보이는데 그 자리만 안 될 때(머리가 너무 넓을 때 등)만 바꾼다."""
        while True:
            try:
                return super().aim(dep, q)
            except Stop as e:
                self.path = None
                if self.goal is None or "지나갈 자리" in str(e):
                    raise                                    # 둘레의 물건은 치우면 되고, 윤곽이 덜 잡혀 그렇게 보였으면 다시 찍으면 된다
                bad, self.goal = self.goal, self.moments[-1].offset if self.moments else self.lost[-1][0]
                try:
                    self.find(dep, q)
                except Stop:
                    self.goal = bad
                    raise e
                log.info(f"{bad:+.0f}mm는 잡을 수 없습니다: {e}")
                self.barred.append(bad)
                if self.moments:
                    self.next = decide(self.moments, self.fell, self.barred)
                self.goal = self.next.goal if self.moments else self.next_blind()
                if self.goal is None or min(abs(self.goal - v) for v in self.barred) < 1:
                    self.done, self.goal = True, None
                    raise Stop("더 잡아 볼 수 있는 자리가 없습니다. Enter를 누르면 지금까지 잰 것으로 끝냅니다")

    def aim(self, dep, q):
        self.aim_near(dep, q)
        f = self.found
        if self.axis is not None:
            far = np.linalg.norm(np.subtract(f.middle, self.middle))
            turned = abs((f.grasp.handle_deg - self.axis + 180) % 360 - 180)
            if (far > STRAY[0] or turned > STRAY[1]) and self.dropped and turned < 80:
                log.info(f"놓친 뒤라 공구가 옮겨진 것({far:.0f}mm, {turned:.0f}도)을 그대로 받아들입니다. 화살표 쪽은 앞과 같게 봅니다.")
            elif far > STRAY[0] or turned > STRAY[1]:
                self.path = None
                raise Stop(f"공구가 앞에 잡은 뒤로 많이 옮겨졌습니다({far:.0f}mm, {turned:.0f}도). 있던 자리와 방향으로 되돌리거나, 끝내고 처음부터 하세요.")
        log.info(f"{len(self.moments) + len(self.lost) + 1}번째 잡기: 가운데에서 화살표 쪽으로 {self.offset():+.0f}mm")
        if f.grasp.area < PLENTY:
            log.warning(f"손끝이 닿는 넓이가 {f.grasp.area:.0f}mm2로 좁게 계산돼 미끄러질 수 있습니다({PLENTY:.0f} 이상을 권합니다).")

    def once(self):
        g = self.found.grasp
        if self.first is None:
            self.first = self.widths(self.found, self.watching)
            dep, q = self.last_shot or (None, self.watching)
            self.hole_shot = dict(bgr=getattr(self, "bgr", None), dep=dep, T=self.camera(q), found=self.found)
            if not self.recognize():
                self.done = True
                return False, "등록하지 않기로 해 잡지 않음"
            if self.registering:
                self.hole_shot["close"] = self.close_shots()
                self.hole_shot["holes"] = self.close_holes()        # 잡기 전에 구멍부터 찾아 알린다
        self.axis, self.middle, self.verdict, at = g.handle_deg, self.found.middle, None, self.offset()
        self.dropped = False
        self.heads.append(g.head)
        self.sizes.append((g.length, self.moved_by))
        _, why = super().once()
        v = self.verdict
        if v is None or v.why not in ("", SMALL):
            self.lost.append((at, v.why if v else why))
            if v is None:
                self.fell.append(at)
                self.dropped = True                          # 놓친 공구는 떨어지며 옮겨진다. 다음에 다시 찾을 때 그 자리를 받아들인다(2026-12-29 17:28 실기)
            if not self.moments:
                self.goal = self.next_blind()
                self.done = self.goal is None
                log.info("놓치지 않고 잡을 곳을 찾지 못했습니다." if self.done else f"다음에는 {self.goal:+.0f}mm를 잡습니다.")
                return False, why
        else:
            self.moments.append(Point(at, v.moment, v.limit, v.weight))
            o, top = self.options, max(p.weight for p in self.moments)
            c = call(self.moments[-1], top, self.webcam_angles(), o.weight_g, self.found.grasp.length, self.lifted())
            self.calls[at] = c
            log.info(f"판단: {NAMES[c.state]}{'' if c.side == 0 else (', 화살표 쪽' if c.side > 0 else ', 화살표 반대쪽')}"
                     f"{'' if c.sure else ' (확인 안 됨)'}. {c.why}")
            if c.state == "grounded" and c.why.startswith("웹캠"):
                self.grounded.append(at)
            win = bool(self.side_eye) and c.state == "balanced" and c.sure
            self.write_row(self.moments[-1], c, win)
            if hasattr(self, "save_captures"):
                self.save_captures([f"판단: {self.called(at)}", "성공: 웹캠으로 수평" if win else f"까닭: {c.why}"])
            if self.match is not None and self.match.state == "known" and c.state != "grounded":
                self.check_weight(top / 9.80665e-3, c.state == "balanced")
        n = None
        if self.side_eye and self.moments:
            n = climb([(p, self.calls[p.offset]) for p in self.moments], self.fell, self.barred)
            if n is not None and n.goal is None and n.checked == (True, True):
                self.settled = at
                log.info(f"{at:+.0f}mm까지 잡아 보고 무게중심을 찾았습니다." if self.calls[at].state != "balanced" else f"성공: {at:+.0f}mm에서 웹캠으로 수평이 확인되어 끝냅니다.")
        if n is None:
            n = decide(self.moments, self.fell, self.barred, self.grounded)
        self.next = n
        self.goal, self.done = n.goal, n.goal is None
        if self.end_now:
            self.goal, self.done = None, True
        log.info(f"지금까지 어림한 무게중심: 가운데에서 화살표 쪽으로 {n.center:+.0f}mm, 느껴진 무게 {n.weight / 9.80665e-3:.0f}g. "
                 + ("끝났습니다." if self.done else f"다음에는 {n.goal:+.0f}mm를 잡습니다."))
        ok = v is not None and v.why in ("", SMALL)
        return ok, f"가운데에서 {at:+.0f}mm, 모멘트 {v.moment:+.3f}Nm" if ok else why

    def recognize(self):
        """처음 잡기 전에 등록된 공구인지 가른다. 등록되지 않았으면 등록을 진행할지 묻는다. 계속하면 True"""
        if not getattr(self.options, "ask", False):             # parse가 늘 채운다. 시험의 가짜는 묻지 않는다
            return True
        items, bad = load()
        for name, why in bad:
            log.warning(f"등록된 공구 파일 {name}을 읽지 못해 빼고 봅니다: {why}")
        score = kind_of(self.found.outline, self.named_seen, self.shape) if self.named_seen else {}
        self.match = m = identify(score, self.found.grasp.length, float(np.max(self.first[1])), items)
        self.kind, self.kind_conf = m.kind, m.conf
        log.info(f"공구 판단: {m.why}")
        if m.state == "known":
            return True
        if self.ask("  등록되지 않은 공구입니다. 공구 등록을 진행할까요? (y = 진행, Enter = 끝내기): ", "공구 등록을 진행할까요?") in YES:
            log.info("공구 등록을 진행합니다. 옮겨 잡으며 무게중심을 찾습니다.")
            self.registering = True
            return True
        log.info("등록하지 않기로 해 공구를 잡지 않고 끝냅니다.")
        return False

    def check_weight(self, felt, level):
        """크기가 같은 등록 공구와 무게를 견준다. 같으면 무게중심 찾기를 끝내고, 다르면 새로 등록할지 묻는다. 공구를 내려놓은 뒤에 부른다.
        felt: 지금까지 가장 무겁게 느낀 무게(g). 기울어 끝이 바닥에 닿으면 덜 느껴지므로, 가벼울 때는 수평(level)일 때만 다르다고 본다.
        가상 시험에서 무게중심에서 30mm 떨어져 잡았을 때 290g 공구가 256g으로 느껴졌다."""
        item = self.match.item
        same = weight_ok(item, felt)
        if same is False and not level and felt < float(item["weight_g"]):
            log.info(f"느낀 무게 {felt:.0f}g가 {item['id']}의 등록 무게 {float(item['weight_g']):.0f}g보다 가볍지만, 기울어 끝이 바닥에 닿았을 수 있어 "
                     "다음 곳에서 다시 견줍니다.")
            return
        m, self.match = self.match, None
        if same is None:
            log.info(f"{item['id']}에 등록된 무게가 없어 크기로만 같은 공구로 봅니다. 무게중심 찾기를 끝냅니다.")
            self.end_now = True
        elif same:
            log.info(f"등록된 {ko(m.kind)} {item['id']}입니다(느낀 무게 {felt:.0f}g, 등록 {float(item['weight_g']):.0f}g). 무게중심 찾기를 끝냅니다.")
            self.end_now = True
        else:
            log.info(f"모양은 {item['id']}와 같지만 무게가 다릅니다(느낀 무게 {felt:.0f}g, 등록 {float(item['weight_g']):.0f}g).")
            if self.ask("  다른 공구로 보입니다. 새로 등록할까요? (y = 진행, Enter = 끝내기): ", "새로 등록할까요?") in YES:
                log.info("공구 등록을 진행합니다. 옮겨 잡으며 무게중심을 찾습니다.")
                self.registering = True
            else:
                log.info("등록하지 않기로 해 끝냅니다.")
                self.end_now = True

    def run(self, _=None):
        begun = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            super().run(TRIES)
            self.ended_ok = True                             # 멈추거나 Ctrl+C로 끝났으면 등록을 묻지 않는다
        finally:                                             # 중간에 멈춰도 잰 것은 남긴다
            if getattr(self, "match", None) is not None and self.match.state == "known" and self.moments:
                log.info(f"{self.match.item['id']}와 무게로 같은 공구인지 끝내 확인하지 못했습니다.")
            if getattr(self, "moments", None):
                self.finish(begun)
            elif getattr(self, "lost", None):
                log.info("한 번도 재지 못해 무게중심을 어림하지 못했습니다.")

    def finish(self, begun):
        o, base = self.options, max(self.sizes)[1]            # 가장 길게 찾은 윤곽의 가운데를 0으로 고쳐 적는다
        moments = [p._replace(offset=p.offset - base) for p in self.moments]
        n = decide(moments, [v - base for v in self.fell], [v - base for v in self.barred], [v - base for v in self.grounded])
        if self.side_eye:                                    # 웹캠으로 찾아갔으면 그 어림값을 쓴다
            n = climb([(m, self.calls[p.offset]) for m, p in zip(moments, self.moments)],
                      [v - base for v in self.fell], [v - base for v in self.barred]) or n
        lost = [f"{at - base:+.0f} mm: {why}" for at, why in self.lost]
        side = "머리" if all(self.heads) else "화살표"
        grams, error = n.weight / 9.80665e-3, MIN_MOMENT / n.weight * 1000
        where = f"가운데에서 {side} {'쪽' if n.center >= 0 else '반대쪽'}으로 {abs(n.center):.0f} mm (오차 약 ±{error:.0f} mm)"
        settled = getattr(self, "settled", None)
        sure = settled is not None or (n.goal is None and all(n.checked))
        said = []
        if settled is not None:
            said.append(f"{settled - base:+.0f} mm에서 균형이 확인되어 끝냈습니다: {self.calls[settled].why}")
        if not sure:
            missing = [name for name, ok in zip((f"{side} 반대쪽", f"{side} 쪽"), n.checked) if not ok]
            said.append(f"확인이 끝나지 않은 어림값입니다. 잡아 보지 못한 곳: {', '.join(missing) or '무게중심 근처'}.")
        if o.weight_g:
            said.append(f"느껴진 무게 {grams:.0f} g, 저울 {o.weight_g:g} g. 차이 {grams - o.weight_g:+.0f} g")
        if o.center is not None:
            said.append(f"미리 아는 무게중심 {o.center:+.0f} mm. 차이 {n.center - o.center:+.0f} mm")
        name = f"balance-{o.tool or 'tool'}"
        folder = torque_log.OUT / f"{begun.replace(':', '').replace(' ', '-')}-{name}"
        folder.mkdir()
        meta = dict(name=name, time=begun, commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g, known_mm=o.center, note=o.note,
                    force=self.force, clear=self.clear, head=side == "머리", center_mm=n.center, error_mm=error, felt_g=grams, sure=sure,
                    points=[p._asdict() for p in moments], lost=lost, barred=[v - base for v in self.barred], lengths=self.sizes, said=said)
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        top = max(p.weight for p in moments)
        lines = [f"# 옮겨 잡아 무게중심 찾기: {name}", "", f"- 시각: {begun}", f"- 확인 방법: **실기**. {'관절 토크와 옆 웹캠을 함께 썼다' if self.side_eye else '관절 토크만 썼다'}.",
                 f"- 커밋: {meta['commit']}", f"- 공구: {o.tool or '적지 않음'}, 쥐는 힘 {self.force:g} N, 바닥 여유 {self.clear:g} mm",
                 f"- 메모: {o.note or '-'}", "", "## 결과", "", f"- **무게중심{'' if sure else ' 어림값'}: {where}**",
                 f"- 느껴진 무게: {grams:.0f} g", *(f"- {s}" for s in said), "",
                 f"가운데에서 {side} 쪽이 +다. 잡은 차례대로 적었고, 자세한 기록은 바로 뒤 시각의 `tilt` 폴더에 있다.", "",
                 "| 잡은 곳 (mm) | 모멘트 (Nm) | 느껴진 무게 (g) | 계산에 썼는지 | 판단 |", "|---|---|---|---|---|",
                 *(f"| {p.offset:+.0f} | {p.moment:+.3f} | {p.weight / 9.80665e-3:.0f} | "
                   f"{'아니오 (웹캠으로 끝이 바닥에 닿음)' if q.offset in self.grounded else '예' if p.weight >= FULL * top else '아니오 (끝이 바닥에 닿은 듯)'} | "
                   f"{self.called(q.offset)} |" for p, q in zip(moments, self.moments)),
                 *(f"\n재지 못한 곳 {s}" for s in lost)]
        (folder / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for s in said:
            log.info(s)
        log.info(f"무게중심{'' if sure else ' 어림값'}: {where}. 저장: {folder}")
        if self.registering and getattr(self, "ended_ok", False):
            self.register(dict(center_mm=n.center, error_mm=error, weight_g=grams, sure=sure, head=side == "머리",
                               length_mm=max(self.sizes)[0], record=folder, holes=self.holes(base, folder)))

    def holes(self, base, folder):
        """처음 잡기 전 사진에서 찾은 구멍들 [(Hole, 가운데에서 화살표 쪽 mm)]. 위치는 finish처럼 base를 뺀다. 그린 사진을 folder에 남긴다.
        가까이 찍은 사진(close_shots)이 있으면 그것에서 먼저 찾고, 컬러로 찾은 것은 깊이로도 책상이 보이는지 확인한다."""
        shot = self.hole_shot
        if not shot:
            return []
        f = shot["found"]
        got, drawn = shot.get("holes") or ([], [])
        for name, img in drawn:
            cv2.imwrite(str(folder / name), img)
        if not got and not shot.get("close"):                 # 가까이 찍지 못했을 때만 처음 사진에서 찾는다(턱 끝 반짝임을 구멍으로 잡았다)
            try:
                got = register_hole.find_holes(shot["bgr"], shot["dep"], f.outline, self.K, shot["T"], self.table, f.floor + f.top)
            except (cv2.error, ValueError) as e:
                log.warning(f"구멍을 찾다 멈췄습니다: {e}")
                return []
            if shot["bgr"] is not None:
                cv2.imwrite(str(folder / "hole.png"), register_hole.draw(shot["bgr"], got, f.outline))
        out = [(h, register_hole.along((h.x, h.y), f.middle, f.grasp.handle_deg) - base) for h in got]
        for h, at in out:
            log.info(f"구멍: 폭 {h.width:.1f} x {h.length:.1f}mm, 가운데에서 화살표 쪽 {at:+.0f}mm ({BY.get(h.by, h.by)}로 찾음)")
        if not out:
            log.info("가까이 찍은 사진에서 구멍을 찾지 못했습니다." if shot.get("close") else "처음 내려다본 사진에서 구멍을 찾지 못했습니다.")
        return out

    def close_holes(self):
        """가까이 찍은 사진들에서 구멍을 찾는다. 컬러로 찾고 깊이로 확인한다. ([Hole 넓은 차례], [(파일 이름, 그린 사진)])"""
        shot = self.hole_shot
        f, got, drawn = shot["found"], [], []
        top = f.floor + f.top
        for i, c in enumerate(shot.get("close") or []):
            try:
                line = self.close_outline(f, shot["T"], c["T"])
                tight = self.close_outline(f, shot["T"], c["T"], 0.0)
                floor = register_hole.ring_floor(c["dep"], line, self.K, c["T"], top)
                floor = f.floor if floor is None else floor
                found = register_hole.find_holes(c["bgr"], c["dep"], line, self.K, c["T"], floor, top, register_hole.CLOSE_DESK)
                checked = register_hole.through_depth(found, c["dep"], self.K, c["T"], floor, top)
            except (cv2.error, ValueError) as e:
                log.warning(f"가까이 찍은 사진에서 구멍을 찾다 멈췄습니다: {e}")
                continue
            log.info(f"구멍 보기 {i + 1}: 깊이로 본 바닥 {floor - f.floor:+.1f}mm(처음 사진 대비), 공구 윗면 {top - floor:.0f}mm 위, 컬러로 찾은 곳 {len(found)}곳")
            for h, (k, rise) in zip(found, checked):
                said = "깊이 없음" if rise is None else f"깊이로 본 높이 {rise:+.1f}mm"
                log.info(f"  폭 {h.width:.1f} x {h.length:.1f}mm, {said} → {'구멍' if k else '공구 면이라 뺌'}")
            kept = [k for k, _ in checked if k]
            img = register_hole.draw(c["bgr"], kept, tight)
            drawn.append((f"hole_close{i + 1}.png", img))
            if kept and not got:
                drawn.append(("hole.png", img))
            got += [h for h in kept if all(np.hypot(h.x - o.x, h.y - o.y) > 5 for o in got)]   # 두 장에 같은 구멍이 찍힐 수 있다
        got = sorted(got, key=lambda h: -h.area)
        log.info(f"가까이 찍은 사진에서 구멍 {len(got)}곳을 찾았습니다." + (" 등록할 때 사진을 보고 맞는지 묻습니다." if got else ""))
        return got, drawn

    def close_outline(self, f, far, near, widen=WIDEN):
        """처음 사진(카메라 far)의 공구 윤곽을 WIDEN만큼 넓혀, 가까이 찍은 사진(카메라 near)의 픽셀로 옮긴다."""
        flat = to_plane(f.outline, self.K, far, f.floor + f.top)
        lo = flat.min(0) - WIDEN - 5
        grid = cv2.fillPoly(np.zeros(np.int32(np.ceil(flat.max(0) - lo + WIDEN + 5))[::-1] + 1, np.uint8), [np.int32(np.round(flat - lo))], 1)
        if widen > 0:
            grid = cv2.dilate(grid, register_hole._disk(widen))
        line = max(cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0] + lo
        return self.project(near, np.c_[line, np.full(len(line), f.floor + f.top)])

    def close_shots(self):
        """구멍을 찾으려고, 잡기 전에 손목 카메라를 공구 위 CLOSE까지 내려 한두 장 더 찍고 처음 자리로 돌아온다.
        처음 사진은 약 54cm에서 찍어 1mm가 1.8픽셀뿐이라 몽키 손잡이 끝 고리(구멍 10mm, 둘레 쇠 3~4mm)를 못 찾았다(2026-12-29 실기).
        팔은 공중에서만 움직이고, 갈 길에 여유가 없으면 찍지 않는다. [dict(bgr, dep, T)]"""
        from gt_control.common.scene_scan import solve
        from gt_control.common.space import between
        f, start = self.found, self.robot.posj()
        T0 = self.camera(start)
        flat = to_plane(f.outline, self.K, T0, f.floor + f.top)
        a = np.radians(f.grasp.handle_deg)
        u = np.array([np.cos(a), np.sin(a)])
        s = (flat - f.middle) @ u
        spots = [np.array(f.middle, float)] if s.max() - s.min() < ONE_SHOT else [f.middle + u * (s.max() - 30), f.middle + u * (s.min() + 30)]
        shots, here = [], start
        keep = os.path.join(settings.DATA_DIR, time.strftime("holes_%m%d_%H%M%S"))   # 나중에 다시 맞춰 보려고 원본을 남긴다
        try:
            for i, xy in enumerate(spots):
                C = T0.copy()
                C[:3, 3] = np.r_[xy, f.floor + f.top] - C[:3, 2] * CLOSE
                q = solve(C, self.X, here)
                if q is None:
                    log.info(f"구멍 보기 {i + 1}: 카메라를 그 자리로 옮길 수 없어 건너뜁니다.")
                    continue
                if not self.space.clear(between(here, q), seen_only=True):
                    log.info(f"구멍 보기 {i + 1}: 갈 길에 여유가 없어 건너뜁니다.")
                    continue
                self.travel(np.array([here, q]), f"이동: 구멍을 가까이 보러 ({i + 1}/{len(spots)})")
                here = self.robot.posj()
                bgr, dep, q = self.look(f"구멍 보기 ({i + 1}/{len(spots)})")   # 처음 사진은 hole_shot에 남겨 두었고, 다음 잡기 전에 다시 찍는다
                shots.append(dict(bgr=bgr, dep=dep, T=self.camera(q)))
                os.makedirs(keep, exist_ok=True)
                cv2.imwrite(os.path.join(keep, f"close{i + 1}.png"), bgr)
                cv2.imwrite(os.path.join(keep, f"close{i + 1}_depth.png"), dep)
                np.save(os.path.join(keep, f"close{i + 1}_T.npy"), self.camera(q))
        finally:
            if np.abs(self.robot.posj() - start).max() > 0.05:
                self.travel(np.array([self.robot.posj(), start]), "이동: 내려다보던 자리로 돌아가기")
        log.info(f"구멍을 찾으려고 가까이서 {len(shots)}장 찍었습니다." + (f" 원본: {keep}" if shots else ""))
        return shots

    def hang(self, got, from_head):
        """걸 때 쓸 값(register_hole.hang_entry). 구멍을 찾았으면 맞는지 묻고, 없으면 거는 방법을 묻는다"""
        thick = self.hole_shot["found"].top if self.hole_shot else None
        holes = got.get("holes") or []
        if holes:
            hole, at = holes[0]                               # 가장 넓은 구멍에 건다(렌치도 큰 쪽 고리에 건다)
            grip = abs(got["center_mm"] - at)
            answer = self.ask(f"  구멍을 찾았습니다: 폭 {hole.width:.0f}mm, 무게중심에서 {grip:.0f}mm. 사진: {got['record'] / 'hole.png'}. "
                              "맞나요? (Enter = 맞음, n = 구멍 없음): ", "구멍이 맞나요?")
            if answer not in ("n", "ㅜ"):
                return register_hole.hang_entry("hole", got["center_mm"], hole, at, thick=thick, confirmed=True)
            log.info("구멍이 없는 공구로 남깁니다.")
        answer = self.ask("  구멍이 없는 공구입니다. 어떻게 걸까요? (h = 머리를 걸침(망치처럼), f = 갈라진 사이를 얹음(롱노즈처럼), "
                          "Enter = 나중에 정함): ", "어떻게 걸까요?")
        way = {"h": "head", "ㅗ": "head", "f": "fork", "ㄹ": "fork"}.get(answer)
        return register_hole.hang_entry(way, got["center_mm"], from_head=from_head, thick=thick, confirmed=way is not None)

    def register(self, got):
        """등록 파일(tool_known.ITEMS/이름.json)을 남긴다. 로봇이 홈포즈로 돌아온 뒤에 묻는다. DB에는 아직 넣지 않는다."""
        if not got["sure"] and self.ask("  확인이 끝나지 않은 어림값입니다. 그래도 등록할까요? (y = 등록, Enter = 등록 안 함): ",
                                        "그래도 등록할까요?") not in YES:
            log.info("등록 파일을 남기지 않았습니다. 무게중심 기록은 위 폴더에 있습니다.")
            return
        items, _ = load()
        kind = self.kind or re.sub(r"[^a-z0-9]+", "_", self.options.tool.lower()).strip("_") or "tool"
        default = next_id(kind, items)
        name = self.ask(f"  등록 이름 (Enter = {default}, 영문 소문자·숫자·_·-): ", "등록 이름") or default
        if not good_id(name) or name in {i["id"] for i in items}:
            log.info(f"'{name}'은 쓸 수 없거나 이미 있는 이름이라 {default}로 등록합니다.")
            name = default
        try:
            record = str(got["record"].relative_to(torque_log.OUT.parents[2]))
        except ValueError:
            record = str(got["record"])
        r1 = lambda v: round(float(v), 1)                     # noqa: E731
        item = dict(id=name, kind=kind, yolo_conf=round(self.kind_conf, 3), registered=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    commit=torque_log.commit(), length_mm=r1(got["length_mm"]), width_mm=r1(np.max(self.first[1])),
                    weight_g=r1(got["weight_g"]), center_mm=r1(got["center_mm"]), center_toward="head" if got["head"] else "arrow",
                    from_head_mm=r1(got["length_mm"] / 2 - got["center_mm"]) if got["head"] else None,
                    error_mm=r1(got["error_mm"]), sure=got["sure"], force_n=self.force, clear_mm=self.clear, record=record,
                    captures=os.path.join(settings.DATA_DIR, "webcam_captures") if self.side_eye else None,
                    dataset=os.path.join(settings.DATA_DIR, "webcam_dataset") if self.side_eye else None,
                    in_db=False, yolo_trained=False, note=self.options.note)
        item["hang"] = self.hang(got, item["from_head_mm"])
        try:
            path = save_item(item)
        except (OSError, ValueError) as e:
            log.error(f"등록 파일을 남기지 못했습니다: {e}")
            return
        log.info(f"등록했습니다: {name} ({ko(kind)}, 길이 {item['length_mm']:.0f}mm, 폭 {item['width_mm']:.0f}mm, 무게 {item['weight_g']:.0f}g). "
                 f"파일: {path}. 다음부터 같은 공구로 알아봅니다. DB에는 아직 넣지 않았습니다.")
        h = item["hang"]
        how = {"hole": f"구멍(폭 {h.get('hole')}mm)에 겁니다. 구멍 가운데에서 무게중심까지 {h.get('grip')}mm",
               "head": f"머리를 걸칩니다. 머리 끝에서 무게중심까지 {h.get('grip')}mm",
               "fork": "갈라진 사이를 얹습니다. 거는 점은 실기로 정합니다"}.get(h["way"], "거는 방법을 아직 정하지 않았습니다")
        log.info(f"걸기: {how}. 걸기 코드(board_return)는 아직 이 값을 읽지 않습니다.")


def parse(argv=None):
    p = argparse.ArgumentParser(prog="tool_balance", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("check", "run"))
    p.add_argument("--tool", default="", help="기록에 적을 이름. 영문, 숫자, -만")
    p.add_argument("--weight-g", type=float, help="저울로 잰 무게(g). 비교만 한다")
    p.add_argument("--center", type=float, metavar="MM", help="미리 아는 무게중심(가운데에서 화살표 쪽으로 mm). 비교만 한다")
    grip_options(p)
    p.add_argument("--no-yolo", action="store_true", help="윤곽도 깊이로만 찾는다")
    p.add_argument("--webcam", action="store_true", help="옆 웹캠으로 처진 쪽을 보고 그쪽으로 옮겨 잡는다")
    p.add_argument("--no-ask", dest="ask", action="store_false", help="등록된 공구인지 가리지 않고 바로 무게중심을 찾는다(시험용)")
    p.add_argument("--note", default="")
    p.add_argument("--web", action="store_true")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9-]*", a.tool):
        p.error("--tool에는 영문, 숫자, -만 쓸 수 있습니다")
    if a.webcam and a.no_yolo:
        p.error("--webcam은 YOLO로 웹캠 속 공구를 찾으므로 --no-yolo와 함께 쓸 수 없습니다")
    if a.weight_g is not None and not 0 < a.weight_g < 3000:
        p.error("--weight-g는 0보다 크고 3000보다 작아야 합니다")
    a.heavy = None                                           # 잡는 곳마다 무거운 쪽이 달라져 비교하지 않는다
    return a


def main():
    a = parse()
    if not torque_log.OUT.is_dir():
        raise Stop(f"{torque_log.OUT} 폴더가 없습니다. 저장소 맨 위 폴더에서 실행하세요.")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    if a.webcam:
        from gt_control.measure.webcam_tilt import SideBalance       # webcam_tilt가 이 파일을 가져오므로 여기서 가져온다
        b = SideBalance(settings.load())
    else:
        b = Balance(settings.load())
    b.options, b.roi, b.force, b.clear, b.yolo = a, WHOLE, a.force, a.clear, not a.no_yolo
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            b.web = Web(b.ros.node)
        b.check() if a.what == "check" else b.run()
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        b.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
