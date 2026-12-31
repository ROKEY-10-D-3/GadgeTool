#!/usr/bin/env python3
"""
바닥에 누운 공구를 조금(LIFT) 들어, 관절 토크만으로 어느 쪽이 무거운지 판단한다. 카메라로 기울기를 보지 않는다.

  ros2 run gt_control tool_tilt check                    잡을 곳만 본다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_tilt run 3 --tool hammer      3번 들어 본다.
  --clear 0.5 --force 30   바닥 여유를 줄여 더 깊게, 더 세게 문다. 책상 높이(table_z)가 맞아야 한다
  ros2 run gt_control tool_tilt run --points 2 --tool hammer --weight-g 290    여러 곳을 잡아 무게중심을 찾는다
      가운데에서 양쪽으로 --reach(기본 40mm)까지 고르게 나눠, 그 안에서 손끝이 넓게 닿는 곳을 잡는다. check에도 쓸 수 있다
  ros2 run gt_control tool_tilt run --at 15 30 45 --tool hammer    잡을 곳을 직접 정한다. 가운데에서 머리 쪽으로 mm, 손잡이 쪽은 -
  --click      영상 창에서 공구를 클릭한 자리를 잡는다. 클릭하면 파란 막대가 옮겨지고, 터미널에서 Enter를 눌러야 움직인다
  --heavy head|handle      미리 확인한 무거운 쪽. 판단에는 쓰지 않고, 끝난 뒤 맞았는지 비교만 한다

공구의 윤곽은 YOLO로 화면에서 찾고, 높이와 잡을 자리는 깊이로 정한다. YOLO가 못 찾은 공구는 깊이로만 찾는다.
먼저 docker start yolo-detection을 한다. --no-yolo를 붙이면 깊이만 쓴다.
이동과 정지는 tool_pick의 것을 그대로 쓴다. 저장소 맨 위 폴더에서 실행한다.
공구 위로 가서 바로 잡는다. 들고 한 번, 놓은 뒤 빈손으로 한 번, 그때마다 손목을 180도 돌려 두 번씩 잰다. 돌리면 공구의 모멘트만 뒤집히므로
두 값의 차이에서 관절마다 일정한 오차가 빠진다. 언제나 같은 높이까지 아래에서 올라가 멈춘 뒤 잰다.
영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지. 결과는 docs/devlog/files/날짜-시각-tilt-이름/ 에 남는다.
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
from gt_vision.grasp import PLENTY, to_plane
from rclpy.logging import get_logger

from gt_control.common import grip, settings, torque_log
from gt_control.common.auto_calib import forward
from gt_control.measure.center_of_mass import MIN_WEIGHT, LoadError, fit_center, gravity_torque, joint_lines
from gt_control.common.posture import problem
from gt_control.common.robot import PREFIX, Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.space import inside
from gt_control.measure.tool_click import Click
from gt_control.pick.tool_pick import ABOVE, WHOLE, Dropped, Pick, find, grip_options
from gt_control.measure.tool_eyes import ToolEyes
from gt_control.common.tool_shoot import Web

log = get_logger("tool_tilt")

LIFT = 40.0                   # 드는 높이(mm). 13cm 끝이 27도 처져도 바닥에 닿지 않고 돌 수 있다
RELEASE = 5.0                 # 내려놓을 때 잡았던 높이보다 이만큼(mm) 위에서 놓는다. 공구를 바닥에 누르지 않는다
SPIN = 30.0                   # 손목을 돌리는 속도(도/초)
AROUND, BUMP = 40.0, 15.0     # 공구가 돌며 지나가는 자리의 바깥으로 비워 둘 거리와, 그 안에 있어도 되는 높이(mm)
HAND = 90.0                   # 손과 카메라가 도는 반지름(mm). 여기에도 AROUND를 더해 비운다
CELL = 2.0                    # 지나가는 자리를 그리는 바둑판의 한 칸(mm)
SETTLE = 3.0                  # 멈춘 뒤 재기 전에 기다리는 시간(초)
SECONDS = 6.0                 # 한 번 재는 시간(초)
RATE = 20.0                   # 1초에 읽는 횟수
SAME = 0.05                   # 여러 번 잰 관절 각도가 이보다 다르면(도) 비교하지 않는다
MIN_MOMENT = 0.05             # Nm. 이보다 작으면 어느 쪽인지 말하지 않는다. 2026-12-28 실기에서 빈손끼리도 J5가 0.05 달랐다
UNSEEN = "들고 돌릴 때 공구가 지나갈 자리가 화면에 다 보이지 않습니다. 공구를 화면 가운데에 가로로 놓아 주세요."
SMALL = "치우침이 오차보다 작음"
STRAY = 40.0, 30.0            # 다음 점을 잡으려는데 공구가 이보다 많이(mm, 도) 옮겨졌으면 멈춘다
LIGHT = 0.7                   # 느껴진 무게가 저울 무게의 이 배수보다 작으면 끝이 바닥에 닿았다고 의심한다
PHASES = {"held": "공구", "after": "놓은 뒤 빈손"}
TURNED = "_turned"            # 손목을 180도 돌려 잰 것의 이름 뒤에 붙인다
SIDES = {"head": "머리 쪽", "handle": "손잡이 쪽", "arrow": "화살표 쪽", "back": "화살표 반대쪽", None: "모름"}


class Verdict(NamedTuple):
    side: int                 # 무거운 쪽. 공구의 x축(빨간 화살표) 쪽이면 1, 반대쪽이면 -1, 모르면 0
    weight: float             # N. 한쪽 끝이 바닥에 닿아 있으면 실제보다 작다
    moment: float             # Nm. 화살표 쪽이 +
    limit: float              # Nm. moment가 이보다 커야 판단한다
    why: str                  # 판단하지 않은 까닭
    pair: tuple = ()          # Nm. 돌리기 전과 뒤에 따로 구한 moment. 둘의 차이는 뺄 수 있었던 오차다


def judge(turns, axis_deg):
    """돌리기 전과 180도 돌린 뒤의 (관절 각도, 공구, 놓은 뒤 빈손의 관절 토크)로 무거운 쪽을 정한다.
    axis_deg: 돌리기 전 공구의 x축 방향.

    공구가 손끝에서 돌아 한쪽 끝이 바닥에 닿아도, 손끝에 남는 모멘트의 방향은 무거운 쪽을 가리킨다.
    """
    a = np.radians(axis_deg)
    found = []
    for q, *torque in turns:
        held, after = (np.asarray(v, float) for v in torque)
        axes, points = joint_lines(forward(q))
        at = points[-1]                                      # 그리퍼가 수직이라 손끝도 이 점의 바로 아래에 있다
        load = gravity_torque(axes, points, 1.0, at)
        A = np.column_stack([load] + [gravity_torque(axes, points, 1.0, at + d) - load
                                      for d in np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0]])])
        x, _, rank, _ = np.linalg.lstsq(A, held - after, rcond=1e-6)
        if rank < 3:
            raise Stop("이 자세에서는 관절 토크로 기울기를 잴 수 없습니다.")
        found.append((x[0], x[1]))
    (w0, m0), (w1, m1) = found
    weight, sign = abs(w0 + w1) / 2, np.sign(w0 + w1)        # 센서의 부호는 무게가 +가 되게 맞춘다
    pair = float(m0 * sign), float(-m1 * sign)               # 돌린 뒤에는 공구의 x축이 반대쪽을 본다
    moment, limit = sum(pair) / 2, MIN_MOMENT
    if weight < MIN_WEIGHT:
        return Verdict(0, float(weight), moment, limit, "무게가 거의 느껴지지 않음", pair)
    if abs(moment) <= limit:
        return Verdict(0, float(weight), moment, limit, SMALL, pair)
    return Verdict(1 if moment > 0 else -1, float(weight), moment, limit, "", pair)


def half_turn(q):
    """손목(J6)만 180도 돌린 관절각. 관절 범위를 넘지 않게 0도를 지나는 쪽으로 돌린다."""
    return np.array(q, float) + [0, 0, 0, 0, 0, -180 if q[5] > 0 else 180]


def turn_way(q):
    """half_turn으로 돌 때 위에서 보아 왼쪽(반시계)이면 1, 오른쪽이면 -1"""
    a, b = (forward(j)[-1][:2, 0] for j in (q, q + (half_turn(q) - q) / 18))
    return 1 if a[0] * b[1] - a[1] * b[0] > 0 else -1


def side_name(verdict, head):
    """머리를 알아낸 공구는 머리/손잡이로, 아니면 화면의 화살표로 말한다."""
    if not verdict.side:
        return None
    return (("head", "handle") if head else ("arrow", "back"))[verdict.side < 0]


def report(meta):
    v, heavy = meta["verdict"], meta["heavy"]
    score = "비교 안 함" if not heavy else "판단하지 않음" if not meta["side"] else \
        "비교할 수 없음(머리를 구분하지 못함)" if not meta["head"] else "맞음" if meta["side"] == heavy else "틀림"
    lines = [f"# 조금 들어 무거운 쪽 찾기: {meta['name']}", "",
             f"- 시각: {meta['time']}", "- 확인 방법: **실기**. 관절 토크만 썼고 카메라로 기울기를 보지 않았다.",
             f"- 커밋: {meta['commit']}",
             f"- 공구: {meta['tool'] or '적지 않음'}, 무게 {meta['weight_g'] or '안 잼'} g, 쥐는 힘 {meta['force']:g} N, 바닥 여유 {meta['clear']:g} mm, 든 높이 {LIFT:g} mm",
             f"- 화살표 방향: 로봇 좌표에서 {meta['axis_deg']:.0f}도, 잡은 곳은 공구 길이의 가운데에서 화살표 쪽으로 {meta['grip_offset']:+.0f} mm, 윤곽은 {'YOLO' if meta['outline'] == 'yolo' else '깊이'}로 찾음",
             f"- 메모: {meta['note'] or '-'}", "", "## 결과", "",
             f"- **센서의 판단: {SIDES[meta['side']]}**" + (f" ({v['why']})" if v["why"] else ""),
             f"- 미리 확인한 무거운 쪽: {SIDES[heavy] if heavy else '적지 않음'} → {score}",
             f"- 치우친 모멘트 {v['moment']:+.3f} Nm (화살표 쪽이 +), 판단 기준 {v['limit']:.3f} Nm",
             f"- 따로 구하면 돌리기 전 {v['pair'][0]:+.3f} Nm, 180도 돌린 뒤 {v['pair'][1]:+.3f} Nm. 둘의 평균이 위의 값이고, 다른 만큼은 빠진 오차다.",
             f"- 느껴진 무게 {v['weight'] / 9.80665 * 1000:.0f} g. 한쪽 끝이 바닥에 닿아 있으면 실제보다 작다.",
             f"- 오므린 폭 {meta['width'][0]:.1f} mm, 다 잰 뒤 {meta['width'][1]:.1f} mm", "", "## 관절 토크 평균 (Nm)", "",
             "| | " + " | ".join(f"J{i}" for i in range(1, 7)) + " |", "|---" * 7 + "|"]
    for key, name in PHASES.items():
        for turned in ("", TURNED):
            lines.append(f"| {name}{', 돌림' if turned else ''} | " + " | ".join(f"{t:.3f}" for t in meta["torque"][key + turned]) + " |")
    return "\n".join(lines) + "\n"


class Tilt(Pick):
    """잡고 드는 순서만 바꾼다. 찾기, 이동, 감시, 정지는 Pick의 것이다."""
    options = argparse.Namespace(tool="", weight_g=None, heavy=None, note="")

    yolo, eyes, checking = False, None, False
    yawed = 0.0               # 처음 재기 전에 손목을 돌렸으면, 공구가 돌아간 각(위에서 보아 반시계가 +). webcam_tilt가 바꾼다
    saved = None              # 방금 잰 것을 저장한 폴더

    def connect_gripper(self):
        super().connect_gripper()
        self.connect_torque()
        if self.yolo:
            log.info("YOLO를 켭니다. 처음에는 10초 넘게 걸릴 수 있습니다.")
            self.eyes = ToolEyes(self.ros.node)

    def look(self, note):
        shot = super().look(note)
        if self.eyes:                                        # 팔이 멈춘 뒤에 새로 찍힌 화면에서 찾는다
            self.outlines = self.eyes.outlines(time.time(), self.show)
        return shot

    def close(self):
        if self.eyes:
            self.eyes.close()
        super().close()

    def connect_torque(self):
        from dsr_msgs2 import srv
        name = "aux_control/get_joint_torque"
        client = self.ros.node.create_client(srv.GetJointTorque, PREFIX + name)
        if not client.wait_for_service(timeout_sec=5.0):
            raise Stop(f"{PREFIX + name} 서비스가 없습니다. roboton이 켜져 있는지 확인하세요.")
        self.robot.clients[name] = client, srv.GetJointTorque

    def torque(self):
        return list(self.robot.call("aux_control/get_joint_torque").jts)

    def measure(self, text):
        """멈춘 채로 (시각, 관절 각도, 관절 토크)를 잰다. 들고 있던 공구를 놓치면 Dropped."""
        rows, begin = [], time.monotonic()
        while (now := time.monotonic() - begin) < SETTLE + SECONDS:
            self.show(text)
            self.check_held()
            if now >= SETTLE:
                rows.append([now - SETTLE, *self.robot.posj(), *self.torque()])
            time.sleep(max(0.0, 1 / RATE - (time.monotonic() - begin - now)))
        if len(rows) < 5:
            raise Stop("토크를 읽는 속도가 너무 느립니다.")
        return np.array(rows, float)

    def once(self):
        """한 번 들어 보고 판단한다. (판단했는지, 설명)"""
        when = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.travel(self.path, "이동: 공구 위로")
        open_to = self.found.grasp.open_to
        width, _ = self.fingers(open_to)
        if abs(width - open_to) > 5:
            raise Stop(f"손가락이 {open_to:.0f}mm로 벌어지지 않았습니다(지금 {width:.0f}mm).")
        rows = {}
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(self.found.grasp.close_to)
        if not self.caught(width, gripped):
            self.fingers(open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            return False, f"잡지 못함, 오므린 폭 {width:.1f}mm"
        self.held = width
        try:
            self.turn_on_floor()
            self.line(self.lift_to(), "이동: 들기")
            self.both(rows, "held")
            last = self.rg.width()
            self.line(self.z + RELEASE, "이동: 내려놓기")
        except Dropped as e:
            self.rise_empty()
            return False, str(e)
        self.held = None
        self.fingers(open_to)
        self.line(self.z + LIFT, "이동: 빈손으로 올라가기")
        self.both(rows, "after")
        self.line(self.z + ABOVE, "이동: 올라가기")
        return self.conclude(when, rows, (width, last))

    def lift_to(self):
        """잡은 뒤 처음 드는 높이(TCP z, mm)"""
        return self.z + LIFT

    def turn_on_floor(self):
        """들기 전에 공구를 잡은 채 바닥에서 손목을 돌린다. 여기서는 돌리지 않는다."""

    def both(self, rows, key):
        """그 자리에서 한 번, 손목을 180도 돌려 한 번 재고 되돌아온다."""
        here = self.robot.posj()
        rows[key] = self.measure(f"재는 중: {PHASES[key]}")
        self.spin(half_turn(here), "이동: 손목 180도 돌리기")
        rows[key + TURNED] = self.measure(f"재는 중: {PHASES[key]}, 돌림")
        self.spin(here, "이동: 손목 되돌리기")

    def spin(self, goal, text, speed=SPIN):
        """손목만 speed(도/초)로 돌린다. 공구를 들고 있으면 도는 동안 놓쳤는지도 본다."""
        def left():
            self.check_held()
            return float(np.abs(self.robot.posj() - goal).max()) * 5, 0.0
        self.watch(lambda: self.robot.start_joint(goal, speed), left, 180 / speed * 2 + 8, text)

    def fits(self, above, down):
        """손목을 돌릴 수 있고, 그때 공구가 지나갈 자리가 비어 있는 팔 자세인지"""
        if any(problem(half_turn(q), self.table) for q in (above, down)):
            return False
        ways = {turn_way(q) for q in (above, down)}
        if min(abs(above[5]), abs(down[5])) < 3:             # 0도 근처면 잴 때 어느 쪽으로 돌지 모른다
            ways = {1, -1}
        self.no_turn = next((why for w in ways if (why := self.sweep_blocked(w))), "")
        if self.checking and self.no_turn == UNSEEN:         # check는 run보다 15cm 낮은 홈포즈에서 볼 때가 많다
            self.no_turn = ""
            log.info("공구가 돌 자리가 이 화면에는 다 보이지 않습니다. run은 더 위에서 다시 확인합니다.")
        return not self.no_turn

    def check(self):
        self.checking = True
        super().check()

    def aim(self, dep, q):
        self.no_turn, self.scene = "", (self.heights(dep, q), dep.shape, q)
        try:
            super().aim(dep, q)
        except Stop:
            if self.no_turn and self.path is None:           # 갈 수 없는 진짜 까닭을 말한다
                raise Stop(self.no_turn)
            raise

    def heights(self, dep, q):
        """깊이가 있는 점마다 (로봇 좌표, 화면의 자리). 화면에 보이는 그리퍼는 뺀다."""
        T = self.camera(q)
        v, u = np.nonzero(dep)
        z = dep[v, u].astype(float)
        P = np.stack([(u - self.K[0, 2]) * z / self.K[0, 0], (v - self.K[1, 2]) * z / self.K[1, 1], z], -1) @ T[:3, :3].T + T[:3, 3]
        high = P[:, 2] - self.table > BUMP - 15              # 바닥이 table보다 조금 높거나 낮을 수 있어 넉넉히 남긴다
        P, u, v = P[high], u[high], v[high]
        out = ~inside(P, q, 25)
        return P[out], u[out], v[out]

    def sweep_blocked(self, way, span=(0, 180), bump=BUMP):
        """잡은 곳을 가운데로 way(위에서 보아 왼쪽 1, 오른쪽 -1)로 span(도, 처음과 끝)만큼 돌 때 공구와 손이 지나갈 자리가
        화면에 다 보이고 비어 있으면 "", 아니면 까닭. 긴 쪽 끝은 원의 절반만 지나간다.
        bump(mm)보다 낮은 물건은 막지 않는다고 본다. 바닥에서 돌릴 때는 공구가 바닥을 쓸므로 낮게 준다."""
        f, ((P, u, v), shape, q) = self.found, self.scene
        T = self.camera(q)
        flat = to_plane(f.outline, self.K, T, f.floor + f.top) - f.grasp.point
        half = int((max(np.linalg.norm(flat, axis=1).max() + AROUND, HAND) + 10) / CELL)
        area = np.zeros((2 * half + 1,) * 2, np.uint8)       # 잡은 곳이 한가운데인 바닥의 바둑판. 가로 x, 세로 y
        cv2.circle(area, (half, half), int(HAND / CELL), 1, -1)
        for a in np.radians(np.append(np.arange(*span, 6), span[1])) * way:
            turned = flat @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            cv2.fillPoly(area, [np.int32(np.round(turned / CELL)) + half], 1)
        d = int(AROUND / CELL)
        area = area | cv2.dilate(area, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1,) * 2))
        edge = (max(cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0] - half) * CELL + f.grasp.point
        px = np.array(self.project(T, np.c_[edge, np.full(len(edge), f.floor)]), float)
        if (px < 0).any() or (px >= (shape[1], shape[0])).any():
            return UNSEEN
        at = np.int32(np.round((P[:, :2] - f.grasp.point) / CELL)) + half
        near = ((at >= 0) & (at <= 2 * half)).all(1) & (P[:, 2] - f.floor > bump)
        near[near] = area[at[near, 1], at[near, 0]] > 0
        mine = cv2.dilate(cv2.fillPoly(np.zeros(shape, np.uint8), [np.int32(f.outline)], 1), np.ones((31, 31)))
        high = np.zeros(shape, np.uint8)
        high[v[near], u[near]] = 1
        high[mine > 0] = 0
        if cv2.morphologyEx(high, cv2.MORPH_OPEN, np.ones((5, 5))).sum() > 30:
            return "들고 돌릴 때 공구가 지나갈 자리에 다른 물건이 있습니다. 치워 주세요."
        return ""

    def offset(self):
        """잡은 곳이 공구 길이의 가운데에서 화살표 쪽으로 떨어진 거리(mm)"""
        g, a = self.found.grasp, np.radians(self.found.grasp.handle_deg)
        return float(np.subtract(g.point, self.found.middle) @ [np.cos(a), np.sin(a)])

    def conclude(self, when, rows, width):
        q = {k: v[:, 1:7].mean(0) for k, v in rows.items()}
        torque = {k: v[:, 7:].mean(0) for k, v in rows.items()}
        g, o = self.found.grasp, self.options
        if not np.any(torque["after"]):
            raise Stop("관절 토크가 모두 0입니다. 실제 로봇에 연결되었는지 확인하세요.")
        verdict = judge([(q["held" + t], *(torque[k + t] for k in PHASES)) for t in ("", TURNED)], g.handle_deg + self.yawed)
        joints = [np.concatenate([rows[k + t][:, 1:7] for k in PHASES]) for t in ("", TURNED)]
        if max(np.ptp(v, axis=0).max() for v in joints) > SAME or abs(abs(q["held"][5] - q["held" + TURNED][5]) - 180) > 0.5:
            verdict = verdict._replace(side=0, why="여러 번 잰 팔 자세가 서로 다름")
        self.verdict, side = verdict, side_name(verdict, g.head)
        meta = dict(name=f"tilt-{o.tool or 'tool'}", time=when, commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g,
                    heavy=o.heavy, note=o.note, force=self.force, clear=self.clear, axis_deg=g.handle_deg, head=g.head, grip_offset=self.offset(), outline="yolo" if self.found.by_eye else "depth", side=side, width=width,
                    lift_mm=LIFT, verdict=verdict._asdict(), torque={k: v.round(4).tolist() for k, v in torque.items()})
        self.saved = folder = save(meta, rows)
        log.info(f"센서의 판단: {SIDES[side]}{' - ' + verdict.why if verdict.why else ''}. 저장: {folder}")
        return bool(side), f"{SIDES[side]}, 모멘트 {verdict.moment:+.3f}Nm(기준 {verdict.limit:.3f})"


class ClickTilt(Click, Tilt):
    """화면에서 클릭한 자리를 들어 본다."""


class Point(NamedTuple):
    offset: float             # mm. 공구 길이의 가운데에서 잡은 곳까지. 첫 점의 화살표 쪽이 +
    moment: float             # Nm. 화살표 쪽이 +
    limit: float              # Nm. 이 값의 오차
    weight: float             # N


def compare(points, weight_g=None):
    """여러 곳에서 잰 모멘트를 견준다. (무게중심 mm 또는 None, 설명들)
    무게중심에서 멀어질수록 모멘트가 커지므로, 0이 되는 곳이 무게중심이다. 가운데에서 화살표 쪽이 +."""
    if len(points) < 2:
        return None, [f"잰 곳이 {len(points)}곳뿐이라 견줄 수 없습니다."]
    a, b = min(points), max(points)                          # 화살표 반대쪽 끝과 화살표 쪽 끝
    change, error = a.moment - b.moment, a.limit + b.limit   # 화살표 쪽을 잡을수록 모멘트가 작아진다
    said = [f"가장 먼 두 곳의 간격 {b.offset - a.offset:.0f} mm, 모멘트 차이 {change:+.3f} Nm (오차 {error:.3f} Nm)"]
    if weight_g:
        said[0] += f", 무게 {weight_g:g} g이면 {weight_g * 9.80665e-6 * (b.offset - a.offset):+.3f} Nm여야 함"
    if change <= error:
        return None, said + ["차이가 오차보다 작거나 방향이 반대라, 센서로는 두 곳을 구분하지 못했습니다."]
    try:
        free = fit_center([p.offset / 1000 for p in points], [p.moment for p in points])
    except LoadError as e:
        return None, said + [f"{e}."]
    center = free.s * 1000
    if weight_g:                                             # 무게를 알면 기울기를 구할 필요가 없어 오차가 작다
        center = float(np.mean([p.offset + p.moment / (weight_g * 9.80665e-6) for p in points]))
    if not a.offset - 1 <= center <= b.offset + 1:
        said.append("무게중심이 잡은 곳들의 바깥이라 정확하지 않을 수 있습니다.")
    felt = [p.weight / 9.80665e-3 for p in points]
    if weight_g and min(felt) < LIGHT * weight_g:
        said.append(f"느껴진 무게가 {min(felt):.0f} g뿐인 곳이 있습니다. 공구 끝이 바닥에 닿았으면 모멘트가 작게 나옵니다.")
    return center, said


def goals(count, reach):
    """가운데에서 떨어진 거리들(mm). 화살표 반대쪽 끝부터"""
    return np.linspace(-reach, reach, count).tolist()


class Points(Tilt):
    """공구 하나를 여러 곳에서 잡아 재고, 모멘트가 0이 되는 곳을 찾는다. 한 곳을 재는 순서는 Tilt와 같다."""
    axis = middle = verdict = None

    def find(self, dep, q):
        """찍을 때마다 머리를 다르게 보아도, 처음 잡을 때의 화살표 쪽을 끝까지 +로 센다."""
        by_hand = self.options.at is not None                # 사람이 정한 자리는 닿는 넓이를 따지지 않고 그대로 잡는다
        f = find(dep, self.K, self.camera(q), self.table, q, self.roi, self.outlines, at=(self.goals[0], self.axis), exact=by_hand)
        if by_hand and self.axis is None and not f.grasp.head:
            raise Stop("어느 쪽이 머리인지 알아내지 못해 정한 자리를 고를 수 없습니다. 공구를 조금 돌려 놓아 주세요.")
        return f

    def aim(self, dep, q):
        super().aim(dep, q)
        if self.axis is not None:
            far = np.linalg.norm(np.subtract(self.found.middle, self.middle))
            turned = abs((self.found.grasp.handle_deg - self.axis + 180) % 360 - 180)
            if far > STRAY[0] or turned > STRAY[1]:
                self.path = None
                raise Stop(f"공구가 앞에 잡은 뒤로 많이 옮겨졌습니다({far:.0f}mm, {turned:.0f}도). 있던 자리와 방향으로 되돌리거나, 끝내고 처음부터 하세요.")
        log.info(f"{self.count - len(self.goals) + 1}/{self.count}번째 점: 가운데에서 화살표 쪽으로 {self.offset():+.0f}mm (목표 {self.goals[0]:+.0f}mm)")
        if self.found.grasp.area < PLENTY:
            log.warning(f"손끝이 닿는 넓이가 {self.found.grasp.area:.0f}mm2로 좁게 계산돼 미끄러질 수 있습니다({PLENTY:.0f} 이상을 권합니다).")

    def once(self):
        g = self.found.grasp
        self.axis, self.middle, self.verdict, at = g.handle_deg, self.found.middle, None, self.offset()
        self.heads.append(g.head)
        try:
            _, why = super().once()
        finally:
            self.goals.pop(0)
        v = self.verdict
        if v is None or v.why not in ("", SMALL):
            self.lost.append(f"{at:+.0f} mm: {v.why if v else why}")
            return False, why
        self.moments.append(Point(at, v.moment, v.limit, v.weight))
        return True, f"가운데에서 {at:+.0f}mm, 모멘트 {v.moment:+.3f}Nm"

    def begin(self):
        self.goals = list(self.options.at or goals(self.options.points, self.options.reach))
        self.count, self.moments, self.lost, self.heads = len(self.goals), [], [], []
        return super().begin()

    def check(self):
        """움직이지 않고, 지금 화면에서 잡을 곳들을 차례로 보여 준다."""
        self.checking = True
        self.connect_gripper()
        self.begin()
        _, dep, q = self.shots[0]
        while self.goals:
            try:
                self.aim(dep, q)
                said = "  화면의 파란 막대가 잡을 곳입니다. 다음 점을 보려면 Enter: "
            except Stop as e:
                log.info(f"{self.goals[0]:+.0f}mm 쪽: {e}")
                said = "  이 점은 잡을 수 없습니다. 다음 점을 보려면 Enter: "
            if self.found:                                   # 다음 점도 같은 화살표를 기준으로 고른다
                self.axis, self.middle = self.found.grasp.handle_deg, self.found.middle
            self.goals.pop(0)
            self.ask(said, "잡을 곳")

    def run(self, _=None):
        begun = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            super().run(self.options.points)
        finally:                                             # 중간에 멈춰도 잰 것은 남긴다
            if getattr(self, "moments", None):
                self.finish(begun)

    def finish(self, begun):
        o = self.options
        center, said = compare(self.moments, o.weight_g)
        side = "머리" if all(self.heads) else "화살표"
        answer = "찾지 못함" if center is None else f"가운데에서 {side} {'쪽' if center >= 0 else '반대쪽'}으로 {abs(center):.0f} mm"
        folder = torque_log.OUT / f"{begun.replace(':', '').replace(' ', '-')}-points-{o.tool or 'tool'}"
        folder.mkdir()
        meta = dict(name=f"points-{o.tool or 'tool'}", time=begun, commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g, note=o.note,
                    force=self.force, clear=self.clear, reach=o.reach, at=o.at, head=side == "머리", center_mm=center,
                    points=[p._asdict() for p in self.moments], lost=self.lost, said=said)
        (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lines = [f"# 여러 곳을 잡아 무게중심 찾기: {meta['name']}", "", f"- 시각: {begun}", "- 확인 방법: **실기**. 관절 토크만 썼다.",
                 f"- 커밋: {meta['commit']}", f"- 공구: {o.tool or '적지 않음'}, 무게 {o.weight_g or '안 잼'} g, 쥐는 힘 {self.force:g} N, 바닥 여유 {self.clear:g} mm",
                 f"- 메모: {o.note or '-'}", "", "## 결과", "", f"- **무게중심: {answer}**", *(f"- {s}" for s in said), "",
                 f"가운데에서 {side} 쪽이 +다. 점마다의 자세한 기록은 바로 뒤 시각의 `tilt` 폴더에 있다.", "",
                 "| 잡은 곳 (mm) | 모멘트 (Nm) | 오차 (Nm) | 느껴진 무게 (g) |", "|---|---|---|---|",
                 *(f"| {p.offset:+.0f} | {p.moment:+.3f} | {p.limit:.3f} | {p.weight / 9.80665e-3:.0f} |" for p in sorted(self.moments)),
                 *(f"\n재지 못한 곳 {s}" for s in self.lost)]
        (folder / "result.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        for s in said:
            log.info(s)
        log.info(f"무게중심: {answer}. 저장: {folder}")


def save(meta, rows):
    folder = torque_log.OUT / f"{meta['time'].replace(':', '').replace(' ', '-')}-{meta['name']}"
    folder.mkdir()
    with open(folder / "data.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "time"] + [f"{n}{i}" for n in ("q", "jts") for i in range(1, 7)])
        for k in rows:
            w.writerows([k, f"{r[0]:.3f}", *(f"{v:.5g}" for v in r[1:])] for r in rows[k])
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "result.md").write_text(report(meta), encoding="utf-8")
    return folder


def parse(argv=None):
    p = argparse.ArgumentParser(prog="tool_tilt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("check", "run"))
    p.add_argument("times", nargs="?", type=int, default=1)
    p.add_argument("--tool", default="", help="공구 이름. 영문, 숫자, -만")
    p.add_argument("--weight-g", type=float, help="저울로 잰 무게(g)")
    p.add_argument("--heavy", choices=("head", "handle"), help="미리 확인한, 잡는 곳(화면의 주황 점)에서 본 무거운 쪽")
    p.add_argument("--points", type=int, choices=range(2, 6), help="공구 하나를 잡아 볼 곳의 수. 2면 양쪽 끝만 잰다")
    p.add_argument("--at", type=float, nargs="+", metavar="MM", help="잡을 곳을 직접 정한다. 가운데에서 머리 쪽으로 mm, 1~5곳")
    p.add_argument("--reach", type=float, default=40.0, help="--points에서 가운데로부터 가장 먼 거리(mm), 기본 40")
    p.add_argument("--click", action="store_true", help="영상 창에서 클릭한 자리를 잡는다")
    grip_options(p)
    p.add_argument("--no-yolo", action="store_true", help="윤곽도 깊이로만 찾는다")
    p.add_argument("--note", default="")
    p.add_argument("--web", action="store_true")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9-]*", a.tool):
        p.error("--tool에는 영문, 숫자, -만 쓸 수 있습니다")
    if a.at:
        if a.points:
            p.error("--at과 --points는 함께 쓸 수 없습니다")
        if len(a.at) > 5 or not all(abs(v) <= 90 for v in a.at):
            p.error("--at에는 -90에서 90 사이의 mm를 5곳까지 적습니다")
        a.points = len(a.at)
    if a.click and a.points:
        p.error("--click은 --points, --at과 함께 쓸 수 없습니다")
    if a.click and (a.web or os.getenv("SSH_CONNECTION")):
        p.error("--click은 노트북의 영상 창에서만 됩니다. 원격 브라우저 화면에서는 클릭할 수 없습니다")
    if a.points and (a.heavy or a.times != 1):
        p.error("--points와 --at은 횟수나 --heavy와 함께 쓸 수 없습니다. 잡는 곳마다 무거운 쪽이 달라집니다")
    if not 20 <= a.reach <= 60:
        p.error("--reach는 20에서 60 사이여야 합니다")
    if a.weight_g is not None and not 0 < a.weight_g < 3000:
        p.error("--weight-g는 0보다 크고 3000보다 작아야 합니다")
    if not 1 <= a.times <= 20:
        p.error("횟수는 1에서 20 사이여야 합니다")
    return a


def main():
    a = parse()
    if not torque_log.OUT.is_dir():
        raise Stop(f"{torque_log.OUT} 폴더가 없습니다. 저장소 맨 위 폴더에서 실행하세요.")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    t = (Points if a.points else ClickTilt if a.click else Tilt)(settings.load())
    t.options, t.roi, t.force, t.clear, t.yolo = a, WHOLE, a.force, a.clear, not a.no_yolo
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            t.web = Web(t.ros.node)
        t.check() if a.what == "check" else t.run(a.times)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        t.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
