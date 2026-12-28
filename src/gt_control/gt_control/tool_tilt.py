#!/usr/bin/env python3
"""
바닥에 누운 공구를 60mm 들어, 관절 토크만으로 어느 쪽이 무거운지 판단한다. 카메라로 기울기를 보지 않는다.

  ros2 run gt_control tool_tilt check                    잡을 곳만 본다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_tilt run 3 --tool hammer      3번 들어 본다.
  --clear 0.5 --force 30   바닥 여유를 줄여 더 깊게, 더 세게 문다. 책상 높이(table_z)가 맞아야 한다
  --heavy head|handle      미리 확인한 무거운 쪽. 판단에는 쓰지 않고, 끝난 뒤 맞았는지 비교만 한다

공구 찾기, 이동, 정지는 tool_pick의 것을 그대로 쓴다. 저장소 맨 위 폴더에서 실행한다.
빈손, 공구, 빈손 순서로, 그때마다 손목을 180도 돌려 두 번씩 잰다. 돌리면 공구의 모멘트만 뒤집히므로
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
from gt_vision.grasp import to_plane
from rclpy.logging import get_logger

from gt_control import grip, settings, torque_log
from gt_control.auto_calib import forward
from gt_control.center_of_mass import MIN_WEIGHT, gravity_torque, joint_lines
from gt_control.grasp import CLEAR
from gt_control.posture import problem
from gt_control.robot import PREFIX, Stop
from gt_control.ruler_hover import start
from gt_control.space import inside
from gt_control.tool_pick import ABOVE, FORCE, ROI, Dropped, Pick
from gt_control.tool_shoot import Web

log = get_logger("tool_tilt")

LIFT = 60.0                   # 드는 높이(mm). 13cm 끝이 27도 처져도 바닥에 닿지 않고 돌 수 있다
SPIN = 30.0                   # 손목을 돌리는 속도(도/초)
AROUND, BUMP = 40.0, 15.0     # 도는 공구 끝의 바깥으로 비워 둘 거리와, 그 안에 있어도 되는 높이(mm)
SETTLE = 3.0                  # 멈춘 뒤 재기 전에 기다리는 시간(초)
SECONDS = 6.0                 # 한 번 재는 시간(초)
RATE = 20.0                   # 1초에 읽는 횟수
SAME = 0.05                   # 여러 번 잰 관절 각도가 이보다 다르면(도) 비교하지 않는다
MIN_MOMENT = 0.05             # Nm. 이보다 작으면 어느 쪽인지 말하지 않는다. 2026-12-28 실기에서 빈손끼리도 J5가 0.05 달랐다
PHASES = {"before": "잡기 전 빈손", "held": "공구", "after": "놓은 뒤 빈손"}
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
    """돌리기 전과 180도 돌린 뒤의 (관절 각도, 잡기 전, 공구, 놓은 뒤의 관절 토크)로 무거운 쪽을 정한다.
    axis_deg: 돌리기 전 공구의 x축 방향.

    공구가 손끝에서 돌아 한쪽 끝이 바닥에 닿아도, 손끝에 남는 모멘트의 방향은 무거운 쪽을 가리킨다.
    """
    a = np.radians(axis_deg)
    found = []
    for q, *torque in turns:
        before, held, after = (np.asarray(v, float) for v in torque)
        axes, points = joint_lines(forward(q))
        at = points[-1]                                      # 그리퍼가 수직이라 손끝도 이 점의 바로 아래에 있다
        load = gravity_torque(axes, points, 1.0, at)
        A = np.column_stack([load] + [gravity_torque(axes, points, 1.0, at + d) - load
                                      for d in np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0]])])
        x, _, rank, _ = np.linalg.lstsq(A, np.column_stack([held - (before + after) / 2, after - before]), rcond=1e-6)
        if rank < 3:
            raise Stop("이 자세에서는 관절 토크로 기울기를 잴 수 없습니다.")
        found.append((x[0, 0], x[1, 0], abs(x[1, 1])))
    (w0, m0, d0), (w1, m1, d1) = found
    weight, sign = abs(w0 + w1) / 2, np.sign(w0 + w1)        # 센서의 부호는 무게가 +가 되게 맞춘다
    pair = float(m0 * sign), float(-m1 * sign)               # 돌린 뒤에는 공구의 x축이 반대쪽을 본다
    moment, limit = sum(pair) / 2, float(max(MIN_MOMENT, d0, d1))     # 빈손 값이 바뀐 만큼은 믿지 않는다
    if weight < MIN_WEIGHT:
        return Verdict(0, float(weight), moment, limit, "무게가 거의 느껴지지 않음", pair)
    if abs(moment) <= limit:
        return Verdict(0, float(weight), moment, limit, "치우침이 오차보다 작음", pair)
    return Verdict(1 if moment > 0 else -1, float(weight), moment, limit, "", pair)


def half_turn(q):
    """손목(J6)만 180도 돌린 관절각. 관절 범위를 넘지 않게 0도를 지나는 쪽으로 돌린다."""
    return np.array(q, float) + [0, 0, 0, 0, 0, -180 if q[5] > 0 else 180]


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
             f"- 화살표 방향: 로봇 좌표에서 {meta['axis_deg']:.0f}도, 잡은 곳은 공구 길이의 가운데에서 화살표 쪽으로 {meta['grip_offset']:+.0f} mm",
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
    options = argparse.Namespace(tool="", weight_g=None, heavy=None, note="", force=FORCE)

    def connect_gripper(self):
        super().connect_gripper()
        self.connect_torque()

    def connect_torque(self):
        from dsr_msgs2 import srv
        name = "aux_control/get_joint_torque"
        client = self.ros.node.create_client(srv.GetJointTorque, PREFIX + name)
        if not client.wait_for_service(timeout_sec=5.0):
            raise Stop(f"{PREFIX + name} 서비스가 없습니다. roboton이 켜져 있는지 확인하세요.")
        self.robot.clients[name] = client, srv.GetJointTorque

    def torque(self):
        return list(self.robot.call("aux_control/get_joint_torque").jts)

    def fingers(self, width):
        self.rg.check_ready()
        self.rg.move(width, self.options.force)
        status = self.rg.wait()
        return self.rg.width(), bool(status & grip.GRIPPED)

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
        self.line(self.z + LIFT, "이동: 빈손으로 올라가기")
        self.both(rows, "before")
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(self.found.grasp.close_to)
        if not self.caught(width, gripped):
            self.fingers(open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            return False, f"잡지 못함, 오므린 폭 {width:.1f}mm"
        self.held = width
        try:
            self.line(self.z + LIFT, "이동: 들기")
            self.both(rows, "held")
            last = self.rg.width()
            self.line(self.z, "이동: 내려놓기")
        except Dropped as e:
            self.rise_empty()
            return False, str(e)
        self.held = None
        self.fingers(open_to)
        self.line(self.z + LIFT, "이동: 빈손으로 올라가기")
        self.both(rows, "after")
        self.line(self.z + ABOVE, "이동: 올라가기")
        return self.conclude(when, rows, (width, last))

    def both(self, rows, key):
        """그 자리에서 한 번, 손목을 180도 돌려 한 번 재고 되돌아온다."""
        here = self.robot.posj()
        rows[key] = self.measure(f"재는 중: {PHASES[key]}")
        self.spin(half_turn(here), "이동: 손목 180도 돌리기")
        rows[key + TURNED] = self.measure(f"재는 중: {PHASES[key]}, 돌림")
        self.spin(here, "이동: 손목 되돌리기")

    def spin(self, goal, text):
        """손목만 돌린다. 공구를 들고 있으면 도는 동안 놓쳤는지도 본다."""
        def left():
            self.check_held()
            return float(np.abs(self.robot.posj() - goal).max()) * 5, 0.0
        self.watch(lambda: self.robot.start_joint(goal, SPIN), left, 180 / SPIN * 2 + 8, text)

    def fits(self, above, down):
        return not any(problem(half_turn(q), self.table) for q in (above, down))

    def aim(self, dep, q):
        super().aim(dep, q)
        self.clear_around(dep, q)

    def clear_around(self, dep, q):
        """공구를 들고 돌 때 끝이 지나가는 원 안이 모두 보이고 비어 있는지"""
        T, f = self.camera(q), self.found
        reach = np.linalg.norm(to_plane(f.outline, self.K, T, f.floor + f.top) - f.grasp.point, axis=1).max() + AROUND
        t = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        ring = np.column_stack([f.grasp.point[0] + reach * np.cos(t), f.grasp.point[1] + reach * np.sin(t), np.full(36, f.floor)])
        px = np.array(self.project(T, ring), float)
        if (px < 0).any() or (px >= (dep.shape[1], dep.shape[0])).any():
            raise Stop(f"공구가 돌 자리(반지름 {reach:.0f}mm)가 화면에 다 보이지 않습니다. 공구를 화면 가운데로 옮겨 주세요.")
        v, u = np.mgrid[0:dep.shape[0], 0:dep.shape[1]]
        z = dep.astype(float)
        P = np.stack([(u - self.K[0, 2]) * z / self.K[0, 0], (v - self.K[1, 2]) * z / self.K[1, 1], z], -1) @ T[:3, :3].T + T[:3, 3]
        mine = cv2.fillPoly(np.zeros(dep.shape, np.uint8), [np.int32(f.outline)], 1)
        mine = cv2.dilate(mine, np.ones((31, 31))).astype(bool)
        high = (z > 0) & ~mine & (P[..., 2] - f.floor > BUMP) & (np.hypot(P[..., 0] - f.grasp.point[0], P[..., 1] - f.grasp.point[1]) < reach)
        high[high] = ~inside(P[high], q, 25)                 # 화면에 보이는 그리퍼는 뺀다
        if cv2.morphologyEx(high.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5))).sum() > 30:
            raise Stop(f"공구가 돌 자리(반지름 {reach:.0f}mm)에 다른 물건이 있습니다. 치워 주세요.")

    def offset(self):
        """잡은 곳이 공구 길이의 가운데에서 화살표 쪽으로 떨어진 거리(mm)"""
        g, a = self.found.grasp, np.radians(self.found.grasp.handle_deg)
        return float(np.subtract(g.point, self.found.middle) @ [np.cos(a), np.sin(a)])

    def conclude(self, when, rows, width):
        q = {k: v[:, 1:7].mean(0) for k, v in rows.items()}
        torque = {k: v[:, 7:].mean(0) for k, v in rows.items()}
        g, o = self.found.grasp, self.options
        if not np.any(torque["before"]):
            raise Stop("관절 토크가 모두 0입니다. 실제 로봇에 연결되었는지 확인하세요.")
        verdict = judge([(q["held" + t], *(torque[k + t] for k in PHASES)) for t in ("", TURNED)], g.handle_deg)
        joints = [np.concatenate([rows[k + t][:, 1:7] for k in PHASES]) for t in ("", TURNED)]
        if max(np.ptp(v, axis=0).max() for v in joints) > SAME or abs(abs(q["held"][5] - q["held" + TURNED][5]) - 180) > 0.5:
            verdict = verdict._replace(side=0, why="여러 번 잰 팔 자세가 서로 다름")
        side = side_name(verdict, g.head)
        meta = dict(name=f"tilt-{o.tool or 'tool'}", time=when, commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g,
                    heavy=o.heavy, note=o.note, force=o.force, clear=self.clear, axis_deg=g.handle_deg, head=g.head, grip_offset=self.offset(), side=side, width=width,
                    lift_mm=LIFT, verdict=verdict._asdict(), torque={k: v.round(4).tolist() for k, v in torque.items()})
        folder = save(meta, rows)
        log.info(f"센서의 판단: {SIDES[side]}{' - ' + verdict.why if verdict.why else ''}. 저장: {folder}")
        return bool(side), f"{SIDES[side]}, 모멘트 {verdict.moment:+.3f}Nm(기준 {verdict.limit:.3f})"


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
    p.add_argument("--force", type=grip.parse_force, default=FORCE, help="쥐는 힘(N)")
    p.add_argument("--clear", type=float, default=CLEAR, help="공구를 놓쳐 다 오므라들었을 때 손끝과 바닥 사이(mm). 작을수록 깊게 문다")
    p.add_argument("--note", default="")
    p.add_argument("--web", action="store_true")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9-]*", a.tool):
        p.error("--tool에는 영문, 숫자, -만 쓸 수 있습니다")
    if not 1 <= a.times <= 20:
        p.error("횟수는 1에서 20 사이여야 합니다")
    if not 0.5 <= a.clear <= 10:
        p.error("--clear는 0.5에서 10 사이여야 합니다")
    return a


def main():
    a = parse()
    if not torque_log.OUT.is_dir():
        raise Stop(f"{torque_log.OUT} 폴더가 없습니다. 저장소 맨 위 폴더에서 실행하세요.")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    t = Tilt(settings.load())
    t.options, t.roi, t.clear = a, ROI, a.clear
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            t.web = Web()
        t.check() if a.what == "check" else t.run(a.times)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        t.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
