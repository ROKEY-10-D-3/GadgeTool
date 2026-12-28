#!/usr/bin/env python3
"""
바닥에 누운 공구를 15mm만 들어, 관절 토크만으로 어느 쪽이 무거운지 판단한다. 카메라로 기울기를 보지 않는다.

  ros2 run gt_control tool_tilt check                    잡을 곳만 본다. 로봇은 움직이지 않는다.
  ros2 run gt_control tool_tilt run 3 --tool hammer      3번 들어 본다.
  --heavy head|handle      미리 확인한 무거운 쪽. 판단에는 쓰지 않고, 끝난 뒤 맞았는지 비교만 한다

공구 찾기, 이동, 정지는 tool_pick의 것을 그대로 쓴다. 저장소 맨 위 폴더에서 실행한다.
한 번에 빈손, 공구, 빈손 순서로 잰다. 세 번 모두 같은 높이까지 아래에서 올라가 멈춘 뒤 잰다.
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

import numpy as np
from rclpy.logging import get_logger

from gt_control import grip, settings, torque_log
from gt_control.auto_calib import forward
from gt_control.center_of_mass import MIN_WEIGHT, gravity_torque, joint_lines
from gt_control.robot import PREFIX, Stop
from gt_control.ruler_hover import start
from gt_control.tool_pick import ABOVE, EMPTY, FORCE, ROI, Pick
from gt_control.tool_shoot import Web

log = get_logger("tool_tilt")

LIFT = 15.0                   # 드는 높이(mm). 무거운 쪽 끝이 바닥에 남을 수 있을 만큼만 든다
SETTLE = 3.0                  # 멈춘 뒤 재기 전에 기다리는 시간(초)
SECONDS = 10.0                # 한 번 재는 시간(초)
RATE = 20.0                   # 1초에 읽는 횟수
SAME = 0.05                   # 세 번 잰 관절 각도가 이보다 다르면(도) 비교하지 않는다
MIN_MOMENT = 0.02             # Nm. 이보다 작으면 어느 쪽인지 말하지 않는다. 실기 전 임시값
PHASES = ("before", "held", "after")
SIDES = {"head": "머리 쪽", "handle": "손잡이 쪽", "arrow": "화살표 쪽", "back": "화살표 반대쪽", None: "모름"}


class Verdict(NamedTuple):
    side: int                 # 무거운 쪽. 공구의 x축(빨간 화살표) 쪽이면 1, 반대쪽이면 -1, 모르면 0
    weight: float             # N. 한쪽 끝이 바닥에 닿아 있으면 실제보다 작다
    moment: float             # Nm. 화살표 쪽이 +
    limit: float              # Nm. moment가 이보다 커야 판단한다
    why: str                  # 판단하지 않은 까닭


def judge(q, before, held, after, axis_deg):
    """같은 자세의 관절 토크 세 개(Nm)로 무거운 쪽을 정한다.

    공구가 손끝에서 돌아 한쪽 끝이 바닥에 닿아도, 손끝에 남는 모멘트의 방향은 무거운 쪽을 가리킨다.
    """
    before, held, after = (np.asarray(v, float) for v in (before, held, after))
    frames = forward(q)
    axes, points = joint_lines(frames)
    at = points[-1]                                          # 그리퍼가 수직이라 손끝도 이 점의 바로 아래에 있다
    a = np.radians(axis_deg)
    load = gravity_torque(axes, points, 1.0, at)
    A = np.column_stack([load] + [gravity_torque(axes, points, 1.0, at + d) - load
                                  for d in np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0]])])

    def solve(change):
        x, _, rank, _ = np.linalg.lstsq(A, change, rcond=1e-6)
        if rank < 3:
            raise Stop("이 자세에서는 관절 토크로 기울기를 잴 수 없습니다.")
        return x
    weight, moment, _ = solve(held - (before + after) / 2)
    moment, weight = float(moment * np.sign(weight)), float(abs(weight))     # 센서의 부호는 무게가 +가 되게 맞춘다
    limit = max(MIN_MOMENT, float(abs(solve(after - before)[1])))            # 빈손 값이 바뀐 만큼은 믿지 않는다
    if weight < MIN_WEIGHT:
        return Verdict(0, weight, moment, limit, "무게가 거의 느껴지지 않음")
    if abs(moment) <= limit:
        return Verdict(0, weight, moment, limit, "치우침이 오차보다 작음")
    return Verdict(1 if moment > 0 else -1, weight, moment, limit, "")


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
             f"- 공구: {meta['tool'] or '적지 않음'}, 무게 {meta['weight_g'] or '안 잼'} g, 쥐는 힘 {meta['force']:g} N, 든 높이 {LIFT:g} mm",
             f"- 화살표 방향: 로봇 좌표에서 {meta['axis_deg']:.0f}도, 잡은 곳은 공구 길이의 가운데",
             f"- 메모: {meta['note'] or '-'}", "", "## 결과", "",
             f"- **센서의 판단: {SIDES[meta['side']]}**" + (f" ({v['why']})" if v["why"] else ""),
             f"- 미리 확인한 무거운 쪽: {SIDES[heavy] if heavy else '적지 않음'} → {score}",
             f"- 치우친 모멘트 {v['moment']:+.3f} Nm (화살표 쪽이 +), 판단 기준 {v['limit']:.3f} Nm",
             f"- 느껴진 무게 {v['weight'] / 9.80665 * 1000:.0f} g. 한쪽 끝이 바닥에 닿아 있으면 실제보다 작다.",
             f"- 오므린 폭 {meta['width'][0]:.1f} mm, 다 잰 뒤 {meta['width'][1]:.1f} mm", "", "## 관절 토크 평균 (Nm)", "",
             "| | " + " | ".join(f"J{i}" for i in range(1, 7)) + " |", "|---" * 7 + "|"]
    for key, name in zip(PHASES, ("잡기 전 빈손", "공구", "놓은 뒤 빈손")):
        lines.append(f"| {name} | " + " | ".join(f"{t:.3f}" for t in meta["torque"][key]) + " |")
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

    def measure(self, text, holding=False):
        """멈춘 채로 (시각, 관절 각도, 관절 토크)를 잰다. 공구를 놓치면 None."""
        rows, begin = [], time.monotonic()
        while (now := time.monotonic() - begin) < SETTLE + SECONDS:
            self.show(text)
            if holding and not self.rg.status() & grip.GRIPPED:
                return None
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
        rows["before"] = self.measure("재는 중: 잡기 전 빈손")
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(0)
        if not gripped or width <= EMPTY:
            self.fingers(open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            return False, f"잡지 못함, 오므린 폭 {width:.1f}mm"
        self.line(self.z + LIFT, "이동: 조금 들기")
        rows["held"] = self.measure("재는 중: 공구", holding=True)
        if rows["held"] is None:                             # 오므린 채 내려가면 떨어진 공구를 누르므로 먼저 벌린다
            self.fingers(open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            return False, "재는 동안 놓침"
        last = self.rg.width()
        self.line(self.z, "이동: 내려놓기")
        self.fingers(open_to)
        self.line(self.z + LIFT, "이동: 빈손으로 올라가기")
        rows["after"] = self.measure("재는 중: 놓은 뒤 빈손")
        self.line(self.z + ABOVE, "이동: 올라가기")
        return self.conclude(when, rows, (width, last))

    def conclude(self, when, rows, width):
        q = {k: v[:, 1:7].mean(0) for k, v in rows.items()}
        torque = {k: v[:, 7:].mean(0) for k, v in rows.items()}
        g, o = self.found.grasp, self.options
        if not np.any(torque["before"]):
            raise Stop("관절 토크가 모두 0입니다. 실제 로봇에 연결되었는지 확인하세요.")
        verdict = judge(q["held"], *(torque[k] for k in PHASES), g.handle_deg)
        joints = np.concatenate([v[:, 1:7] for v in rows.values()])
        if np.ptp(joints, axis=0).max() > SAME:
            verdict = verdict._replace(side=0, why="세 번 잰 팔 자세가 서로 다름")
        side = side_name(verdict, g.head)
        meta = dict(name=f"tilt-{o.tool or 'tool'}", time=when, commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g,
                    heavy=o.heavy, note=o.note, force=o.force, axis_deg=g.handle_deg, head=g.head, side=side, width=width,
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
        for k in PHASES:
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
    p.add_argument("--heavy", choices=("head", "handle"), help="미리 확인한, 공구 가운데에서 본 무거운 쪽")
    p.add_argument("--force", type=grip.parse_force, default=FORCE, help="쥐는 힘(N)")
    p.add_argument("--note", default="")
    p.add_argument("--web", action="store_true")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9-]*", a.tool):
        p.error("--tool에는 영문, 숫자, -만 쓸 수 있습니다")
    if not 1 <= a.times <= 20:
        p.error("횟수는 1에서 20 사이여야 합니다")
    return a


def main():
    a = parse()
    if not torque_log.OUT.is_dir():
        raise Stop(f"{torque_log.OUT} 폴더가 없습니다. 저장소 맨 위 폴더에서 실행하세요.")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    t = Tilt(settings.load())
    t.options, t.roi = a, ROI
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
