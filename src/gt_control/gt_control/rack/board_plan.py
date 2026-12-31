#!/usr/bin/env python3
"""
걸이에서 공구를 빼고 거는 자세를 계산해 보여 준다. 로봇에 연결하지 않고, 움직이지 않는다.

  ros2 run gt_control board_plan            보드 방향과 모든 걸이의 자세, 팔이 닿는지
  ros2 run gt_control board_plan A3         걸이 하나만 (빼기와 걸기 단계별 posx)

설정은 gt_bringup/config/board.yaml. 다른 파일을 쓰려면 GT_BOARD_CONFIG에 경로를 준다.
"""
import sys

import numpy as np

from gt_control.rack import board as bd

J3_LIMIT = 150.0    # M0609 J3 범위 (도)


def reach(board, name, steps):
    """단계마다 관절각을 이어서 풀어 본다. (관절각 목록, 문제 설명 또는 None)"""
    from gt_control.common.auto_calib import follow_line
    q, out, prev = None, [], None
    for step, _, pose, _ in steps:
        if prev is None:
            q = board.joints(pose, name)
            if q is None:
                return out, f"{step}: 팔이 닿지 않음"
        else:
            path = follow_line(prev, pose, q)
            if path is None:
                return out, f"{step}: 직선으로 갈 수 없음"
            q = path[-1]
        if abs(q[2]) > J3_LIMIT:
            return out, f"{step}: J3 {q[2]:.0f}도로 범위 밖"
        out.append(q)
        prev = pose
    return out, None


def fmt(p):
    return "[" + ", ".join(f"{v:.1f}" for v in p) + "]"


def main(args):
    cfg = bd.load()
    b = bd.Board(cfg)
    print(f"설정: {bd.config_file()}")
    print(f"보드 면: {b.source}" + (f", 평면에서 가장 먼 점 {b.flatness:.1f}mm" if b.flatness is not None else ""))
    print(f"보드 중심 ✕ (손끝): {fmt(b.center)} mm")
    print(f"뒤로 누운 각도 {b.tilt:.1f}도, 옆으로 돌아간 각도 {b.yaw:.1f}도")
    print(f"보드 오른쪽 = 로봇 {fmt(b.right)}, 위쪽 = {fmt(b.up)}, 로봇 쪽 = {fmt(b.n)}")
    names = args or list(b.hooks)
    for name in names:
        if name not in b.hooks:
            print(f"\n걸이 '{name}'이 설정에 없습니다. 있는 것: {', '.join(b.hooks)}")
            return 1
        h = b.hooks[name]
        grip = b.point(*h["grip"], h["standoff"])
        print(f"\n[{name}] {h['tool']} ({h['type']} 걸이)  잡을 곳 {fmt(grip)} mm, "
              f"받침 중심에서 수평 {np.hypot(grip[0], grip[1]):.0f}mm")
        for title, steps in (("빼기", b.pick_steps(name)), ("걸기", b.hang_steps(name))):
            qs, problem = reach(b, name, steps)
            verdict = "팔이 닿음" if problem is None else f"문제: {problem}"
            print(f"  {title}: {verdict}")
            if len(names) == 1 or problem:
                for i, (step, note, pose, grip_cmd) in enumerate(steps):
                    q = f"  관절 {fmt(qs[i])}" if i < len(qs) else ""
                    g = {"open": " → 벌림", "close": " → 닫음"}.get(grip_cmd, "")
                    print(f"    {step:8s} {note:22s} posx {fmt(pose)}{g}{q}")
    print("\ngrip_pose가 없는 걸이는 사진으로 어림한 위치라 2~3cm 다를 수 있습니다. 로봇은 움직이지 않았습니다.")
    return 0


def cli():
    sys.exit(main(sys.argv[1:]))


if __name__ == "__main__":
    cli()
