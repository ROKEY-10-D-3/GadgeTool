#!/usr/bin/env python3
"""
흔들기 시험에서 자가 얼마나 밀렸는지 사진으로 재고 힘 기록과 맞춘다. 로봇에 연결하지 않는다.

  ros2 run gt_control shake_report          가장 최근 시험
  ros2 run gt_control shake_report 날짜_시간   예: 1224_125517
"""
import csv
import glob
import os
import sys

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_control.common import settings

log = get_logger("shake_report")
HERE = settings.DATA_DIR
FX, CAMERA_UP = 909.4, 183.3          # 카메라 렌즈 값, TCP에서 카메라까지 높이(mm)
TABLE = 11.6                          # 책상 z(mm)
SPOTS = ((700, 760), (1150, 1210))    # 자 윗변을 재는 두 곳(화면 가로 위치)


def ruler_top(gray, x0, x1):
    """그 자리에서 자 윗변의 화면 높이. 가는 연필 선은 건너뛴다."""
    g, out = cv2.GaussianBlur(gray, (0, 0), 1.5), []
    for x in range(x0, x1, 4):
        c = g[610:719, x]
        dark = c < (np.median(c[:20]) + np.percentile(c, 15)) / 2
        run = next((i for i in range(len(dark) - 14) if dark[i:i + 14].mean() > 0.85), None)
        if run is not None:
            out.append(610 + run)
    return np.median(out) if len(out) > 5 else np.nan


def main():
    names = [os.path.basename(p)[6:] for p in sorted(glob.glob(HERE + "/shake_*_*")) if os.path.isdir(p)]
    name = sys.argv[1] if len(sys.argv) > 1 else names[-1]
    files = sorted(glob.glob(f"{HERE}/shake_{name}/*.jpg"))
    with open(f"{HERE}/hold_{name}.csv") as f:
        R = list(csv.reader(f))[1:]
    X = np.array([[float(r[0]), *map(float, r[2:])] for r in R])
    still = X[[r[1] == "기준" for r in R]][-60:].mean(0)
    F, step = X[:, 2:5] - still[2:5], np.array([r[1] for r in R])
    t = np.array([float(os.path.basename(p)[:-4]) for p in files])
    top = np.array([[ruler_top(cv2.imread(p, 0).astype(np.float32), *s) for s in SPOTS] for p in files])
    mm = (np.median(X[X[:, 0] > t[0], 1]) + CAMERA_UP - TABLE) / FX
    log.info(f"시험 {name}: 사진 {len(files)}장, 누른 힘 {F[X[:, 0] > t[0], 2].mean():.1f}N\n")
    first = np.nanmedian(top[:12], 0)
    for s in dict.fromkeys(step[X[:, 0] > t[0]]):
        k = step == s
        a, b = X[k, 0].min(), X[k, 0].max()
        q = (t >= a) & (t <= b)
        if q.sum() < 5:
            continue
        d = np.array([(np.nanmedian(top[max(0, i - 2):i + 3], 0) - first) * mm for i in np.nonzero(q)[0]])
        turn = np.degrees(np.arctan((d[:, 0] - d[:, 1]) / ((SPOTS[1][0] - SPOTS[0][0]) * mm)))
        side = np.hypot(F[k, 0], F[k, 1])
        log.info(f"[{s}] {b - a:.0f}초, 로봇이 받은 옆 힘 최대 {side.max():.1f}N")
        log.info(f"   처음 자리와의 차이: 왼쪽 {d[-3:, 0].mean():+.1f}mm, 오른쪽 {d[-3:, 1].mean():+.1f}mm, 회전 {turn[-3:].mean():+.1f}도")
        jump = np.nonzero(np.abs(np.diff(turn)) > 0.4)[0]
        if len(jump):
            when = t[q][jump[0]]
            near = np.abs(X[:, 0] - when) < 0.5
            log.info(f"   {when:.1f}초에 크게 움직임. 그때 옆 힘 {np.hypot(F[near, 0], F[near, 1]).max():.1f}N")
    log.info("자의 폭 방향 움직임과 회전만 잰다. 긴 방향으로 밀린 거리와 종이만 움직인 것은 재지 않는다.")


def cli():
    main()


if __name__ == "__main__":
    cli()
