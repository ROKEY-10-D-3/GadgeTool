#!/usr/bin/env python3
"""
웹캠 좌표가 맞는지 눈으로 보고 잰다. 로봇은 움직이지 않는다.

  python3 -m gt_control.measure.coordinate_test                        격자와 축을 겹쳐 보고, 마우스 자리의 베이스 좌표를 읽는다
  python3 -m gt_control.measure.coordinate_test --check --square 22.4  체커보드를 손목 카메라로도 재어 오차를 구한다
  --grid 50        격자 간격(mm), 기본 100

[ ] = 보는 높이를 5mm씩 내리기, 올리기. 공구 윗면을 가리킬 때 그 높이로 맞춘다. 0 = 판 윗면으로
클릭 = 좌표 표시, c = 표시 지우기, 스페이스 = 체커보드로 재기(--check), Esc = 끝내기
좌표는 로봇 베이스 기준 mm다. X는 로봇에서 멀어지는 쪽, Y는 걸이판 반대쪽이 +다.
"""
import argparse
import sys

import cv2
import numpy as np
from gt_vision.coordinate_transform import BadCalibration, Webcam, errors
from rclpy.logging import get_logger

from gt_control.common.auto_calib import SQUARE
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import Pen
from gt_control.measure.webcam_calibration import SIZE, WHITE, WINDOW, Cam, Wrist, in_base, see

log = get_logger("coordinate_test")

YELLOW, RED, GREEN, BLUE, GRAY = (0, 230, 255), (60, 60, 255), (0, 210, 0), (255, 120, 0), (70, 70, 70)


def line(img, webcam, a, b, z, color, thick=1):
    """베이스 좌표의 선분. 렌즈 왜곡을 따라 휘게 여러 점으로 그린다."""
    px = webcam.to_pixel(np.linspace(a, b, 30), z)
    if np.isfinite(px).all() and np.abs(px).max() < 1e4:
        cv2.polylines(img, [np.int32(np.round(px))], False, color, thick, cv2.LINE_AA)
    return px


def overlay(img, webcam, step, z=None):
    """격자, 판 테두리, 축을 그리고 글자 목록을 돌려준다."""
    if webcam.board is None:
        raise BadCalibration("판의 테두리가 없습니다. webcam_calibration board를 먼저 하세요.")
    low, high = webcam.board.min(0), webcam.board.max(0)
    xs, ys = (np.arange(np.ceil(a / step) * step, b + 1e-6, step) for a, b in zip(low, high))
    marks = []
    for x in xs:
        px = line(img, webcam, (x, low[1]), (x, high[1]), z, GRAY)
        marks.append((f"{x:.0f}", px[-1][0] + 6, px[-1][1] - 14, WHITE, 22))
    for y in ys:
        px = line(img, webcam, (low[0], y), (high[0], y), z, GRAY)
        marks.append((f"{y:.0f}", px[-1][0] - 14, px[-1][1] + 4, WHITE, 22))
    for a, b in zip(webcam.board, np.roll(webcam.board, -1, 0)):
        line(img, webcam, a, b, None, YELLOW, 2)
    at = np.array([xs[0], ys[np.argmin(np.abs(ys))]])        # 원점은 로봇 받침대 안이라, 판 위에서 방향만 보인다
    for d, color, name in (((step, 0), RED, "+X"), ((0, step), GREEN, "+Y")):
        p, q = np.int32(np.round(webcam.to_pixel([at, at + d], z)))
        cv2.arrowedLine(img, tuple(int(v) for v in p), tuple(int(v) for v in q), color, 3, cv2.LINE_AA, tipLength=0.2)
        marks.append((name, q[0] + 6, q[1] + 2, color, 28))
    return marks


def say(webcam, uv, z=None):
    """그 픽셀의 좌표를 글로"""
    x, y = webcam.to_world([uv], z)[0]
    if not np.isfinite([x, y]).all():
        return "판 면과 만나지 않음"
    return f"X {x:.0f}  Y {y:.0f}" + ("" if webcam.on_board(x, y) else " (판 밖)")


def main():
    p = argparse.ArgumentParser(prog="coordinate_test", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", type=float, default=100)
    p.add_argument("--check", action="store_true", help="체커보드로 오차를 잰다. 로봇 드라이버가 켜져 있어야 한다")
    p.add_argument("--square", type=float, default=SQUARE, help="체커보드 한 칸의 실제 길이(mm)")
    a = p.parse_args()
    if not 20 <= a.grid <= 500 or not 5 <= a.square <= 100:
        p.error("--grid는 20~500, --square는 5~100이어야 합니다")
    webcam = Webcam.load()
    if webcam.size != SIZE:
        raise Stop(f"{webcam.size} 크기로 맞춘 값입니다. 다시 맞추세요.")
    cam, wrist, pen = Cam(), None, Pen()
    mouse, clicks, got, true, up, text = [0, 0], [], [], [], 0, ""

    def on_mouse(event, u, v, *_):
        mouse[:] = u, v
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((u, v, up))
            log.info(f"픽셀 ({u}, {v}), 높이 +{up}mm: {say(webcam, (u, v), webcam.z + up if up else None)}")
    try:
        wrist = Wrist() if a.check else None
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, on_mouse)
        while True:
            img, z = cam.read(), webcam.z + up if up else None
            marks = overlay(img, webcam, a.grid, z)
            for u, v, h in clicks:
                cv2.drawMarker(img, (u, v), BLUE, cv2.MARKER_CROSS, 16, 2)
                marks.append((say(webcam, (u, v), webcam.z + h if h else None), u + 10, v - 28, BLUE, 22))
            marks += [(f"픽셀 ({mouse[0]}, {mouse[1]})   {say(webcam, mouse, z)} mm   보는 높이: 판 +{up}mm", 14, 8, WHITE, 28), (text, 14, 44, YELLOW, 28)]
            cv2.imshow(WINDOW, pen.write(img, marks))
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                return
            if key == ord("c"):
                clicks.clear()
            if key in (ord("["), ord("]"), ord("0")):
                if webcam.pose is None:
                    text = "렌즈를 재지 않아 높이를 바꿀 수 없습니다"
                else:
                    up = 0 if key == ord("0") else int(np.clip(up + (5 if key == ord("]") else -5), 0, 200))
            if key == 32 and wrist:
                try:
                    hand, K, camera = wrist.shot()
                    h, w = see(hand), see(cam.fresh())
                    if h is None or w is None:
                        raise Stop("체커보드가 두 카메라에 모두 보여야 합니다")
                    P = in_base(h, K, camera, wrist.table, a.square)
                    here = errors(webcam.to_world(w), P[:, :2])
                    got.append(webcam.to_world(w))
                    true.append(P[:, :2])
                    e = errors(np.concatenate(got), np.concatenate(true))
                    text = (f"이번 {here['mean']:.1f}mm | {len(got)}곳: 평균 {e['mean']:.1f}, 최대 {e['max']:.1f}, RMSE {e['rmse']:.1f}mm")
                    log.info(f"x {P[:, 0].mean():.0f}, y {P[:, 1].mean():.0f}: {text}")
                except Stop as e:
                    text = str(e)
                    log.info(text)
    finally:
        if wrist:
            wrist.ros.close()
        cam.close()
        cv2.destroyAllWindows()


def cli():
    try:
        main()
    except (Stop, BadCalibration) as e:
        sys.exit(f"\n멈춤: {e}")
    except KeyboardInterrupt:
        sys.exit("\n사용자가 멈췄습니다.")


if __name__ == "__main__":
    cli()
