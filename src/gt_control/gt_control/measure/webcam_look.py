#!/usr/bin/env python3
"""
웹캠에서 공구를 찾아 로봇 좌표나 기울기를 화면에 보여 준다. 로봇은 움직이지 않는다. 로봇과 손목 카메라가 꺼져 있어도 된다.

  python3 -m gt_control.measure.webcam_look                 판에 누운 공구의 좌표와 방향
  python3 -m gt_control.measure.webcam_look --hold 400      X=400 위에 가로(Y축 방향)로 든 공구의 기울기
  --tall 15        누운 공구의 두께(mm)

먼저 docker start yolo-detection을 한다. Esc = 끝내기, s = 지금 화면 저장
"""
import argparse
import json
import os
import select
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from gt_vision.coordinate_transform import BadCalibration, Webcam
from gt_vision.tool_outline import lying, tilt
from rclpy.logging import get_logger

from gt_control.common import settings
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import CONTAINER
from gt_control.common.tool_shoot import Pen
from gt_control.measure.webcam_calibration import SIZE, WHITE, WINDOW, Cam

log = get_logger("webcam_look")

INSIDE = "/tmp/gt_webcam/gt_vision"                          # 손목 카메라용(tool_pub)과 섞이지 않게 따로 둔다
GREEN, YELLOW, GRAY = (0, 210, 0), (0, 230, 255), (150, 150, 150)
LIFTED = 200.0                                               # 든 공구는 판 위로 이 높이(mm)까지 잘라서 본다
STRETCH = 1.8                 # 비스듬히 봐서 눌려 보이는 만큼 세로로 늘린다. 늘리지 않으면 누운 공구를 자주 놓친다
ACROSS = 90.0                                                # 화면에서 가로인 방향


class Yolo:
    def __init__(self):
        import gt_vision
        code = os.path.dirname(os.path.realpath(gt_vision.__file__))
        self.log = open(os.path.join(settings.DATA_DIR, "webcam_yolo.log"), "w")
        for order in (["exec", CONTAINER, "mkdir", "-p", INSIDE], ["cp", code + "/.", f"{CONTAINER}:{INSIDE}"]):
            if subprocess.run(["docker", *order], stdout=self.log, stderr=self.log).returncode:
                raise Stop(f"YOLO 컨테이너가 꺼져 있습니다. docker start {CONTAINER}를 먼저 하세요.")
        self.proc = subprocess.Popen(["docker", "exec", "-i", "-e", f"PYTHONPATH={os.path.dirname(INSIDE)}", CONTAINER,
                                      "python3", "-B", "-m", "gt_vision.webcam_yolo"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)

    def find(self, img, box=None, stretch=1.0, wait=60.0):
        """[{name, conf, outline(전체 사진의 픽셀)}]. box=(x0, y0, x1, y1)만 잘라, 세로로 stretch배 늘려서 찾는다.
        wait초 안에 답이 없으면 Stop."""
        x0, y0, x1, y1 = box or (0, 0, img.shape[1], img.shape[0])
        data = cv2.imencode(".jpg", cv2.resize(img[y0:y1, x0:x1], None, fx=1, fy=stretch, interpolation=cv2.INTER_CUBIC), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        try:
            self.proc.stdin.write(len(data).to_bytes(4, "big") + data)
            self.proc.stdin.flush()
            if not select.select([self.proc.stdout], [], [], wait)[0]:
                raise Stop(f"YOLO가 {wait:g}초 동안 답하지 않습니다.")
            line = self.proc.stdout.readline()
        except (BrokenPipeError, ValueError):
            line = b""
        if not line:
            raise Stop(f"YOLO가 꺼졌습니다. {self.log.name}을 확인하세요.")
        return [dict(t, outline=np.array(t["outline"]) / [1, stretch] + [x0, y0]) for t in json.loads(line)]

    def close(self):
        try:
            self.proc.stdin.close()                          # 입력이 끊기면 컨테이너 안쪽이 스스로 꺼진다
            self.proc.wait(10)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
        self.log.close()


def around(webcam, hold=None):
    """판이 보이는 네모(픽셀). hold가 있으면 그 X에서 든 공구가 보이는 네모."""
    if webcam.board is None or webcam.pose is None:
        raise BadCalibration("판의 테두리나 렌즈 값이 없습니다. webcam_calibration의 lens, shoot, board를 먼저 하세요.")
    if hold is None:
        px = webcam.to_pixel(webcam.board)
    else:
        ends = [[hold, y] for y in (webcam.board[:, 1].min(), webcam.board[:, 1].max())]
        px = np.concatenate([webcam.to_pixel(ends), webcam.to_pixel(ends, webcam.z + LIFTED)])
    (x0, y0), (x1, y1) = np.clip(px.min(0) - 20, 0, SIZE).astype(int), np.clip(px.max(0) + 20, 0, SIZE).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def describe(tool, webcam, hold=None, tall=15.0):
    """(글, 색). 누운 공구는 좌표, 든 공구는 기울기."""
    name = f"{tool['name']} {tool['conf']:.2f}  "
    if hold is not None:
        t = tilt(tool["outline"], webcam, hold, 0.0, ACROSS)
        if t is None:
            return name + "기울기를 잴 수 없음", GRAY
        side = "수평" if abs(t.degrees) < 2 else "왼쪽이 내려감" if t.degrees > 0 else "오른쪽이 내려감"
        return name + f"{abs(t.degrees):.1f}도 {side}, 길이 {t.length:.0f}mm", GREEN
    p = lying(tool["outline"], webcam, tall)
    if p is None or not webcam.on_board(p.x, p.y):
        return name + "판 밖", GRAY
    return name + f"X {p.x:.0f}  Y {p.y:.0f}  방향 {p.heading:.0f}도  길이 {p.length:.0f}mm", GREEN


class Finder(threading.Thread):
    """가장 새 화면으로 공구를 계속 찾는다."""

    def __init__(self, yolo, box, stretch):
        super().__init__(daemon=True)
        self.stretch = stretch
        self.yolo, self.box, self.img, self.tools, self.error, self.on = yolo, box, None, None, None, True
        self.times = deque(maxlen=10)

    def run(self):
        while self.on:
            img, self.img = self.img, None
            if img is None:
                time.sleep(0.005)
                continue
            try:
                begun = time.monotonic()
                self.tools = self.yolo.find(img, self.box, self.stretch)
                self.times.append(time.monotonic() - begun)
            except Stop as e:
                self.error = e
                return


def main():
    p = argparse.ArgumentParser(prog="webcam_look", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hold", type=float, metavar="X", help="공구를 든 자리의 베이스 X(mm)")
    p.add_argument("--tall", type=float, default=15.0)
    a = p.parse_args()
    webcam = Webcam.load()
    box = around(webcam, a.hold)
    cam = yolo = finder = None
    try:
        cam, yolo, pen = Cam(), Yolo(), Pen()
        finder = Finder(yolo, box, STRETCH if a.hold is None else 1.0)
        finder.start()
        while True:
            img = cam.read()
            finder.img = img.copy()
            if finder.error:
                raise finder.error
            marks = [("YOLO 준비 중..." if finder.tools is None else f"공구 {len(finder.tools)}개, 한 번에 {np.mean(finder.times or [0]):.2f}초", 14, 8, WHITE, 28)]
            for t in finder.tools or []:
                text, color = describe(t, webcam, a.hold, a.tall)
                cv2.polylines(img, [t["outline"].astype(np.int32)], True, color, 2)
                x, y = t["outline"].min(0)
                marks.append((text, min(x, SIZE[0] - 640), max(y - 32, 44), color, 22))
            shown = pen.write(img, marks)
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                return
            if key == ord("s"):
                file = os.path.join(settings.DATA_DIR, time.strftime("webcam_look_%m%d_%H%M%S.png"))
                cv2.imwrite(file, shown)
                log.info(f"저장: {file}")
                for t in finder.tools or []:
                    log.info(describe(t, webcam, a.hold, a.tall)[0])
    finally:
        if finder:
            finder.on = False
            finder.join(5)
        if yolo:
            yolo.close()
        if cam:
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
