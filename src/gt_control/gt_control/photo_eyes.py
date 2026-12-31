"""팀 YOLO 모델(tools12_s17.pt)에 사진 한 장을 넘겨 공구의 이름과 윤곽을 받는다(docs/tool_model.md).

ultralytics가 있는 yolo-detection 컨테이너 안에서 아래 INSIDE를 켜 두고 표준 입출력으로 주고받는다.
토픽을 쓰지 않으므로 다른 사람이 켜 둔 인식 프로그램과 섞이지 않고, 윤곽이 늘 넘긴 그 사진의 것이다."""
import json
import os
import select
import struct
import subprocess
import time

import cv2
import numpy as np

CONTAINER = "yolo-detection"
MODEL = "/yolo_train/ruler_test/tools12_s17.pt"
READY, ANSWER = 60.0, 10.0    # 모델을 불러올 때와 사진 한 장을 볼 때 기다리는 시간(초)
BLACK, BLUE = "monkey_wrench", "monkey_wrench_blue"
VIVID_BLUE = 170        # 파란 몽키를 가리는 색의 진하기(HSV의 S)
VIVID = 160, 0.08       # 이보다 진한 파랑이 윤곽의 이만큼이면 파란 몽키. [0]은 tool_ring만 쓴다

INSIDE = r"""
import json, os, struct, sys
out = os.fdopen(os.dup(1), "w"); os.dup2(2, 1)      # 라이브러리가 찍는 글이 답과 섞이지 않게 한다
import numpy as np
from ultralytics import YOLO
model = YOLO(sys.argv[1])
keep = [i for i, n in model.names.items() if n not in ("nut_plate", "bolt")]
model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, verbose=False)
print("ready", file=out, flush=True)
while True:
    head = sys.stdin.buffer.read(8)
    if len(head) < 8:
        break
    h, w = struct.unpack("<II", head)
    data = sys.stdin.buffer.read(h * w * 3)
    if len(data) < h * w * 3:
        break
    r = model.predict(np.frombuffer(data, np.uint8).reshape(h, w, 3), classes=keep, imgsz=640, retina_masks=True, verbose=False)[0]
    xy = r.masks.xy if r.masks is not None else []
    print(json.dumps([[r.names[int(c)], float(s), p.tolist()] for c, s, p in zip(r.boxes.cls, r.boxes.conf, xy)]), file=out, flush=True)
"""


def vivid(bgr):
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    # 검은 몽키의 청록 손잡이도 색상은 같고 진하기만 옅다(중앙값 145, 파란 몽키 211). 12-30~31 사진 47장에서 파란 몽키는 0.14 이상, 검은 몽키는 0.02 이하다
    return ((h > 85) & (h < 115) & (s > VIVID_BLUE) & (v > 26)).astype(np.uint8)


def tell_apart(bgr, rows):
    """[(이름, 점수, 윤곽)]에서 파란 몽키의 이름을 바꾼다."""
    if not any(name == BLACK for name, *_ in rows):
        return rows
    blue, out = vivid(bgr), []
    for name, conf, line in rows:
        if name == BLACK and len(line) >= 3:
            me = cv2.fillPoly(np.zeros(blue.shape, np.uint8), [np.int32(np.rint(line))], 1) > 0
            if me.any() and blue[me].mean() > VIVID[1]:
                name = BLUE
        out.append((name, conf, line))
    return out


class NoEyes(Exception):
    """YOLO를 쓸 수 없다"""


class ToolEyes:
    def __init__(self, command=None):
        command = command or ["docker", "exec", "-i", CONTAINER, "python3", "-u", "-B", "-c", INSIDE, MODEL]
        try:
            self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as e:
            raise NoEyes(str(e)) from e
        self.rest = b""
        try:
            if self.line(READY) != b"ready":
                raise NoEyes("YOLO가 준비되지 않았습니다")
        except NoEyes:
            self.close()
            raise

    def line(self, seconds):
        end, fd = time.monotonic() + seconds, self.proc.stdout.fileno()
        while b"\n" not in self.rest:
            left = end - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise NoEyes("YOLO가 제때 답하지 않습니다")
            got = os.read(fd, 1 << 16)
            if not got:
                raise NoEyes(f"YOLO가 꺼졌습니다. {CONTAINER} 컨테이너와 모델 파일이 있는지 보세요")
            self.rest += got
        line, self.rest = self.rest.split(b"\n", 1)
        return line

    def see(self, bgr):
        """[(이름, 점수, 윤곽 픽셀 Nx2)]"""
        bgr = np.ascontiguousarray(bgr, np.uint8)
        try:
            self.proc.stdin.write(struct.pack("<II", *bgr.shape[:2]) + bgr.tobytes())
            self.proc.stdin.flush()
        except OSError as e:
            raise NoEyes("YOLO가 꺼졌습니다") from e
        return tell_apart(bgr, [(name, conf, np.array(p, float).reshape(-1, 2)) for name, conf, p in json.loads(self.line(ANSWER))])

    def close(self):
        """입력을 닫으면 컨테이너 안의 프로그램도 스스로 끝난다."""
        try:
            self.proc.stdin.close()
            self.proc.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
