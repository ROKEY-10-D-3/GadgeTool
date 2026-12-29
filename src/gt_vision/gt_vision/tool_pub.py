#!/usr/bin/env python3
"""화면에서 찾은 공구 윤곽을 /tool/result_번호 로 계속 보낸다. gt_control의 tool_eyes가 컨테이너 안에서 자동으로 켠다.
로봇 명령은 없다. /tool/alive_번호 가 5초 동안 오지 않으면(노트북 프로그램이 끝나면) 스스로 꺼진다.

std_msgs/String에 JSON을 담는다. 픽셀은 컬러 영상(1280x720) 기준이다. 공구 이름은 자주 틀려서 보내지 않는다.
  {"shot": 영상을 받은 시각(초), "tools": [{"conf": 확신도, "box": [x1, y1, x2, y2], "outline": [[x, y], ...]}]}"""
import json
import os
import sys
import time

THREADS = 1                   # ruler_pub과 같은 까닭으로 CPU를 하나만 쓴다
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = str(THREADS)

import cv2  # noqa: E402
import torch  # noqa: E402
from std_msgs.msg import Empty, String  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from gt_vision import ruler_detect as rt  # noqa: E402
from gt_vision.tool_outline import merge  # noqa: E402

SIZES = (640, 960, 1280)      # 한 크기로만 보면 손잡이나 머리의 일부가 빠진다
CONF = 0.35
EVERY = 0.3                   # 초


def main():
    me = sys.argv[1]
    os.chdir(rt.MODEL_DIR)
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(THREADS)
    model, device = YOLO(rt.OUR_MODEL), 0 if torch.cuda.is_available() else "cpu"
    cam = rt.Camera()
    alive = [time.monotonic() + 10]
    cam.node.create_subscription(Empty, f"/tool/alive_{me}", lambda _: alive.__setitem__(0, time.monotonic()), 5)
    pub = cam.node.create_publisher(String, f"/tool/result_{me}", 5)
    last = begun = 0.0
    while time.monotonic() - alive[0] < 5:
        f = cam.frame()
        if f is None or f[0] == last or time.monotonic() - begun < EVERY:
            time.sleep(0.01)
            continue
        begun = time.monotonic()
        last, bgr, _ = f
        shot = time.time() - (time.monotonic() - last)  # 노트북과 같은 시계
        masks, confs = [], []
        for size in SIZES:
            r = model.predict(bgr, conf=CONF, imgsz=size, retina_masks=True, device=device, verbose=False)[0]
            if r.masks is not None:
                masks += list(r.masks.data.cpu().numpy() > 0)
                confs += r.boxes.conf.tolist()
        tools = [dict(conf=c, box=[*line.min(0).tolist(), *line.max(0).tolist()], outline=line.tolist()) for c, line in merge(masks, confs)]
        pub.publish(String(data=json.dumps(dict(shot=shot, tools=tools))))
    cam.close()


if __name__ == "__main__":
    main()
