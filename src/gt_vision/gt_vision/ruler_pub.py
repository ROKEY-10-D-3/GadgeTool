#!/usr/bin/env python3
"""ruler_detect의 자 인식 결과를 /ruler/result_번호 로 계속 보낸다. gt_control의 ruler_hover가 컨테이너 안에서 자동으로 켠다.
로봇 명령은 없다. /ruler/alive_번호 가 5초 동안 오지 않으면(노트북 프로그램이 끝나면) 스스로 꺼진다.
번호는 켠 프로그램마다 다르다. 같으면 바로 다시 켰을 때 앞의 것이 안 꺼지고 함께 돈다.
크기는 m, 각도는 rad로 보낸다. center와 box는 컬러 영상의 픽셀이다."""
import json
import math
import os
import sys
import time

THREADS = 1                   # 그냥 두면 여러 CPU가 서로 기다리며 헛돌아, 결과는 같은데 2배 느리고 CPU는 26배 쓴다(2026-12-24에 잼)
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = str(THREADS)

import cv2  # noqa: E402
import torch  # noqa: E402
from std_msgs.msg import Float32, String  # noqa: E402

from gt_vision import ruler_detect as rt  # noqa: E402


class Lean(rt.Finder):
    """공구 모델은 자가 일부만 보여 확인이 필요할 때만 돌린다. 결과는 rt.Finder와 같다."""

    def find_tools(self, bgr):
        self.later = bgr
        return []

    def doubt(self, m, shape):
        if m["partial"] and self.later is not None:
            self.tools, self.later = super().find_tools(self.later), None
        return super().doubt(m, shape)


def main():
    me = sys.argv[1]
    os.chdir(rt.MODEL_DIR)
    torch.set_num_threads(THREADS)
    cv2.setNumThreads(THREADS)
    finder, cam = rt.make_finder(Lean), rt.Camera()
    alive, every, begun = [time.monotonic() + 10], [0.1], 0.0

    def heard(m):                                      # 몇 초마다 한 번 찾을지도 함께 온다
        alive[0], every[0] = time.monotonic(), m.data
    cam.node.create_subscription(Float32, f"/ruler/alive_{me}", heard, 5)
    pub = cam.node.create_publisher(String, f"/ruler/result_{me}", 5)
    last = 0
    while time.monotonic() - alive[0] < 5:
        f = cam.frame()
        if f is None or f[0] == last or time.monotonic() - begun < every[0]:
            time.sleep(0.01)
            continue
        begun = time.monotonic()
        last, bgr, depth = f
        age = time.monotonic() - f[0]
        shot = time.time() - age                       # 영상을 받은 시각(노트북과 같은 시계)
        m, bad = finder.find(bgr, depth, cam.fx)
        out = dict(shot=shot, state="none", maybe=[b["why"] for b in bad])
        if m and m["mm"]:
            out.update(state="part" if m["partial"] else "full", center=[float(v) for v in m["center"]],
                       angle_rad=math.radians(m["angle"]), conf=float(m["conf"]), size_m=[float(v) / 1000 for v in m["mm"]],
                       box=[[float(v) for v in p] for p in m["box"]])
        pub.publish(String(data=json.dumps(out)))
    cam.close()


if __name__ == "__main__":
    main()
