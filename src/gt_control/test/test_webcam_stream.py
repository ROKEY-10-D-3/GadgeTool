"""진짜 웹캠 없이, 보는 사람이 있을 때만 열고 놓는지 본다."""
import time

import numpy as np

from gt_control.measure import webcam_stream
from gt_control.common.robot import Stop


def until(check, limit=3.0):
    end = time.monotonic() + limit
    while time.monotonic() < end and not check():
        time.sleep(0.01)
    assert check()


class Cam:
    def __init__(self):
        self.closed = False

    def read(self):
        time.sleep(0.01)
        return np.zeros((720, 1280, 3), np.uint8)

    def close(self):
        self.closed = True


def test_볼_때만_열고_안_보면_놓음():
    cams, shown, seeing = [], [], [False]
    stream = webcam_stream.WebcamStream(lambda: seeing[0], shown.append, lambda: cams.append(Cam()) or cams[-1]).start()
    time.sleep(0.3)
    assert not cams
    seeing[0] = True
    until(lambda: len(shown) > 1)
    assert len(cams) == 1 and shown[0][:2] == b"\xff\xd8"
    seeing[0] = False
    until(lambda: cams[0].closed)
    stream.close()
    assert not stream.thread.is_alive()


def test_못_열면_까닭을_남기고_다시_열기(monkeypatch):
    monkeypatch.setattr(webcam_stream, "AGAIN", 0.05)
    shown, tries = [], []

    def open_cam():
        tries.append(1)
        if len(tries) == 1:
            raise FileNotFoundError
        if len(tries) < 10:
            raise Stop("다른 프로그램이 웹캠을 쓰고 있습니다.")
        return Cam()
    stream = webcam_stream.WebcamStream(lambda: True, shown.append, open_cam).start()
    until(lambda: "USB" in stream.note)
    until(lambda: "다른 프로그램" in stream.note)
    until(lambda: shown and not stream.note)
    stream.close()
