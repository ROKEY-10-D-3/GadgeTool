"""photo_eyes: 컨테이너 대신 작은 프로그램을 띄워 주고받기를 본다."""
import sys

import numpy as np
import pytest

from gt_control.common.photo_eyes import NoEyes, ToolEyes

ECHO = """
import json, struct, sys
print("ready", flush=True)
while True:
    head = sys.stdin.buffer.read(8)
    if len(head) < 8: break
    h, w = struct.unpack("<II", head)
    data = sys.stdin.buffer.read(h * w * 3)
    print(json.dumps([["wrench", 0.9, [[w, h], [data[0], data[-1]], [0, 0]]]]), flush=True)
"""


def test_사진을_넘기고_이름과_윤곽을_받는다():
    eyes = ToolEyes([sys.executable, "-c", ECHO])
    for k in (3, 7):
        (name, conf, p), = eyes.see(np.full((720, 1280, 3), k, np.uint8))
        assert name == "wrench" and conf == 0.9 and p.tolist() == [[1280, 720], [k, k], [0, 0]]
    eyes.close()
    assert eyes.proc.returncode == 0                         # 입력을 닫으면 스스로 끝난다


def test_YOLO가_없으면_알려_준다():
    with pytest.raises(NoEyes):
        ToolEyes([sys.executable, "-c", "pass"])
    with pytest.raises(NoEyes):
        ToolEyes(["/없는/프로그램"])
