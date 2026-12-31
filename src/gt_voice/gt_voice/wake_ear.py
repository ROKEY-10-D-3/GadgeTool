"""ruler_voice.py가 따로 켜는 노트북용 음성 인식기. 인터넷을 쓰지 않는다. GT_EARS_ENV의 파이썬으로 돈다.
첫 번째 인자는 그 환경의 폴더다. 표준 출력은 ruler_voice.py가 읽는 통로라서 ROS Logger를 쓰지 않는다.

표준 입력: 길이(4바이트) + 16kHz 16비트 소리. 표준 출력: 알아들은 글 한 줄(JSON).
"""
import ctypes
import glob
import json
import os
import struct
import sys

os.environ.update(HF_HUB_OFFLINE="1", OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0")   # 뒤의 둘: 쉴 때 CPU를 헛돌리지 않는다
import numpy as np  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

ENV = sys.argv[1]
MODEL = os.path.join(ENV, "models/small")


def load():
    """그래픽카드로 켠다. 메모리가 모자라거나 쓸 수 없으면 CPU 두 개로 한다."""
    try:
        for name in ("cublas/lib/libcublasLt", "cublas/lib/libcublas", "cudnn/lib/libcudnn"):
            for lib in glob.glob(os.path.join(ENV, f"lib/python3*/site-packages/nvidia/{name}.so*")):
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        m = WhisperModel(MODEL, device="cuda", compute_type="int8_float16", cpu_threads=1)
        m.transcribe(np.zeros(16000, np.float32), language="ko")
        return m, "gpu"
    except Exception:
        base = os.path.join(ENV, "models/base")               # CPU에서는 작은 모델이 세 배 빠르다. 시동어를 가리는 데는 충분하다
        return WhisperModel(base if os.path.exists(base) else MODEL, device="cpu", compute_type="int8", cpu_threads=4), "cpu"


model, where = load()


def hear(x):
    parts, _ = model.transcribe(x.astype(np.float32) / 32768, language="ko", beam_size=1, temperature=0, hotwords="가제툴",
                                condition_on_previous_text=False, without_timestamps=True, max_new_tokens=60)
    return " ".join(p.text.strip() for p in parts)


def say(text):
    print(json.dumps(text), flush=True)


hear(np.zeros(16000, np.int16))                        # 처음 한 번은 느려서 미리 해 둔다
say("ready " + where)
while head := sys.stdin.buffer.read(4):
    say(hear(np.frombuffer(sys.stdin.buffer.read(struct.unpack("<I", head)[0]), np.int16)))
