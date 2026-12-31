"""say.py가 따로 켜는 노트북용 한국어 목소리(Supertonic 3). GT_TTS_ENV의 파이썬으로 돈다. 첫 번째 인자는 목소리 이름(F1~F5, M1~M5).
표준 출력은 say.py가 읽는 통로라서 ROS Logger를 쓰지 않는다. 모델이 없을 때만 인터넷에서 받는다(약 390MB).

표준 입력: 글 한 줄. 표준 출력: 길이(4바이트) + 44.1kHz 16비트 소리. 길이가 0이면 만들지 못한 것이다.
"""
import os
import struct
import sys

out = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)                 # 라이브러리가 화면에 쓰는 글이 소리에 섞이지 않게 한다
import numpy as np  # noqa: E402
from supertonic import TTS  # noqa: E402

try:
    tts = TTS(auto_download=False)
except Exception:
    tts = TTS(auto_download=True)
style = tts.get_voice_style(voice_name=sys.argv[1])
assert tts.sample_rate == 44100
for line in sys.stdin.buffer:
    try:
        wav, _ = tts.synthesize(line.decode().strip(), voice_style=style, lang="ko", total_steps=8, speed=1.05)
        data = (np.clip(np.asarray(wav).reshape(-1), -1, 1) * 32767).astype("<i2").tobytes()
    except Exception as why:
        print(repr(why), file=sys.stderr, flush=True)
        data = b""
    out.write(struct.pack("<I", len(data)) + data)
    out.flush()
