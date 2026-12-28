"""두 카메라 토픽에서 마지막으로 받은 사진만 두고, 요청이 올 때 변환한다."""

import time

from gt_voice.advice import Seen, look


class Camera:
    def __init__(self):
        self.raw = self.compressed = (0.0, None)

    def save(self, msg, compressed, now):
        stamp = msg.header.stamp
        sent = stamp.sec + stamp.nanosec / 1e9
        frame = time.monotonic() - (max(0, now - sent) if sent else 0), msg
        if compressed:
            self.compressed = frame
        else:
            self.raw = frame

    def see(self, client, names, model):
        at, msg = max(self.raw, self.compressed, key=lambda frame: frame[0])
        if not model or msg is None or time.monotonic() - at > 2:
            return Seen()
        try:
            if hasattr(msg, 'encoding'):
                if msg.encoding not in ('rgb8', 'bgr8'):
                    return Seen()
                import cv2
                import numpy as np
                rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
                image = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
                if msg.encoding == 'rgb8':
                    image = image[:, :, ::-1]
                jpeg = cv2.imencode('.jpg', image)[1].tobytes()
            else:
                jpeg = bytes(msg.data)
            if not jpeg.startswith(b'\xff\xd8') or time.monotonic() - at > 2:
                return Seen()
            return look(client, jpeg, names, model)
        except Exception:
            return Seen()
