"""고정 웹캠을 화면에 보여 준다. 보는 사람이 있을 때만 웹캠을 연다.

웹캠은 한 프로그램만 쓸 수 있다. webcam_look이나 webcam_tilt를 쓸 때는 화면에서 웹캠을 끈다."""
import threading
import time

import cv2
from rclpy.logging import get_logger

from gt_control.common.robot import Stop
from gt_control.measure.webcam_calibration import NAME, Cam

WIDTH, FPS, QUALITY = 960, 10.0, 70       # 사람이 보는 화면이라 줄여서 보낸다
AGAIN = 2.0                               # 못 열었으면 이만큼(초) 뒤에 다시 연다
log = get_logger("webcam_stream")


class WebcamStream:
    """wanted()가 참인 동안 JPEG 한 장마다 show(data)를 부른다. 못 여는 까닭은 note에 둔다."""

    def __init__(self, wanted, show, open_cam=Cam, quality=lambda: QUALITY):
        self.wanted, self.show, self.open_cam, self.quality = wanted, show, open_cam, quality
        self.note, self.cam, self.closing = "", None, threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def run(self):
        due = 0.0
        try:
            while not self.closing.is_set():
                if not self.wanted():
                    self.release()
                    self.closing.wait(0.2)
                    continue
                try:
                    self.cam = self.cam or self.open_cam()
                    image = self.cam.read()
                except (Stop, OSError) as why:
                    self.release()
                    note = str(why) if isinstance(why, Stop) else f"{NAME} 웹캠을 찾지 못했습니다. USB를 확인하세요."
                    if note != self.note:
                        log.warning(note)
                    self.note = note
                    self.closing.wait(AGAIN)
                    continue
                self.note, now = "", time.monotonic()
                if now < due:
                    continue
                due = now + 1 / FPS
                high, wide = image.shape[:2]
                if wide > WIDTH:
                    image = cv2.resize(image, (WIDTH, high * WIDTH // wide), interpolation=cv2.INTER_AREA)
                self.show(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality()])[1].tobytes())
        finally:
            self.release()

    def release(self):
        if self.cam:
            self.cam.close()
            self.cam = None

    def close(self):
        self.closing.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)
