"""영상 창에서 클릭한 자리를 잡게 한다. tool_pick의 Pick을 물려받은 클래스 앞에 끼워 쓴다."""
import cv2
import numpy as np
from gt_vision.grasp import PLENTY, to_plane
from rclpy.logging import get_logger

from gt_control.common.robot import Stop
from gt_control.pick.tool_pick import find
from gt_control.common.tool_shoot import WINDOW

log = get_logger("tool_click")

SHOWN = 0.75                  # 영상 창에 줄여서 보여 주는 배율(scene_scan.show)
NEAR = 12.0                   # 윤곽에서 이만큼(픽셀) 벗어난 클릭까지는 공구를 누른 것으로 본다


class Click:
    """클릭은 잡을 곳만 바꾼다. 팔은 터미널에서 Enter를 눌러야 움직인다."""
    wanted = None             # 고른 자리: (공구 길이의 가운데에서 mm, 그 거리를 잰 방향 도). 공구가 밀려도 같은 자리를 따라간다
    clicked = shot = None     # 아직 처리하지 않은 클릭(픽셀), 지금 화면의 (깊이, 관절각)
    choosing = False          # 잡을 곳을 묻는 동안에만 클릭을 받는다

    def begin(self):
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.mouse)
        return super().begin()

    def mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and self.choosing:
            self.clicked = x / SHOWN, y / SHOWN

    def find(self, dep, q):
        return find(dep, self.K, self.camera(q), self.table, q, self.roi, self.outlines, at=self.wanted, exact=self.wanted is not None)

    def aim(self, dep, q):
        self.shot = dep, q
        super().aim(dep, q)

    def ask(self, text, note, draw=None):
        self.clicked, self.choosing = None, note.startswith("잡을 곳")
        if self.choosing:
            log.info("다른 곳을 잡으려면 영상 창에서 공구 위를 클릭하세요.")
        try:
            return super().ask(text, note, draw)
        finally:
            self.choosing = False

    def show(self, text, marks=(), draw=None):
        key = super().show(text, marks, draw)
        if self.choosing and self.clicked is not None:
            at, self.clicked = self.clicked, None
            self.choose(at)
        return key

    def choose(self, pixel):
        """클릭한 자리로 잡을 곳을 옮긴다. 잡을 수 없는 자리면 까닭을 알리고 앞의 자리로 되돌린다."""
        dep, q = self.shot
        if self.found is None:
            log.info("공구를 아직 찾지 못해 고를 수 없습니다.")
            return
        f, before = self.found, self.wanted
        if cv2.pointPolygonTest(np.float32(f.outline), tuple(map(float, pixel)), True) < -NEAR:
            log.info("클릭한 곳이 공구 위가 아닙니다. 초록 윤곽 안을 클릭하세요.")
            return
        a = np.radians(f.grasp.handle_deg)
        way = np.array([np.cos(a), np.sin(a)])
        at = to_plane([pixel], self.K, self.camera(q), f.floor + f.top)[0]
        self.wanted = float((at - f.middle) @ way), f.grasp.handle_deg
        try:
            self.again(dep, q)
        except Stop as e:
            log.info(f"그 자리는 잡을 수 없습니다: {e}")
            self.wanted = before
            try:
                self.again(dep, q)
                log.info("앞에 고른 자리로 되돌렸습니다.")
            except Stop as e:
                log.info(f"앞의 자리도 잡을 수 없습니다: {e}")
            return
        g = self.found.grasp
        if g.area < PLENTY:
            log.warning(f"손끝이 닿는 넓이가 {g.area:.0f}mm2로 좁게 계산돼 미끄러질 수 있습니다({PLENTY:.0f} 이상을 권합니다).")
        off = float(np.subtract(g.point, self.found.middle) @ way)
        log.info(f"고른 자리: 가운데에서 화살표 쪽으로 {off:+.0f}mm. 파란 막대가 맞으면 터미널에서 Enter, 바꾸려면 다시 클릭, 끝내려면 q")

    def again(self, dep, q):
        self.path = None                                     # 새 자리를 못 잡으면 앞의 길로 가지 않게 먼저 지운다
        self.aim(dep, q)
