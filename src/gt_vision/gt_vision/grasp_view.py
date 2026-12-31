#!/usr/bin/env python3
"""카메라 화면에 공구를 잡을 점을 그린다. 로봇에 연결하지 않고 움직이지도 않는다.

yolo-detection 컨테이너 안에서 실행한다(docs/tool_pick.md).

  python3 -m gt_vision.grasp_view                     카메라로 본다. Space = 사진 저장, q = 끝내기
  python3 -m gt_vision.grasp_view --tool hammer       망치만 그린다
  python3 -m gt_vision.grasp_view --ratio 0.3         머리 끝에서 길이의 30% 되는 곳을 잡는다
  python3 -m gt_vision.grasp_view --flat 250          깊이를 쓰지 않는다. 카메라가 250mm 위에서 똑바로 볼 때
  python3 -m gt_vision.grasp_view --images 폴더       저장된 사진(images)과 깊이(depth)로 확인한다

주황 점 = 잡을 점, 파란 막대 = 벌린 두 손가락, H = 머리(더 넓은 쪽. 드라이버는 손잡이). 못 잡으면 빨간 윤곽과 이유를 쓴다.
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_vision import ruler_detect as rd
from gt_vision.grasp import CannotGrasp, plan, to_plane

log = get_logger("grasp_view")
WINDOW = "grasp_view"
MODEL = "tools12_s17.pt"   # 손목 카메라용 최신 모델
NOT_TOOLS = ("nut_plate", "bolt")  # 최신 모델은 너트 플레이트와 볼트도 알아본다. 공구가 아니라서 뺀다
CONF = 0.5
FX = 910.0 / 1280             # 저장된 사진에는 카메라 정보가 없어 쓰는 값(가로 픽셀에 대한 비율)
FINGER, THICK = 20.0, 12.0    # 손끝의 폭과 두께(mm)
OBSTACLE = 8.0                # 손가락이 내려갈 자리에 책상보다 이만큼(mm) 높은 것이 있으면 잡지 않는다
# 공구 전체 길이(mm). 이보다 5% 넘게 다르면 일부가 가려진 것으로 본다. 2026-12-24 사진에서 잰 값이고, 나중에 DB로 옮긴다
LENGTHS = {"hammer": 190, "ruler": 332, "cutter": 146, "monkey_wrench": 178, "file": 188, "screwdriver": 158}
HEIGHTS = {"hammer": 18, "ruler": 1, "cutter": 9, "monkey_wrench": 9, "file": 17, "screwdriver": 18}   # 누웠을 때의 두께(mm)
HEADED = ("hammer", "monkey_wrench")      # 머리가 있어야 정상인 공구. 안 보이면 가려진 것이다
# 깊이를 믿는 거리(mm). D435i의 권장 범위는 300부터다. 멀수록 오차가 거리의 제곱으로 커지는데,
# 590에서 약 1.5였으니 900에서는 약 3.5로, 얇은 공구의 두께를 재기 어렵다
NEAREST, FARTHEST = 300, 900
BLUE, ORANGE = (208, 63, 11), (32, 123, 244)


class Table:
    """책상 면. 길이는 mm이고, 카메라가 기울어도 책상 위의 실제 길이가 나온다.

    T는 책상 좌표(원점은 책상 위의 점, z는 위쪽)에서 카메라 좌표로 바꾸는 4x4, height는 공구의 두께다.
    믿을 수 있는 거리면 from_depth로, 아니면 로봇이 아는 책상 높이로 만든다. 깊이는 여기와 장애물 확인에만 쓴다."""

    def __init__(self, T, height, K):
        self.T, self.height, self.K = T, height, K
        self.camera = np.linalg.inv(T)                 # 책상 좌표에서 본 카메라

    @classmethod
    def flat(cls, distance, height, K):
        """깊이를 쓰지 않는다. 카메라가 책상을 distance만큼 위에서 똑바로 내려다본다고 본다."""
        T = np.diag([1.0, -1, -1, 1])
        T[2, 3] = distance
        return cls(T, height, K)

    @classmethod
    def from_depth(cls, mask, others, depth, K):
        """공구 둘레의 깊이로 책상 면을 구한다."""
        ring = cv2.dilate(mask, np.ones((61, 61), np.uint8)) & ~cv2.dilate(mask | others, np.ones((13, 13), np.uint8))
        P = cls.points(ring, depth, K)
        if len(P) < 500:
            raise CannotGrasp("책상까지의 거리를 잴 수 없습니다")
        away = float(np.median(P[:, 2]))
        if not NEAREST <= away <= FARTHEST:
            raise CannotGrasp(f"깊이를 믿을 수 없는 거리입니다({away:.0f}mm)")
        for _ in range(5):                             # 책상이 아닌 점을 버리며 평면을 맞춘다
            mid = np.median(P, 0)
            normal = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
            gap = np.abs((P - mid) @ normal)
            keep = gap <= max(3.0, 2 * np.median(gap))
            if keep.all():
                break
            P = P[keep]
        normal = normal if normal[2] < 0 else -normal  # 책상에서 카메라 쪽
        if np.median(np.abs((P - P.mean(0)) @ normal)) > 5 or len(P) < 500:
            raise CannotGrasp("공구 둘레가 평평하지 않습니다")
        right = np.cross([0.0, 1.0, 0.0], normal)
        right /= np.linalg.norm(right)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.c_[right, np.cross(normal, right), normal], P.mean(0)
        high = (cls.points(mask, depth, K) - T[:3, 3]) @ normal
        return cls(T, float(np.clip(np.percentile(high, 75), 0, 80)) if len(high) > 100 else 0.0, K)

    @staticmethod
    def points(zone, depth, K):
        v, u = np.nonzero(zone)
        z = depth[v, u].astype(float)
        u, v, z = u[z > 100], v[z > 100], z[z > 100]
        return np.c_[(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]

    def from_pixels(self, px):
        return to_plane(px, self.K, self.camera, self.height / 2)   # 둥근 손잡이의 윤곽은 두께의 절반 높이에 있다

    def to_pixels(self, xy):
        xy = np.atleast_2d(xy)
        P = np.c_[xy, np.full(len(xy), self.height / 2)] @ self.T[:3, :3].T + self.T[:3, 3]
        uv = P @ self.K.T
        return np.round(uv[:, :2] / uv[:, 2:]).astype(int)


class Tool:
    """화면의 공구 하나. grasp가 없으면 why에 이유가 있다."""

    def __init__(self, name, conf, mask, others, depth, K, ratio, flat=None):
        self.name, self.conf, self.grasp, self.table, self.why = name, conf, None, None, ""
        self.contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(self.contour)
        try:
            if min(x, y) <= 2 or x + w >= mask.shape[1] - 2 or y + h >= mask.shape[0] - 2:
                raise CannotGrasp("공구가 화면 밖으로 나갔습니다")
            if flat:
                self.table = Table.flat(flat, HEIGHTS.get(name, 10), K)
            elif depth is None:
                raise CannotGrasp("깊이 영상이 없습니다")
            else:
                self.table = Table.from_depth(mask, others, depth, K)
            grasp = plan(self.table.from_pixels(self.contour), ratio)
            real = LENGTHS.get(name)
            if real and abs(grasp.length - real) > 0.05 * real:
                raise CannotGrasp(f"일부가 가려졌습니다({real}mm 중 {grasp.length:.0f}mm로 보임)")
            if name in HEADED and not grasp.head:
                raise CannotGrasp("일부가 가려졌습니다(머리가 보이지 않음)")
            if self.blocked(grasp, others & ~mask, None if flat else depth, K):
                raise CannotGrasp("손가락이 내려갈 자리에 다른 물건이 있습니다")
            self.grasp = grasp
        except CannotGrasp as e:
            self.why = str(e)


    def fingers(self, g, near=None):
        """벌린 두 손가락이 차지하는 네모(픽셀). near를 주면 그 거리부터 바깥쪽 끝까지"""
        a, b = np.radians(g.close_deg), np.radians(g.handle_deg)
        side, along = np.array([np.cos(a), np.sin(a)]), np.array([np.cos(b), np.sin(b)])
        near, far = g.open_to / 2 if near is None else near, g.open_to / 2 + THICK
        return [self.table.to_pixels([np.array(g.point) + s * side * d + along * e * FINGER / 2
                                      for d, e in ((near, -1), (near, 1), (far, 1), (far, -1))]) for s in (-1, 1)]

    def blocked(self, g, others, depth, K):
        """깊이가 없으면(None) 모델이 아는 다른 공구만 본다. 손은 알아채지 못한다."""
        zone = np.zeros(others.shape, np.uint8)
        for box in self.fingers(g, g.width / 2 + 6):   # 공구 가장자리의 흔들리는 깊이는 뺀다
            cv2.fillPoly(zone, [box], 1)
        if (zone & others).any():
            return True
        if depth is None:
            return False
        high = (self.table.points(zone, depth, K) - self.table.T[:3, 3]) @ self.table.T[:3, 2]
        return bool((high > OBSTACLE).sum() > 0.05 * zone.sum())


class Finder:
    def __init__(self, only=None, ratio=None, flat=None):
        import torch
        from ultralytics import YOLO
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model, self.only, self.ratio, self.flat = YOLO(MODEL), only, ratio, flat
        if only and only not in self.model.names.values():
            sys.exit(f"모르는 공구입니다: {only}. 가능한 이름: {', '.join(self.model.names.values())}")

    def find(self, bgr, depth, K):
        r = self.model.predict(bgr, classes=[i for i, n in self.model.names.items() if n not in NOT_TOOLS], conf=CONF, imgsz=640, retina_masks=True, device=self.device, verbose=False)[0]
        if r.masks is None:
            return []
        masks = [m.cpu().numpy().astype(np.uint8) for m in r.masks.data]
        every = np.maximum.reduce(masks)
        found = [(self.model.names[int(c)], float(s), m) for c, s, m in zip(r.boxes.cls, r.boxes.conf, masks) if m.any()]
        return [Tool(n, s, m, every, depth, K, self.ratio, self.flat) for n, s, m in found if self.only in (None, n)]


REASONS = {"믿을 수 없는": "BAD DISTANCE", "화면 밖": "OUT OF VIEW", "거리": "NO DEPTH", "깊이": "NO DEPTH", "평평": "NOT FLAT", "들어갈 자리가": "TOO WIDE",
           "머리": "HEAD UNKNOWN", "길쭉": "NOT LONG",
           "가려": "PARTLY HIDDEN", "손가락이 내려갈": "NO ROOM"}


def draw(bgr, tools):
    """창에는 한글을 쓸 수 없어 영어로 쓴다."""
    img = bgr.copy()
    for t in tools:
        g = t.grasp
        cv2.drawContours(img, [t.contour], -1, rd.GREEN if g else rd.RED, 2)
        x, y, _, h = cv2.boundingRect(t.contour)
        if not g:
            why = next((e for k, e in REASONS.items() if k in t.why), "CANNOT GRASP")
            rd.text(img, f"{t.name} {t.conf:.2f} {why}", (max(x, 5), max(y - 8, 20)), rd.RED, 0.6)
            continue
        for box in t.fingers(g):
            cv2.fillPoly(img, [box], BLUE)
            cv2.polylines(img, [box], True, rd.WHITE, 1, cv2.LINE_AA)
        along = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
        if g.head:
            tip = np.array(g.point) + along * (g.ratio * g.length + 15)
            rd.text(img, "H", tuple(map(int, t.table.to_pixels(tip)[0] + [-8, 8])), rd.WHITE, 0.8)
        at = tuple(map(int, t.table.to_pixels(g.point)[0]))
        cv2.circle(img, at, 8, ORANGE, -1)
        cv2.circle(img, at, 8, rd.WHITE, 2)
        rd.text(img, f"{t.name} {t.conf:.2f}", (x, max(y - 32, 20)), rd.GREEN, 0.6)
        rd.text(img, f"L{g.length:.0f} W{g.width:.0f} H{t.table.height:.0f}mm at {g.ratio:.0%}", (x, max(y - 8, 44)), rd.GREEN, 0.6)
    return img


def line(t):
    g = t.grasp
    if not g:
        return f"{t.name} {t.conf:.2f}: 잡지 않음 - {t.why}"
    return (f"{t.name} {t.conf:.2f}: 길이 {g.length:.0f}, 잡을 폭 {g.width:.0f}, 높이 {t.table.height:.0f}mm, "
            f"비율 {g.ratio:.2f}, 벌림 {g.open_to:.0f} -> 오므림 {g.close_to:.0f}mm")


class Camera(rd.Camera):
    K = None

    def _info(self, m):
        super()._info(m)
        self.K = np.array(m.k, float).reshape(3, 3)


def live(finder):
    cam, last, shown, raw = Camera(), 0, None, None
    out = os.path.abspath(time.strftime("grasp_%m%d_%H%M%S"))
    saved, told = 0, time.monotonic()
    log.info("카메라를 기다리는 중...")
    try:
        while True:
            f = cam.frame()
            if f and f[0] != last and cam.K is not None:
                last, bgr, depth = f
                tools = finder.find(bgr, depth, cam.K)
                raw, shown, told = (bgr, depth), draw(bgr, tools), time.monotonic()
                view = shown.copy()
                rd.text(view, f"saved {saved}   Space:save  q:quit", (12, view.shape[0] - 20))
                cv2.imshow(WINDOW, view)
            elif time.monotonic() - told > 5:
                told = time.monotonic()
                log.warning("카메라 영상이 오지 않습니다. 다른 터미널에서 realsense가 켜져 있는지 확인하세요.")
            if shown is None:
                time.sleep(0.02)
                continue
            k = cv2.waitKey(5) & 0xFF
            if k == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord(" "):
                saved += 1
                pictures = {"images": raw[0], "depth": raw[1], "view": shown}
                for sub, img in pictures.items():
                    if img is not None:
                        os.makedirs(os.path.join(out, sub), exist_ok=True)
                        cv2.imwrite(os.path.join(out, sub, f"{saved:03d}.png"), img)
                for t in tools:
                    log.info(f"{saved:03d} {line(t)}")
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        cam.close()
    if saved:
        log.info(f"{saved}장을 저장했습니다: {out}")


def from_files(finder, folder, out):
    files = sorted(glob.glob(os.path.join(folder, "images", "*.png")))
    if not files:
        sys.exit(f"사진이 없습니다: {folder}/images")
    os.makedirs(out, exist_ok=True)
    for p in files:
        bgr, depth = cv2.imread(p), cv2.imread(os.path.join(folder, "depth", os.path.basename(p)), cv2.IMREAD_UNCHANGED)
        h, w = bgr.shape[:2]
        tools = finder.find(bgr, depth, np.array([[FX * w, 0, w / 2], [0, FX * w, h / 2], [0, 0, 1.0]]))
        for t in tools:
            log.info(f"{os.path.basename(p)} {line(t)}")
        if tools:
            cv2.imwrite(os.path.join(out, os.path.basename(p)), draw(bgr, tools))
    log.info(f"그림: {out}")


def main():
    ap = argparse.ArgumentParser(description="공구를 잡을 점을 화면에 그린다. 로봇은 움직이지 않는다")
    ap.add_argument("--tool", help="이 공구만 그린다. 예: hammer")
    ap.add_argument("--ratio", type=float, help="머리 끝에서 길이의 몇 배 되는 곳을 잡을지(0~1). 없으면 머리 바로 옆")
    ap.add_argument("--flat", type=float, metavar="mm", help="깊이를 쓰지 않고 카메라와 책상 사이의 거리를 직접 준다. 손은 알아채지 못한다")
    ap.add_argument("--images", metavar="폴더", help="카메라 대신 images와 depth가 든 폴더로 확인")
    ap.add_argument("--out", default="/tmp/grasp_view", help="--images의 그림을 남길 폴더")
    a = ap.parse_args()
    folder, out = a.images and os.path.abspath(a.images), os.path.abspath(a.out)
    os.chdir(rd.MODEL_DIR)
    if not os.path.exists(MODEL):
        sys.exit(f"{rd.MODEL_DIR}에 {MODEL}이 없습니다. GT_MODEL_DIR을 확인하세요.")
    finder = Finder(a.tool, a.ratio, a.flat)
    from_files(finder, folder, out) if folder else live(finder)


if __name__ == "__main__":
    main()
