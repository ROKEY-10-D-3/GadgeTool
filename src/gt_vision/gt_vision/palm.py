"""웹캠으로 내민 손을 본다. python3 -m gt_vision.palm --camera 0 [--z 60]"""
import argparse
from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np

from gt_vision.coordinate_transform import BadCalibration, Webcam, default_file

ROOTS = [5, 9, 13, 17]
STATUS = {"ready": "준비됨", "no hand": "손 없음", "multiple hands": "손이 둘 이상",
          "back": "손바닥이 안 보임", "folded": "손가락 접힘", "moving": "움직임", "waiting": "그대로 계세요"}


@dataclass
class Palm:
    pixels: np.ndarray
    side: str
    center: np.ndarray
    direction: np.ndarray
    width: float
    opened: bool
    facing: bool
    axes: np.ndarray = None    # 카메라에서 본 손 좌표축(열이 X, Y, Z). 3D 점이 없으면 None

    def xy(self, camera, z, size):
        if camera is not None and z is not None:
            point = camera.to_world([self.center], z=z, size=size)[0]
            if np.isfinite(point).all():
                return point


def _opened(points, limit):
    """손가락마다 이웃한 마디 사이의 굽은 각을 더한다."""
    bones = np.diff(points[5:].reshape(4, 4, -1), axis=1)
    lengths = np.linalg.norm(bones, axis=2, keepdims=True)
    if np.any(lengths == 0):
        return False
    bones /= lengths
    cos = (bones[:, :-1] * bones[:, 1:]).sum(2)
    bends = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return bool(np.all(bends.sum(1) <= limit + 1e-9))


def palm_axes(points3d, right=True):
    """손 좌표축(열이 X, Y, Z). X는 손목에서 손끝 쪽, Z는 손바닥에서 나오는 쪽, Y는 오른손이면 새끼 쪽.
    카메라 좌표(오른쪽 x, 아래 y, 앞 z)로 준다. 쥐는 공구의 긴 방향은 Y에 가깝다."""
    p = np.asarray(points3d, float)
    x = p[ROOTS].mean(0) - p[0]
    y = (p[17] - p[5]) * (1 if right else -1)
    z = np.cross(x, y)
    if min(np.linalg.norm(x), np.linalg.norm(z)) < 1e-9:
        return None
    x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
    return np.column_stack([x, np.cross(z, x), z])


def analyze(pixels, side, points3d=None, mirrored=False, limit=60):
    """side는 사람 기준 Left/Right. 픽셀은 오른쪽이 +x, 아래가 +y. 3D는 굽힘을 볼 때만 쓴다."""
    p = np.asarray(pixels, float)
    center = (p[0] + p[ROOTS].mean(0)) / 2      # 손목과 손가락 뿌리의 한가운데
    across = p[17] - p[5]
    width = np.linalg.norm(across)
    forward = p[ROOTS].mean(0) - p[0]
    # 거울상이 아닌 오른손 손바닥은 손끝이 위일 때 검지가 새끼보다 오른쪽이다.
    area = across[0] * forward[1] - across[1] * forward[0]
    facing = side in ("Left", "Right") and (area if (side == "Right") != mirrored else -area) > 0

    fingers = p[8::4] - p[ROOTS]
    direction = fingers.mean(0)
    direction /= max(np.linalg.norm(direction), 1e-9)

    q = p if points3d is None else np.asarray(points3d, float)
    axes = None if points3d is None else palm_axes(q, (side == "Right") != mirrored)
    return Palm(p, side, center, direction, width, _opened(q, limit), bool(facing), axes)


class Stability:
    def __init__(self, seconds=0.7, ratio=0.15):
        self.seconds, self.ratio = seconds, ratio
        self.history = deque()
        self.since = None

    def update(self, hands, now):
        """(준비됨, 상태). now는 초. 조금씩 밀리는 손도 찾도록 구간 안의 모든 가운데와 비교한다."""
        h = self.history
        if len(hands) != 1:
            h.clear()
            return False, "multiple hands" if hands else "no hand"
        hand = hands[0]
        if not hand.facing or not hand.opened:
            h.clear()
            return False, "back" if not hand.facing else "folded"

        if h and (now < h[-1][0] or h[-1][1].side != hand.side):
            h.clear()
        tol = math.ulp(now)  # 경계 시각의 덧셈 오차만 허용한다.
        while h and h[0][0] + self.seconds < now - tol:
            h.popleft()
        moved = any(np.linalg.norm(hand.center - old.center) > self.ratio * min(hand.width, old.width)
                    for _, old in h)
        if moved:
            h.clear()
        if not h:
            self.since = now
        h.append((now, hand))
        if moved:
            return False, "moving"
        ready = now + tol >= self.since + self.seconds
        return ready, "ready" if ready else "waiting"


def model_path(model=None):
    path = Path(model or os.getenv("GT_HAND_MODEL") or "~/gadgetool_data/hand_landmarker.task").expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{path}이 없습니다. 아래 파일을 받아 --model로 지정하세요.\n"
                                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                                "hand_landmarker/float16/1/hand_landmarker.task")
    return path


def detect(detector, frame, mirrored=False):
    import mediapipe as mp

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    height, width = frame.shape[:2]
    hands = []
    for i, landmarks in enumerate(result.hand_landmarks):
        pixels = [(p.x * width, p.y * height) for p in landmarks]
        # MediaPipe 1.4.0 HandLandmarkerResult 문서에 따르면 사람 기준 좌우이며 거울상에서는 반대다.
        side = result.handedness[i][0].category_name
        if mirrored:
            side = {"Left": "Right", "Right": "Left"}.get(side, side)
        xyz = None
        if i < len(result.hand_world_landmarks):
            xyz = [(p.x, p.y, p.z) for p in result.hand_world_landmarks[i]]
        hands.append(analyze(pixels, side, xyz, mirrored))
    return hands


def draw(frame, hand):
    p = np.int32(hand.pixels)
    for line in [[0, 5, 9, 13, 17, 0], [1, 5], [0, 1, 2, 3, 4]] + [list(range(i, i + 4)) for i in ROOTS]:
        cv2.polylines(frame, [p[line]], False, (255, 190, 0), 2)
    center = tuple(np.int32(hand.center))
    if hand.axes is not None:      # X 빨강, Y 초록, Z 파랑. 먼 축부터 그린다
        for i in np.argsort(-hand.axes[2]):
            color = [(0, 0, 255), (0, 200, 0), (255, 0, 0)][i]
            tip = tuple(np.int32(hand.center + hand.axes[:2, i] * hand.width))
            cv2.arrowedLine(frame, center, tip, color, 4, cv2.LINE_AA, tipLength=0.15)
            cv2.putText(frame, "XYZ"[i], (tip[0] + 6, tip[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.circle(frame, center, 5, (255, 255, 255), -1)


def load_camera(log):
    try:
        cam = Webcam.load()
        if cam.K is None or cam.dist is None or cam.pose is None:
            raise BadCalibration("렌즈 값이나 카메라 자세가 없습니다.")
        if (len(cam.size) != 2 or min(cam.size) <= 0 or cam.H.shape != (3, 3)
                or cam.K.shape != (3, 3) or cam.K[0, 0] <= 0 or cam.K[1, 1] <= 0
                or cam.pose.shape != (4, 4) or cam.dist.size not in (4, 5, 8, 12, 14)
                or not all(np.isfinite(v).all() for v in (cam.size, cam.z, cam.H, cam.K, cam.dist, cam.pose))):
            raise BadCalibration("보정 값이 잘못됐습니다.")
        R = cam.pose[:3, :3]
        if (not np.allclose(cam.pose[3], [0, 0, 0, 1])
                or not np.allclose(R.T @ R, np.eye(3)) or np.linalg.det(R) < 0):
            raise BadCalibration("카메라 자세가 잘못됐습니다.")
        return cam
    except (BadCalibration, OSError, ValueError, KeyError, TypeError, OverflowError, np.linalg.LinAlgError) as e:
        log.warning(f"webcam.json을 쓸 수 없어 픽셀만 표시합니다. {e}")
        return None


def main():
    from rclpy.logging import get_logger

    log = get_logger("palm")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model")
    parser.add_argument("--z", type=float, help="손바닥의 베이스 높이(mm)")
    args = parser.parse_args()
    try:
        path = model_path(args.model)
        import mediapipe as mp
    except (FileNotFoundError, ImportError) as e:
        log.error(str(e))
        return 1

    camera = load_camera(log) if args.z is not None and os.path.isfile(default_file()) else None
    font = None
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 22, index=1)
    except (ImportError, OSError):
        pass
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(path)), num_hands=2)
    stable = Stability()
    cap = cv2.VideoCapture(args.camera)
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            last = time.monotonic()
            while True:
                ok, frame = cap.read()
                if not ok:
                    log.error("웹캠 영상을 읽지 못했습니다.")
                    return 1
                hands = detect(detector, frame)
                now = time.monotonic()
                ready, status = stable.update(hands, now)
                info = f"{1 / max(now - last, 1e-6):.1f} FPS"
                last = now
                for hand in hands:
                    draw(frame, hand)
                if len(hands) == 1:
                    if hands[0].axes is not None:
                        info += f"   기울기 {math.degrees(math.acos(np.clip(-hands[0].axes[2, 2], -1, 1))):.0f}도"
                    try:
                        xy = hands[0].xy(camera, args.z, frame.shape[1::-1])
                    except (BadCalibration, cv2.error, np.linalg.LinAlgError) as e:
                        log.warning(f"좌표를 바꿀 수 없어 픽셀만 표시합니다. {e}")
                        camera = xy = None
                    if xy is None:
                        u, v = hands[0].center
                        info += f"   ({u:.0f}, {v:.0f}) px"
                    else:
                        info += f"   XY ({xy[0]:.1f}, {xy[1]:.1f}) mm"
                color = (0, 255, 0) if ready else (0, 180, 255)
                if font:
                    image = Image.fromarray(frame)
                    ImageDraw.Draw(image).text((10, 5), STATUS[status] + "   " + info, font=font,
                                               fill=color, stroke_width=2, stroke_fill="black")
                    frame = np.asarray(image)
                else:
                    cv2.putText(frame, status + "   " + info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                cv2.imshow("palm", frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
