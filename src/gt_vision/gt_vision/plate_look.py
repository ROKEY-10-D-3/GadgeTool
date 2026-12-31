"""사람이 든 판의 각도, 잡아 줄 끝, 손과의 거리를 손목 깊이 카메라로 잰다. 로봇은 움직이지 않는다. 길이는 mm, 각도는 도.
python3 -m gt_vision.plate_look        화면을 보며 잰다. Esc로 끝낸다
손은 따로 배우지 않고 찾는다. 판에 붙어 있으면서 판이 아닌 것을 판을 든 손으로 본다.
잡을 자리 둘레와 로봇이 들어올 길에는 무엇이든 있으면 안 된다. 깊이가 안 나와 모르는 곳도 비었다고 보지 않는다."""
from collections import deque
import time
from typing import NamedTuple

import cv2
import numpy as np

NEAR, FAR = 250.0, 800.0      # 카메라에서 이 거리 안의 것만 본다
STEP = 4                      # 이만큼 건너뛰며 본다
FLAT = 7.0                    # 평면에서 이만큼 벗어나도 판으로 본다. 700mm 앞에서도 잡히게 넉넉히
SHORT, LONG = 110.0, 200.0     # 판의 짧은 변과 긴 변은 이보다 길어야 한다
INSIDE = 30.0                 # 끝에서 이만큼 안쪽을 잡는다
HAND_GAP = 200.0              # 잡을 자리에서 판이 아닌 것까지 이만큼은 떨어져야 한다
WAY, WAY_SIDE = 350.0, 130.0  # 로봇이 들어올 길. 잡을 자리에서 바깥으로 WAY, 옆으로 WAY_SIDE까지 비어야 한다
BLIND = 0.3                   # 잡을 자리 둘레에서 깊이가 안 나온 곳이 이보다 많으면 믿지 않는다
CURVE, FILL = 2.5, 0.6        # 가운데와 가장자리의 높이 차이, 네모를 채운 비율
END, FULL = 0.93, 0.9         # 잡을 끝과 네모 전체는 이만큼 판으로 차 있어야 한다. 판과 같은 높이로 붙은 다른 손을 판으로 보지 않게 한다
RIM_IN, RIM_OUT, THICK = 20.0, 8.0, 45.0      # 판 가장자리에서 안팎으로 이만큼, 뒤로 THICK까지는 판의 두께와 번진 깊이로 본다
SHADOW = 100.0                # 판 뒤는 가려서 안 보인다. 뒤에 보이는 것은 판 뒤로 이만큼 더 이어진다고 본다
SQUARE = 1.2                  # 두 변의 비가 이보다 작으면 손이 있는 쪽으로 긴 방향을 정한다
LOST_S = 0.3                  # 깊이가 이만큼 끊기면 다시 잰다
STILL_S, STILL_DEG, STILL_MM = 0.5, 2.0, 8.0


class PlateError(ValueError):
    """판을 믿고 잴 수 없음."""


class Plate(NamedTuple):
    center: np.ndarray      # 카메라 좌표
    normal: np.ndarray      # 카메라 쪽을 보는 면의 방향
    along: np.ndarray       # 손 쪽 끝에서 잡을 끝으로 가는 방향
    size: tuple             # 긴 변, 짧은 변
    grip: np.ndarray        # 잡을 자리
    gap: float              # 잡을 자리에서 판이 아닌 가장 가까운 것까지
    held: bool              # 판을 든 손이 보인다
    why: str                # 잡으면 안 되는 이유. 비었으면 잡아도 된다
    rms: float
    corners: np.ndarray     # 네 모서리

    @property
    def tilt(self):
        """카메라를 똑바로 볼 때를 0으로 한 기울기"""
        return float(np.degrees(np.arccos(np.clip(-self.normal[2], -1, 1))))

    @property
    def ok(self):
        return not self.why


def cloud(depth, K):
    z = np.asarray(depth, float)[::STEP, ::STEP]
    v, u = np.mgrid[:z.shape[0], :z.shape[1]] * STEP
    return np.dstack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])


def _fit(p):
    c = p.mean(0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][2]
    return (n if n[2] < 0 else -n), c


def _biggest(mask):
    n, label, stat, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return label == 1 + stat[1:, 4].argmax() if n > 1 else np.zeros_like(mask)


def _planes(P, near, count=4):
    """넓은 평면부터 (판 그림, 법선, 가운데). 뒤에 있는 벽이나 몸이 판보다 넓을 수 있어 차례로 본다"""
    left, rng = near.copy(), np.random.default_rng(0)
    for _ in range(count):
        p = P[left]
        if len(p) < 400:
            return
        a, b, c = p[rng.integers(len(p), size=(150, 3))].transpose(1, 0, 2)
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n, axis=1)
        n, a = n[size > 1e3] / size[size > 1e3, None], a[size > 1e3]
        if not len(n):
            return
        q = p[::max(1, len(p) // 3000)]
        best = (np.abs(q @ n.T - (n * a).sum(1)) < FLAT).sum(0).argmax()
        n, c = n[best], a[best]
        for _ in range(3):
            on = _biggest(cv2.medianBlur((left & (np.abs((P - c) @ n) < FLAT)).astype(np.uint8), 5) > 0) & left
            if on.sum() < 300:
                break
            n, c = _fit(P[on])
        if on.sum() < 300:
            left &= np.abs((P - c) @ n) >= FLAT
            continue
        yield on, n, c
        left &= ~(cv2.dilate(on.astype(np.uint8), np.ones((3, 3))) > 0)


def look(depth, K, keep=None):
    """깊이 한 장(mm) -> Plate. keep은 볼 자리만 참인 그림(책상을 뺄 때 쓴다). 판이 없으면 PlateError"""
    K = np.asarray(K, float)
    P = cloud(depth, K)
    near = (P[..., 2] > NEAR) & (P[..., 2] < FAR)
    use = near if keep is None else near & keep[::STEP, ::STEP]
    if use.sum() < 400:
        raise PlateError("가까이에 판이 없습니다")
    said, found = "평평한 면이 없습니다", None
    for on, n, c in _planes(P, use):
        try:
            plate = _measure(P, near, on, n, c, K)
        except PlateError as e:
            said = str(e) if "밖" in str(e) or "없" in said else said
            continue
        if found is None or (plate.held, plate.size[0] * plate.size[1]) > (found.held, found.size[0] * found.size[1]):      # 손등도 평평하다. 넓은 쪽이 판이다
            found = plate
    if found is None:
        raise PlateError(said)
    return found


def _measure(P, near, on, n, c, K):
    if on[[0, -1]].any() or on[:, [0, -1]].any():
        raise PlateError("판이 화면 밖으로 나갔습니다")
    x = np.cross(n, [0, 1, 0] if abs(n[1]) < 0.9 else [1, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    on = cv2.medianBlur(on.astype(np.uint8), 5)                                          # 깊이가 빈 점을 메운다
    on = _biggest((cv2.morphologyEx(on, cv2.MORPH_OPEN, np.ones((5, 5))) > 0) & near)    # 판과 같은 높이의 손가락을 떼어 낸다
    if on.sum() < 300:
        raise PlateError("평평한 면이 너무 작습니다")
    flat = (P[on] - c) @ np.column_stack([x, y])
    mid, (w, h), deg = cv2.minAreaRect(flat.astype(np.float32))
    t = np.radians(deg if w >= h else deg + 90)
    long, short = max(w, h), min(w, h)
    if long < LONG or short < SHORT:
        raise PlateError(f"판이 작습니다 ({long:.0f} x {short:.0f}mm)")
    ax, ay = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
    center = c + x * mid[0] + y * mid[1]
    d = P - center
    u, v, k = d @ ax, d @ ay, d @ n
    middle = on & (np.abs(u) < long / 4) & (np.abs(v) < short / 4)
    edge = on & ((np.abs(u) > long * 0.4) | (np.abs(v) > short * 0.4))
    if middle.sum() > 20 and edge.sum() > 20 and abs(np.median(k[middle]) - np.median(k[edge])) > CURVE:
        raise PlateError("평평하지 않습니다")
    inside = (np.abs(u) < long / 2 + 8) & (np.abs(v) < short / 2 + 8) & (np.abs(k) < 2 * FLAT)
    rim = np.maximum(np.abs(u) - long / 2, np.abs(v) - short / 2)
    inside |= (rim > -RIM_IN) & (rim < RIM_OUT) & (k < 0) & (k > -THICK)
    hull = cv2.contourArea(cv2.convexHull(flat.astype(np.float32)))
    if hull < FILL * long * short:
        raise PlateError("네모난 판이 아닙니다")
    other = cv2.morphologyEx(((P[..., 2] > 0) & ~on & ~inside).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))) > 0      # 흩어진 점은 뺀다
    touch = other & (np.abs(u) < long / 2 + 60) & (np.abs(v) < short / 2 + 60) & (np.abs(k) < 90)
    held = touch.sum() >= 12
    if held and long < SQUARE * short and abs(np.median(v[touch])) / short > abs(np.median(u[touch])) / long:
        ax, ay, u, v, long, short = ay, -ax, v, -u, short, long
    if held and np.median(u[touch]) > 0:
        ax, ay, u, v = -ax, -ay, -u, -v
    grip = center + ax * (long / 2 - INSIDE)
    vv, uu = np.mgrid[:P.shape[0], :P.shape[1]] * STEP
    side = np.hypot(u - long / 2 + INSIDE, v)
    far = np.hypot(np.where(k < 0, np.maximum(side - SHADOW, 0), side), k)[other]
    ray = np.dstack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones(uu.shape)])
    q = ray * ((n @ center) / (ray @ n))[..., None] - center          # 깊이가 없어도 판 위 어디인지 안다
    face = (np.abs(q @ ax) < long / 2 - 8) & (np.abs(q @ ay) < short / 2 - 8)
    end = face & (q @ ax > long / 2 - 60)
    full = cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5))) > 0          # 흩어진 빈 점은 메운다
    seen = face & ~(other & (k > 0)) & (P[..., 2] > 0)                                                     # 손에 가린 곳은 뺀다
    gap = float(np.partition(far, 5)[5]) if len(far) > 5 else float("inf")      # 튄 점 몇 개만 버린다. 비율로 버리면 배경이 넓을 때 손까지 버린다
    way = other & (u > long / 2) & (u < long / 2 + WAY) & (np.hypot(v, k) < WAY_SIDE)
    g = K @ grip / grip[2]
    ring = np.hypot(uu - g[0], vv - g[1]) < 100 * K[0, 0] / grip[2]
    why = ("판을 든 손이 안 보입니다" if not held else "잡을 자리 가까이에 무언가 있습니다" if gap < HAND_GAP
           else "로봇이 들어올 길에 무언가 있습니다" if way.sum() >= 12
           else "잡을 자리가 화면 끝에 있습니다" if ring[[0, -1]].any() or ring[:, [0, -1]].any()
           else "잡을 끝이 네모나지 않습니다" if not end.any() or full[end].mean() < END or full[seen].mean() < FULL
           else "잡을 자리 둘레의 깊이가 안 나옵니다" if (P[..., 2][ring] <= 0).mean() > BLIND else "")
    rms = float(np.sqrt((((P[on] - c) @ n) ** 2).mean()))
    corners = np.array([center + ax * i * long / 2 + ay * j * short / 2 for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
    return Plate(center, n, ax, (float(long), float(short)), grip, gap, bool(held), why, rms, corners)


def turn(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


class Still:
    """0.5초 동안 가만히 있었는지 보고, 그동안 잰 값의 가운데를 돌려준다."""

    def __init__(self):
        self.old = deque()

    def update(self, plate, now):
        if plate is None or (self.old and now - self.old[-1][0] > LOST_S) or any(turn(p.normal, plate.normal) > STILL_DEG or turn(p.along, plate.along) > STILL_DEG
                                or np.linalg.norm(p.grip - plate.grip) > STILL_MM for _, p in self.old):
            self.old.clear()
        if plate is None:
            return None
        self.old.append((now, plate))
        if now - self.old[0][0] < STILL_S or len(self.old) < 4:
            return None
        while now - self.old[0][0] > 2 * STILL_S:
            self.old.popleft()
        m = [np.median([getattr(p, k) for _, p in self.old], axis=0) for k in ("center", "normal", "along", "grip")]
        return plate._replace(center=m[0], normal=m[1] / np.linalg.norm(m[1]), along=m[2] / np.linalg.norm(m[2]), grip=m[3],
                              gap=min(p.gap for _, p in self.old), why=next((p.why for _, p in self.old if p.why), ""))


def draw(im, plate, K, ready):
    def px(p):
        return tuple(int(i) for i in (K @ p)[:2] / p[2])
    color = (0, 200, 0) if ready and plate.ok else (0, 170, 255)
    cv2.polylines(im, [np.int32([px(p) for p in plate.corners])], True, color, 3)
    cv2.arrowedLine(im, px(plate.center), px(plate.center + plate.normal * 80), (255, 0, 0), 3)
    cv2.circle(im, px(plate.grip), 12, (0, 0, 255), 3)


def millimeters(m):
    """깊이 토픽 -> mm 그림. 드라이버 설정에 따라 mm 정수나 m 실수로 온다"""
    if m.encoding in ("16UC1", "mono16"):
        return np.frombuffer(m.data, np.uint16).reshape(m.height, -1)[:, :m.width]
    if m.encoding == "32FC1":
        return np.nan_to_num(np.frombuffer(m.data, np.float32).reshape(m.height, -1)[:, :m.width], posinf=0, neginf=0) * 1000
    raise ValueError(f"모르는 깊이 형식입니다: {m.encoding}")


def main():
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image
    rclpy.init()
    node, got = rclpy.create_node("plate_look"), {}
    log = node.get_logger()
    for key, kind, topic in (("info", CameraInfo, "color/camera_info"), ("color", Image, "color/image_raw"),
                             ("depth", Image, "aligned_depth_to_color/image_raw")):
        node.create_subscription(kind, "/camera/" + topic, lambda m, k=key: got.__setitem__(k, m), qos_profile_sensor_data)
    still, seen, said, came = Still(), None, 0.0, time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if len(got) < 3 or got["depth"].header.stamp == seen:
                if time.monotonic() - came > LOST_S:          # 옛 화면을 그대로 두면 아직 잡아도 되는 줄 안다
                    still.update(None, 0)
                    cv2.imshow("plate_look", np.zeros((720, 1280, 3), np.uint8))
                    if time.monotonic() - said > 1:
                        said = time.monotonic()
                        log.warning("깊이가 안 들어옵니다")
                if cv2.waitKey(1) == 27:
                    break
                continue
            came = time.monotonic()
            c, m, seen = got["color"], got["depth"], got["depth"].header.stamp
            K = np.array(got["info"].k).reshape(3, 3)
            depth = millimeters(m)
            im = np.frombuffer(c.data, np.uint8).reshape(c.height, c.width, 3)
            im = (im[..., ::-1] if c.encoding == "rgb8" else im).copy()
            t = time.monotonic()
            try:
                plate, text = look(depth, K), ""
            except PlateError as e:
                plate, text = None, str(e)
            ms, now = (time.monotonic() - t) * 1000, time.monotonic()
            done = still.update(plate, now)
            if plate is not None:
                draw(im, plate, K, done is not None)
            if now - said > 1:
                said = now
                p = done or plate
                log.info(text or f"{'멈춤' if done else '움직임'} 기울기 {p.tilt:.1f}도, 크기 {p.size[0]:.0f}x{p.size[1]:.0f}, "
                         f"빈 거리 {p.gap:.0f}, {'잡아도 됨' if done and done.ok else p.why or '아직'} ({ms:.0f}ms)")
            cv2.imshow("plate_look", im)
            if cv2.waitKey(1) == 27:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
