"""손바닥 안쪽의 깊이로 베이스에서 본 자세를 구한다. 길이는 mm, 각도는 도."""
from typing import NamedTuple

import cv2
import numpy as np

MIN_POINTS = 40
MAX_ERROR = 8.0             # 깊이가 평면에서 이만큼 넘게 벗어나면 버린다
MAX_RMS = 3.0              # 평면까지 수직 거리의 제곱평균제곱근


class PalmError(ValueError):
    """손바닥 자세를 정할 수 없음."""


class PalmPose(NamedTuple):
    center: np.ndarray
    normal: np.ndarray
    finger: np.ndarray
    handles: tuple
    tilt_deg: float
    count: int
    rms_mm: float


def _unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-8:
        raise PalmError('손바닥 방향을 정할 수 없음')
    return v / length


def yaw_deg(direction):
    """베이스 +X에서 +Y 쪽으로 잰 자루의 회전각(-180~180)."""
    x, y = _unit(np.asarray(direction[:2], float))
    return np.degrees(np.arctan2(y, x))


def _pose(center, normal, finger, handle, count, rms):
    def along(v):
        return _unit(v - (v @ normal) * normal)

    h = along(handle)
    tilt = np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1)))
    return PalmPose(center, normal, along(finger), (h, -h), tilt, count, rms)


def _plane(points):
    """세 점씩 뽑아 깊이가 맞는 점이 가장 많은 평면을 찾는다. 평면식은 X @ p = 1."""
    if len(points) < MIN_POINTS:
        raise PalmError('손바닥 깊이 점 부족')
    sample = points[np.random.default_rng(0).integers(len(points), size=(64, 3))]
    a, b, c = sample.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    offsets = (normals * a).sum(1)
    valid = np.abs(offsets) > 1e-6
    if not valid.any():
        raise PalmError('손바닥 깊이 점이 한 줄에 있음')
    planes = normals[valid] / offsets[valid, None]
    z = points[:, 2]
    # 시선 방향의 오차로 골라야 깊이가 제멋대로인 점들을 수직면으로 잘못 맞추지 않는다.
    check = points[::1 + len(points) // 2000]
    errors = np.abs(check @ planes.T - 1) * check[:, 2:3]
    p = planes[(errors <= MAX_ERROR).sum(0).argmax()]
    for _ in range(2):
        used = points[np.abs(points @ p - 1) * z <= MAX_ERROR]
        if len(used) < MIN_POINTS or len(used) < len(points) / 2:
            raise PalmError('손바닥 평면에 맞는 점 부족 또는 깊이 흩어짐이 큼')
        p, _, rank, _ = np.linalg.lstsq(used, np.ones(len(used)), rcond=None)
        if rank < 3:
            raise PalmError('손바닥 평면을 정할 수 없음')
    rms = np.sqrt(np.mean((used @ p - 1) ** 2)) / np.linalg.norm(p)
    if rms > MAX_RMS:
        raise PalmError(f'손바닥 깊이 흩어짐이 큼 ({rms:.1f}mm)')
    return p, len(used), rms


def estimate_palm(landmarks, depth, K, T, slant_deg=15):
    """MediaPipe 순서의 픽셀 21개, 컬러에 맞춘 깊이, 카메라 행렬, 베이스에서 본 카메라 T."""
    uv = np.asarray(landmarks, float)
    if uv.shape != (21, 2) or not np.isfinite(uv).all():
        raise PalmError('손의 픽셀 좌표 21개가 필요함')
    palm = uv[[0, 5, 9, 13, 17]]
    inside = palm.mean(0) + 0.85 * (palm - palm.mean(0))
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(inside).astype(np.int32)], 1)
    y, x = np.nonzero(mask)
    z = depth[y, x].astype(float)
    good = np.flatnonzero(np.isfinite(z) & (z > 0))
    # 깊이가 뚜렷이 갈리면 유효점의 1/4 이상인 가장 가까운 무리를 쓴다.
    order = good[np.argsort(z[good])]
    gaps = np.flatnonzero(np.diff(z[order]) > 2 * MAX_ERROR) + 1
    for group in np.split(order, gaps):
        if len(group) >= len(good) / 4:
            good = group
            break
    else:
        raise PalmError('손바닥 깊이 흩어짐이 큼')
    inv = np.linalg.inv(K)
    rays = np.c_[x[good], y[good], np.ones(len(good))] @ inv.T
    p, count, rms = _plane(rays * z[good, None])

    # 손목과 뿌리 자체에 깊이가 없어도 시선과 평면의 교점은 구할 수 있다.
    rays = np.c_[palm, np.ones(5)] @ inv.T
    if np.any(rays @ p <= 0):
        raise PalmError('손바닥 평면이 카메라 뒤에 있음')
    hand = rays / (rays @ p)[:, None]
    center = (hand[0] + hand[1:].mean(0)) / 2
    if not 280 <= round(center[2], 6) <= 900:
        raise PalmError(f'손바닥 깊이가 280~900mm 밖임 ({center[2]:.1f}mm)')
    R = T[:3, :3]
    normal = -_unit(R @ p)
    finger = R @ (hand[2] - hand[0])
    across = R @ (hand[4] - hand[1])
    # 검지에서 새끼 쪽으로 잇고, 카메라를 향한 법선을 축으로 돌린다.
    a = np.radians(slant_deg)
    handle = np.cos(a) * across + np.sin(a) * np.cross(normal, across)
    return _pose(R @ center + T[:3, 3], normal, finger, handle, count, rms)


class PalmFilter:
    """시각은 초. 새 측정이 없으면 update에 시각만 준다."""

    def __init__(self, timeout=0.3, alpha=0.35, jump_mm=60, jump_deg=45):
        self.timeout = timeout
        self.alpha = alpha
        self.jump_mm = jump_mm
        self.min_dot = np.cos(np.radians(jump_deg))
        self.pose = None
        self.time = None
        self.last_stamp = None
        self.last_raw = None

    def update(self, stamp, pose=None):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return self.pose
        self.last_stamp = stamp
        if self.time is not None and stamp > self.time + self.timeout:
            self.pose = None
        old = self.pose
        if pose is None:
            return old
        result = pose
        if old is not None:
            def pairs(prev):
                return [(prev.normal, pose.normal), (prev.finger, pose.finger),
                        (prev.handles[0], pose.handles[0])]

            # 튐은 직전 채택한 측정값과 비교한다.
            if (np.linalg.norm(pose.center - self.last_raw.center) > self.jump_mm
                    or any(a @ b < self.min_dot for a, b in pairs(self.last_raw))):
                return old

            def mix(a, b):
                return a + self.alpha * (b - a)

            normal, finger, handle = [mix(a, b) for a, b in pairs(old)]
            result = _pose(mix(old.center, pose.center), _unit(normal), finger, handle,
                           pose.count, pose.rms_mm)
        self.time = stamp
        self.last_raw = pose
        self.pose = result
        return result
