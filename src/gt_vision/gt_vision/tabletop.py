"""깊이로 작업대 평면을 찾고, 그보다 높은 덩어리를 물체로 나눈다. ROS 없이 동작한다.

물체 이름은 맞히지 않는다. 카메라가 작업대를 비스듬히 보아도 되지만,
화면에서 가장 넓은 평면이 작업대라고 가정한다.
길이는 모두 m이고, 좌표는 카메라 기준(x 오른쪽, y 아래, z 앞)이다.
"""
from dataclasses import dataclass

import cv2
import numpy as np

# 실기 전 임시값
MIN_HEIGHT = 0.005  # 물체가 되려면 적어도 한 곳은 작업대보다 이만큼 높아야 한다
GROW_RATIO = 0.5  # 그런 곳에 이어진 부분은 MIN_HEIGHT의 이 비율까지 물체에 넣는다
MAX_HEIGHT = 0.20  # 이보다 높은 것(로봇 팔 등)은 물체로 보지 않는다
PLANE_TOLERANCE = 0.004  # 이 거리 안의 점을 작업대로 본다
MIN_TABLE_RATIO = 0.3  # 깊이가 있는 점 중 작업대여야 하는 비율
MIN_VALID_POINTS = 1000  # 평면을 찾는 데 필요한 깊이 점 수
MIN_AREA = 0.0004  # 이보다 작은 덩어리는 버린다 (2 cm x 2 cm)
RANSAC_SAMPLES = 4000  # 평면 후보를 시험할 점 수
RANSAC_ITERATIONS = 200


class TableError(Exception):
    """작업대 평면을 정할 수 없음."""


@dataclass(frozen=True)
class TableObject:
    mask: np.ndarray  # (H, W) bool
    area: float  # 윗면 넓이, m^2
    height: float  # 작업대에서 가장 높은 곳 (95번째 백분위)
    center: np.ndarray  # 윗면 점들의 평균 (3,)
    bbox: tuple  # 픽셀 (u0, v0, u1, v1), u1과 v1은 포함하지 않음
    touches_border: bool  # 화면 가장자리에 닿음. 잘렸을 수 있다


@dataclass(frozen=True)
class TableScene:
    normal: np.ndarray  # 작업대 법선, 카메라 쪽을 향하는 단위벡터 (3,)
    offset: float  # 카메라에서 작업대까지 수직 거리. 평면은 normal @ X + offset = 0
    inlier_ratio: float  # 깊이가 있는 점 중 작업대로 본 비율
    height: np.ndarray  # (H, W) 작업대에서의 높이. 깊이가 없으면 NaN
    objects: tuple  # TableObject, 넓은 것부터


def segment_tabletop(depth, fx, fy, cx, cy, min_height=MIN_HEIGHT, seed=0):
    """depth는 (H, W) 깊이(m). 빈 깊이는 0 또는 NaN."""
    depth = np.asarray(depth, dtype=float)
    if depth.ndim != 2:
        raise ValueError('depth는 2차원 배열이어야 한다')
    valid = np.isfinite(depth) & (depth > 0)
    if valid.sum() < MIN_VALID_POINTS:
        raise TableError('깊이값이 부족함')

    rays = _rays(depth.shape, fx, fy, cx, cy)
    points = rays[valid] * depth[valid, None]
    normal, offset, inliers = _fit_plane(points, np.random.default_rng(seed))
    ratio = inliers.mean()
    if ratio < MIN_TABLE_RATIO:
        raise TableError(f'작업대 평면을 찾지 못함 (작업대 비율 {ratio:.2f})')

    height = np.full(depth.shape, np.nan)
    height[valid] = points @ normal + offset

    # 높은 곳을 씨앗으로, 이어진 낮은 곳까지 넓힌다. 드라이버 축처럼 얇은 부분이
    # 잡음 때문에 끊기지 않게 하고, 씨앗이 없는 잡음 덩어리는 버린다.
    with np.errstate(invalid='ignore'):
        low = (height > min_height * GROW_RATIO) & (height < MAX_HEIGHT)
        strong = (height > min_height) & (height < MAX_HEIGHT)
    low = _fill_depth_holes(low, valid)
    low = cv2.morphologyEx(low.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(low, connectivity=8)
    seeded = np.zeros(count, bool)
    seeded[np.unique(labels[strong & (low > 0)])] = True
    seeded[0] = False
    mask = seeded[labels].astype(np.uint8)

    # 픽셀 하나가 작업대와 나란한 면에서 차지하는 넓이: z^2 / (fx fy |n·r|)
    pixel_area = np.zeros(depth.shape)
    pixel_area[valid] = depth[valid] ** 2 / (fx * fy * np.abs(rays[valid] @ normal))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    h, w = depth.shape
    objects = []
    for label in range(1, count):
        part = labels == label
        seen = part & valid
        if not seen.any():
            continue
        area = pixel_area[seen].sum() * part.sum() / seen.sum()  # 빈 깊이 칸도 넓이에 넣는다
        if area < MIN_AREA:
            continue
        u0, v0, bw, bh = stats[label, :4]
        objects.append(TableObject(
            mask=part,
            area=float(area),
            height=float(np.percentile(height[seen], 95)),
            center=(rays[seen] * depth[seen, None]).mean(axis=0),
            bbox=(int(u0), int(v0), int(u0 + bw), int(v0 + bh)),
            touches_border=bool(u0 == 0 or v0 == 0 or u0 + bw == w or v0 + bh == h),
        ))
    objects.sort(key=lambda o: o.area, reverse=True)
    return TableScene(normal, float(offset), float(ratio), height, tuple(objects))


def _rays(shape, fx, fy, cx, cy):
    """픽셀마다 깊이 1 m에 해당하는 방향 (H, W, 3)."""
    v, u = np.mgrid[0:shape[0], 0:shape[1]]
    return np.dstack(((u - cx) / fx, (v - cy) / fy, np.ones(shape)))


def _fit_plane(points, rng):
    """RANSAC으로 가장 많은 점을 지나는 평면을 고르고, 그 점들로 다시 맞춘다."""
    sample = points[rng.choice(len(points), min(len(points), RANSAC_SAMPLES), replace=False)]
    picks = sample[rng.integers(0, len(sample), (RANSAC_ITERATIONS, 3))]
    normals = np.cross(picks[:, 1] - picks[:, 0], picks[:, 2] - picks[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-9
    if not good.any():
        raise TableError('작업대 평면을 찾지 못함 (점이 한 줄에 있음)')
    normals = normals[good] / lengths[good, None]
    offsets = -np.einsum('ij,ij->i', normals, picks[good, 0])
    votes = (np.abs(sample @ normals.T + offsets) < PLANE_TOLERANCE).sum(axis=0)
    normal, offset = normals[votes.argmax()], offsets[votes.argmax()]

    for _ in range(2):
        inliers = np.abs(points @ normal + offset) < PLANE_TOLERANCE
        chosen = points[inliers]
        middle = chosen.mean(axis=0)
        normal = np.linalg.svd(chosen - middle, full_matrices=False)[2][-1]
        offset = -normal @ middle
    if offset < 0:  # 카메라(원점) 쪽이 높이 +가 되도록
        normal, offset = -normal, -offset
    return normal, offset, np.abs(points @ normal + offset) < PLANE_TOLERANCE


def _fill_depth_holes(mask, valid):
    """물체 안쪽에 깊이가 비어서 생긴 구멍만 메운다. 작업대가 보이는 구멍은 그대로 둔다."""
    count, labels = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=4)
    size = np.bincount(labels.ravel(), minlength=count)
    empty = np.bincount(labels.ravel(), weights=(~valid).ravel(), minlength=count)
    border = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
    fill = (size > 0) & (empty == size)
    fill[0] = False  # 0번은 mask 자체
    fill[border] = False
    return mask | fill[labels]
