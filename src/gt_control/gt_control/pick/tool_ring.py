"""손잡이가 파랑·검정 고무이고 끝에 은색 고리가 있는 쇠 몽키(monkey_wrench_blue)를 찾는다(docs/hang.md).

YOLO는 몽키 두 개를 모두 monkey_wrench로 보고, 이 몽키의 고리는 윤곽에서 잘라 낸다. 그래서 색으로 둘을 가르고,
고리는 파란 고무가 끝나는 곳 바로 바깥에서 어두운 안쪽 벽이 두른 동그라미로 찾는다. 치수와 잡을 곳(쇠 목)은 손병현의 자료와 실기에서 왔다."""
import cv2
import numpy as np
from gt_vision.grasp import CannotGrasp, plan, to_plane

from gt_control.common.photo_eyes import VIVID
from gt_control.common.robot import Stop
from gt_control.pick.tool_hole import NoHole
from gt_control.pick.tool_pick import finish, ground

FADED = 1.0, 0.75, 0.55, 0.4      # 파란색으로 볼 진하기와 밝기의 기준을 이만큼씩 낮춰 본다
PAST = 12.0             # 고무가 끝나는 곳에서 구멍 가운데까지(mm)
NEAR = 14.0             # 그 자리에서 이만큼(mm) 안에 있는 동그라미를 구멍으로 본다. 어두우면 파란색이 일부만 보여 자리가 8~10mm 어긋난다(12-30 18:12 실기)
RADIUS = 6.5, 9.7       # 사진에 보이는 동그라미(12각 벽의 바깥)의 반지름(mm). 뚫린 폭보다 크다
RING = 12.0             # 고리 바깥 반지름(mm)
RISE = 11.5             # 책상에 누웠을 때 고리 윗면의 높이(mm). 고무 손잡이에 들려 있다. 두 자리에서 찍은 사진으로 쟀다
RUBBER = 12.0           # 고무 가운데쯤의 높이(mm). 파란 부분을 로봇 좌표로 옮길 때 쓴다
WIDTH_MISS = 6.0        # 잡을 곳의 폭이 등록한 값과 이만큼(mm) 넘게 다르면 다른 곳이다. 반짝이는 목은 사진에서 2~5mm 넓게 나온다


def find_blue(regions, bgr, dep, K, T, table, roi, tool):
    """regions(YOLO가 파란 몽키라고 본 윤곽들)에서 고리까지 보이는 하나를 찾는다. 하나가 아니면 Stop"""
    P, seen, flat, height = ground(dep, K, T, table, roi)
    good, why = [], []
    for outline in regions:
        try:
            good.append(measure(np.asarray(outline, float), bgr, K, T, P, seen, roi, tool))
        except (Stop, NoHole, CannotGrasp) as e:
            why.append(str(e))
    if len(good) != 1:
        raise Stop(f"파란 몽키가 {len(good)}개로 보입니다. 하나만 남겨 주세요." if good else f"파란 몽키의 구멍을 찾지 못했습니다({' / '.join(why)}).")
    g, flat_outline, outline, me, spot = good[0]
    g = g._replace(close_to=0.0)                             # 끝까지 오므린다(손병현의 실기와 같게)
    return finish(g, flat_outline, outline, me & seen, me, P, seen, flat, height, spot, tool["thick"], by_eye=True)


def handle_end(outline, bgr, K, T, floor):
    """(고무 끝에서 구멍이 있을 자리, 구멍 쪽 방향, 손잡이 화면 칸). 로봇 좌표 mm
    어둡거나 색이 바래 보이면 손잡이가 제 길이로 보일 때까지 흐린 파랑도 받는다. 윤곽 둘레만 보므로 다른 공구의 색과 섞이지 않는다."""
    for part in FADED:
        try:
            return blue_end(outline, bgr, K, T, floor, part)
        except NoHole as e:
            why = e
    raise why


def bluish(bgr, part):
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    return ((h > 85) & (h < 115) & (s > VIVID[0] * part) & (v > 35 * part)).astype(np.uint8)


def blue_end(outline, bgr, K, T, floor, part):
    me = cv2.fillPoly(np.zeros(bgr.shape[:2], np.uint8), [np.int32(np.rint(outline))], 1)
    near = cv2.dilate(me, np.ones((31, 31), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(bluish(bgr, part) & near, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)))
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 300:
        raise NoHole("파란 손잡이가 보이지 않습니다")
    rubber = labels == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    v, u = np.nonzero(rubber)
    flat = to_plane(np.c_[u, v], K, T, floor + RUBBER)
    (x, y), (w, h), deg = cv2.minAreaRect(flat.astype(np.float32))
    if not 60 < max(w, h) < 115:
        raise NoHole(f"파란 손잡이의 길이가 {max(w, h):.0f}mm로 보입니다")
    a = np.radians(deg + (90 if h > w else 0))
    way = np.array([np.cos(a), np.sin(a)])
    v, u = np.nonzero((me > 0) & ~rubber)                    # 쇠 머리는 구멍의 반대쪽이다
    if (to_plane(np.c_[u, v], K, T, floor + RUBBER).mean(0) - [x, y]) @ way > 0:
        way = -way
    side = np.array([-way[1], way[0]])
    end, mid = np.percentile((flat - [x, y]) @ way, 99.5), np.array([x, y])
    across = (flat - mid) @ side
    return mid + way * (end + PAST) + side * (across.min() + across.max()) / 2, way, rubber


def find_ring(at, way, bgr, K, T, z):
    """at 둘레에서 고리 구멍의 (가운데 x, y, 지름). z는 고리 윗면의 높이"""
    def pixel(p):
        c = (np.array([*p, z]) - T[:3, 3]) @ T[:3, :3]
        return (K @ c)[:2] / c[2], K[0, 0] / c[2]
    (cu, cv), per = pixel(at)                                # per: mm당 픽셀
    grow = max(1, int(np.ceil(8 / per)))                     # 1mm를 8픽셀 넘게 키워 본다
    half = int((NEAR + RING + 4) * per)
    u0, v0 = int(cu) - half, int(cv) - half
    if u0 < 0 or v0 < 0 or u0 + 2 * half >= bgr.shape[1] or v0 + 2 * half >= bgr.shape[0]:
        raise NoHole("고리가 화면 밖입니다")
    gray = cv2.cvtColor(bgr[v0:v0 + 2 * half, u0:u0 + 2 * half], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(cv2.resize(gray, None, fx=grow, fy=grow, interpolation=cv2.INTER_CUBIC), (0, 0), 0.35 * per * grow).astype(np.float32)
    s, circle = per * grow, np.linspace(0, 2 * np.pi, 72, endpoint=False)

    def ring(cx, cy, r):
        """반지름 r(mm)인 원을 따라 본 밝기"""
        return cv2.remap(gray, np.float32(cx + r * s * np.cos(circle))[None], np.float32(cy + r * s * np.sin(circle))[None], cv2.INTER_LINEAR)[0]

    def score(cx, cy, r):
        """어두운 벽 안팎이 모두 밝은 정도. 일부가 가려지거나 그늘져도 되게 둘레의 아래쪽 1/4을 본다"""
        wall = ring(cx, cy, r - 0.8)
        return float(np.percentile(ring(cx, cy, r + 1.2) - wall, 25) + 0.5 * np.percentile(ring(cx, cy, r - 3.0) - wall, 25))
    c0 = np.array([(cu - u0 + 0.5) * grow - 0.5, (cv - v0 + 0.5) * grow - 0.5])
    best = max(((score(*(c0 + np.array([a, b]) * s), r), a, b, r) for a in np.arange(-NEAR, NEAR + 0.1, 1.0) for b in np.arange(-NEAR, NEAR + 0.1, 1.0)
                if np.hypot(a, b) <= NEAR for r in np.arange(*RADIUS, 0.6)), key=lambda t: t[0])
    for step in (0.5, 0.25, 0.1):
        _, a, b, r = best
        best = max(((score(*(c0 + np.array([a + i * step, b + j * step]) * s), r + k * step), a + i * step, b + j * step, r + k * step)
                    for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3) if RADIUS[0] <= r + k * step <= RADIUS[1]), key=lambda t: t[0])
    if best[0] < 8:
        raise NoHole("고무 손잡이 끝에서 고리 구멍이 보이지 않습니다")
    c = (c0 + np.array(best[1:3]) * s + 0.5) / grow - 0.5 + [u0, v0]
    return (*map(float, to_plane(c[None], K, T, z)[0]), 2 * best[3], best[0])


def measure(outline, bgr, K, T, P, seen, roi, tool):
    x0, y0, w, h = roi
    if len(outline) < 20:
        raise Stop("윤곽이 너무 작습니다")
    low, high = outline.min(0), outline.max(0)
    if low[0] < x0 + 3 or low[1] < y0 + 3 or high[0] > x0 + w - 4 or high[1] > y0 + h - 4:
        raise Stop("공구가 상자 밖으로 나갔습니다")
    me = np.zeros(bgr.shape[:2], np.uint8)
    cv2.fillPoly(me, [np.rint(outline).astype(np.int32)], 1)
    cut = np.s_[y0:y0 + h, x0:x0 + w]
    around = seen & (cv2.dilate(me, np.ones((61, 61)))[cut] > 0) & (cv2.dilate(me, np.ones((25, 25)))[cut] == 0)
    if around.sum() < 500:
        raise Stop("공구 둘레의 바닥이 보이지 않습니다")
    floor = float(np.median(P[around][:, 2]))
    at, way, rubber = handle_end(outline, bgr, K, T, floor)
    x, y, d, _ = find_ring(at, way, bgr, K, T, floor + RISE)
    # 잘려 나간 고리와 검은 고무를 윤곽에 다시 붙인다
    side, hole = np.array([-way[1], way[0]]), np.array([x, y])
    a = np.linspace(0, 2 * np.pi, 40)
    ring = np.r_[hole + RING * np.c_[np.cos(a), np.sin(a)], [hole - 14 * way + 13 * side, hole - 14 * way - 13 * side]]
    c = (np.c_[ring, np.full(len(ring), floor + RISE)] - T[:3, 3]) @ T[:3, :3]
    end = np.rint((c @ K.T)[:, :2] / c[:, 2:]).astype(np.int32)
    v, u = np.nonzero(rubber)
    cv2.fillConvexPoly(me, cv2.convexHull(np.int32(np.c_[u, v])), 1)
    cv2.fillConvexPoly(me, cv2.convexHull(end), 1)
    me = cv2.morphologyEx(me, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    outline = max(cv2.findContours(me, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    if end[:, 0].min() < x0 or end[:, 1].min() < y0 or end[:, 0].max() >= x0 + w or end[:, 1].max() >= y0 + h:
        raise Stop("고리가 상자 밖으로 나갔습니다")
    flat_outline = to_plane(outline, K, T, floor + tool["thick"])
    g = plan(flat_outline, hole=(x, y), grip=tool["grip"])
    if abs(g.width - tool["width"]) > WIDTH_MISS:
        raise Stop(f"잡을 곳의 폭이 {g.width:.0f}mm라 등록한 {tool['width']:.0f}mm와 다릅니다")
    return g, flat_outline, outline, me[cut].astype(bool), (x, y, float(d))
