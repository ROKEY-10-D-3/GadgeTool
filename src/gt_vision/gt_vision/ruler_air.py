"""사람이 허공에 든 쇠자를 잰다. ROS와 로봇 없이 쓴다. 길이는 mm, 각은 도.

손목 카메라의 윤곽과 깊이로 잡을 자리를 잰다. 자가 어느 쪽으로 놓였든, 손에서 먼 쪽 끝을 고른다.

쇠는 반짝여서 깊이가 비거나 튄다. 자는 곧으므로 맞는 점 몇 개로 직선을 구하고, 빈 곳은 그 직선으로 메운다.
책상에 둔 쇠자 사진 21장(2026-12-24)에서는 빈 비율이 보통 9%, 최대 35%였다.
자 폭(26mm)으로 거리를 재면 같은 사진에서 2~5cm까지 틀려서 쓰지 않는다."""
from typing import NamedTuple

import cv2
import numpy as np

LENGTH = 328.0                # 우리 쇠자. ruler_detect와 같은 값
END = 100.0                   # 끝에서 이만큼 안쪽을 잡는다
HAND_GAP = 80.0               # 잡을 자리에서 손까지 이만큼은 떨어져야 한다. 집게 반쪽(약 40)에 여유를 더한 값
NEAR_LINE = 6.0               # 직선에서 이만큼 안에 있는 깊이를 자로 본다. 손가락(두께 15 이상)이 섞이지 않을 만큼 좁다
AROUND = 70.0                 # 자에서 이만큼 안에 있는, 자가 아닌 것을 손으로 본다
FAR, WIDE = 900.0, 1400.0     # 자, 피해야 할 것을 찾는 거리

ON_TABLE = "자가 책상에 놓였거나 반짝여 깊이가 비었습니다. 들고 조금만 돌려 주세요"


class AirError(ValueError):
    """자를 잴 수 없음."""


class Air(NamedTuple):
    grip: np.ndarray          # 잡을 자리(카메라 좌표)
    along: np.ndarray         # 손에서 빈 끝으로 가는 방향
    ends: np.ndarray          # 손 쪽 끝, 빈 끝
    gap: float                # 잡을 자리에서 손까지. 손이 안 보이면 inf
    others: np.ndarray        # 자와 책상이 아닌 모든 점(카메라 좌표). 손, 팔, 몸, 화면에 걸린 집게
    filled: float             # 깊이가 제대로 나온 비율

    @property
    def why(self):
        """잡으면 안 되는 이유. 비었으면 잡아도 된다"""
        return f"손이 잡을 끝에서 {self.gap:.0f}mm입니다. 한쪽 끝을 잡아 주세요" if self.gap < HAND_GAP else ""


def strip(outline):
    """윤곽 -> 가운데, 긴 방향, 길이, 폭 (픽셀)"""
    c, (w, h), a = cv2.minAreaRect(np.asarray(outline, np.float32).reshape(-1, 1, 2))
    a = np.radians(a if w >= h else a + 90)
    return np.array(c), np.array([np.cos(a), np.sin(a)]), max(w, h), min(w, h)


def look(outline, depth, K, away=None, table=None, old=None):
    """손목 카메라의 자 윤곽(픽셀)과 깊이(mm) -> Air. away: 손에서 빈 끝으로 가는 방향을 이미 알면 그 방향(카메라 좌표)
    old: 앞서 잰 잡을 자리(카메라 좌표). 자의 끝이 화면 밖이면 자를 따라서는 이 자리를 그대로 쓴다
    table: 책상 면 (위쪽 방향, d). 점 p의 높이가 방향 @ p + d다. 책상을 손으로 보지 않게 뺀다"""
    K, shape = np.asarray(K, float), depth.shape
    c, d, long, wide = strip(outline)
    if long < (4 if away is None else 2) * wide:                 # 바로 앞에서는 일부만 보인다
        raise AirError("길쭉하지 않습니다")
    zone = np.zeros(shape, np.uint8)
    cv2.fillPoly(zone, [np.int32(np.round(outline)).reshape(-1, 1, 2)], 1)
    v, u = np.nonzero(zone)
    s, z = (np.stack([u, v], 1) - c) @ d, depth[v, u].astype(float)
    if table is not None:                                        # 자가 비어 뒤의 책상이 보이는 점
        high = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) @ table[0] * z + table[1]
        low = (z > 150) & (high < 25)
        if low.sum() > 0.6 * max((z > 150).sum(), 1):
            raise AirError(ON_TABLE)
        z[low] = 0
    ok = (z > 150) & (z < FAR)
    line, bins = None, 0.0
    if ok.sum() >= 60:                                           # 곧은 자는 화면에서 1/거리가 직선으로 변한다
        line = _line(s[ok], 1 / z[ok])
    if line is not None:
        fit = np.abs(1 / np.maximum(line[0] * s[ok] + line[1], 1e-6) - z[ok]) < NEAR_LINE
        bins = np.unique(np.floor(s[ok][fit] / 10)).size / max(long / 10, 1)
    if line is None or bins < 0.25:
        raise AirError("쇠자가 반짝여 깊이가 비었습니다. 자를 조금만 돌려 주세요")
    back = np.linalg.inv(K)

    def at(k):
        return back @ [*(c + d * k), 1.0] / (line[0] * k + line[1])
    a, b = at(-long / 2), at(long / 2)
    size = np.linalg.norm(b - a)
    if not (90 if away is None else 50) < size < LENGTH * 1.2:
        raise AirError(f"자의 길이가 맞지 않습니다({size:.0f}mm)")
    way = (b - a) / size
    # 자 둘레의 자가 아닌 점(자 반폭 13에 잡음을 더해 18보다 먼 것). 손가락은 자를 덮으므로 윤곽 안에서 직선보다 앞에 있는 점도 센다
    step = 3
    vv, uu = np.mgrid[:shape[0]:step, :shape[1]:step]
    zz = depth[::step, ::step].astype(float)
    P = np.dstack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones(zz.shape)]) * zz[..., None]
    fat = cv2.dilate(zone, np.ones((15, 15), np.uint8))[::step, ::step] > 0
    r = P - a
    k = np.clip(r @ way, 0, size)
    off = np.linalg.norm(r - k[..., None] * way, axis=2)
    solid = (zz > 150) & (zz < WIDE)
    if table is not None:
        solid &= P @ table[0] + table[1] > 25
    solid &= ~fat | ((off > 18) & (zz < (a + k[..., None] * way)[..., 2]))
    solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    other = solid & (off < AROUND)
    hand, where = P[other], (r @ way)[other]
    if away is not None:
        flip = way @ away < 0
    elif len(hand) < 25:
        raise AirError("자를 든 손이 안 보입니다")
    else:                                                        # 손 양쪽 가운데 더 길게 남은 쪽
        lo, hi = np.percentile(where, [3, 97])
        flip = lo > size - hi
    if flip:
        a, b, way = b, a, -way
    tip = c + d * (long / 2 if (at(long / 2) - b) @ way > -1 else -long / 2)
    if not (6 < tip[0] < shape[1] - 6 and 6 < tip[1] < shape[0] - 6):
        if old is None:
            raise AirError("자의 끝이 화면 밖에 있습니다")
        grip = a + way * ((old - a) @ way)
    else:
        grip = b - way * END
    far = np.sort(np.linalg.norm(hand - grip, axis=1))
    return Air(grip, way, np.array([a, b]), float(far[5]) if len(far) > 5 else float("inf"), P[solid], float(min(bins, 1.0)))


def _line(s, q):
    """점의 절반이 튀어도 맞는 직선 q = a*s + b"""
    rng, best, score = np.random.default_rng(0), None, 0
    pick = rng.choice(len(s), min(len(s), 1500), replace=False)
    S, Q = s[pick], q[pick]
    i, j = rng.integers(len(S), size=(2, 200))
    good = np.abs(S[i] - S[j]) > np.ptp(S) * 0.2
    for i, j in zip(i[good], j[good]):
        a = (Q[i] - Q[j]) / (S[i] - S[j])
        b = Q[i] - a * S[i]
        f = a * S + b
        if min(a * S.min() + b, a * S.max() + b) <= 1 / FAR:
            continue
        n = (np.abs(1 / f - 1 / Q) < NEAR_LINE).sum()
        if n > score:
            best, score = (a, b), n
    if best is None or score < 0.25 * len(S):
        return None
    for limit in (NEAR_LINE, 4.0, 3.0, 3.0):                     # 좁혀 가며 손가락 쪽으로 끌린 것을 바로잡는다
        on = np.abs(1 / np.maximum(best[0] * s + best[1], 1e-6) - 1 / q) < limit
        if on.sum() < 40:
            break
        best = np.polyfit(s[on], q[on], 1)
    return best
