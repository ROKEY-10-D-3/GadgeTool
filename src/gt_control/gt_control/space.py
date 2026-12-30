"""로봇 둘레의 공간 지도. 카메라로 비어 있는 것을 확인한 곳으로만 손을 보낸다. 길이는 mm, 로봇 베이스 좌표.

칸마다 모름, 빔, 있음 중 하나다. 한 번이라도 물체가 보인 칸은 다시 빈 곳으로 바꾸지 않는다.
얇은 고리처럼 깊이에 안 잡히는 것이 있으므로, 부딪힘 검사에는 항상 여유(MARGIN)를 둔다."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from gt_control.auto_calib import LINKS

CELL = 20.0
LOW, HIGH = np.array([-500.0, -900, -100]), np.array([1100.0, 700, 1100])
MARGIN = 45.0                 # 로봇 모양과 물체 사이에 꼭 남길 거리
AROUND = 200.0                # 시작할 때 사람이 비어 있다고 확인해 주는, 로봇 둘레의 거리
FAR = 1300.0                  # 이보다 먼 깊이는 쓰지 않는다
NEAR = 280.0                  # D435i가 이보다 가까운 거리는 재지 못한다
CABLE = 30.0                  # 팔에 달린 케이블이 물체로 보일 때, 팔의 여유를 줄여도 되는 한계
HITS = 3                      # 한 장에서 점이 이만큼 모이면 물체로 본다

# 로봇을 감싸는 캡슐: 관절 번호, 두 끝점(관절 좌표), 반지름.
# 두산 m0609 충돌 모델의 꼭짓점이 모두 들어가게 맞췄다. 6번은 플랜지이고 그리퍼와 카메라를 포함한다.
ARM = [(0, (0, 5, -20), (0, 5, 45), 106),
       (1, (0, 0, 150), (410, 0, 150), 96), (1, (0, 0, 205), (410, 0, 205), 96),
       (2, (0, -15, 14), (0, 30, 14), 95),
       (3, (0, 0, -230), (0, 140, -110), 80), (3, (0, 140, -110), (0, 185, 0), 117),
       (4, (0, 0, 10), (0, 55, 10), 86), (5, (0, 0, -30), (0, 0, -10), 60)]
TOOL = [(5, (0, 0, 20), (0, 0, 190), 75),                     # 그리퍼. 손가락을 벌린 모양까지
        (5, (-30, 78, 15), (95, 78, 15), 50)]                 # 카메라와 선


def balls(parts):
    """캡슐을 공 여러 개로 바꾼다. (관절 번호, 중심, 반지름)"""
    out = []
    for joint, a, b, r in parts:
        a, b = np.array(a, float), np.array(b, float)
        n = int(np.ceil(np.linalg.norm(b - a) / 30)) + 1
        out += [(joint, a + (b - a) * t, r) for t in np.linspace(0, 1, n)]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out]), np.array([o[2] for o in out], float)


ARM_BALLS, TOOL_BALLS = balls(ARM), balls(TOOL)


FIXED = np.tile(np.eye(4), (6, 1, 1))
FIXED[:, :3, :3] = Rotation.from_euler("xyz", [rpy for _, rpy in LINKS], degrees=True).as_matrix()
FIXED[:, :3, 3] = [xyz for xyz, _ in LINKS]


def joints(q):
    """auto_calib.forward와 같은 값(관절마다의 4x4)을 빠르게 구한다. 길마다 수백 번 부른다."""
    c, s = np.cos(np.radians(q)), np.sin(np.radians(q))
    T, out = np.eye(4), np.empty((6, 4, 4))
    for k in range(6):
        A = T @ FIXED[k]
        T = A.copy()
        T[:, 0], T[:, 1] = A[:, 0] * c[k] + A[:, 1] * s[k], A[:, 1] * c[k] - A[:, 0] * s[k]
        out[k] = T
    return out


def body(q, which):
    """관절각 q에서 공들의 중심(로봇 좌표)과 반지름"""
    F = joints(q)
    joint, local, r = which
    return np.einsum("nij,nj->ni", F[joint, :3, :3], local) + F[joint, :3, 3], r


def inside(P, q, extra):
    """점 P가 로봇 몸(여유 extra)에 들어가는지. 카메라에 보이는 로봇 자신을 뺄 때 쓴다."""
    out = np.zeros(len(P), bool)
    for which in (ARM_BALLS, TOOL_BALLS):
        for c, r in zip(*body(q, which)):
            out |= ((P - c) ** 2).sum(1) < (r + extra) ** 2
    return out


def between(a, b, step=2.0):
    """관절각 a에서 b까지. 가장 많이 도는 관절이 step도씩 움직인다."""
    n = int(np.ceil(np.abs(np.subtract(b, a)).max() / step)) + 1
    return np.linspace(a, b, max(n, 2))


class Space:
    trust = False             # True면 카메라로 못 본 곳을 빈 곳으로 본다. 본 물건과 책상은 그대로 피한다

    def __init__(self, table, start):
        """table: 책상 면의 높이. start: 지금 관절각. 이 둘레 AROUND는 사람이 비었다고 확인한 것으로 본다."""
        self.table, self.arm_margin = table, MARGIN
        shape = np.round((HIGH - LOW) / CELL).astype(int)
        self.free, self.solid = np.zeros(shape, bool), np.zeros(shape, bool)
        self.centers = np.stack(np.meshgrid(*[LOW[k] + CELL * (np.arange(shape[k]) + 0.5) for k in range(3)], indexing="ij"), -1)
        for which in (ARM_BALLS, TOOL_BALLS):
            for c, r in zip(*body(start, which)):
                self.free |= ((self.centers - c) ** 2).sum(-1) < (r + AROUND) ** 2
        self.solid |= self.centers[..., 2] < table
        self.refresh()

    def cells(self, P):
        """점이 든 칸 번호와, 지도 안에 있는지"""
        i = np.floor((P - LOW) / CELL).astype(int)
        return i, ((i >= 0) & (i < self.free.shape)).all(-1)

    def add(self, depth, K, T, q):
        """깊이 영상 한 장을 더한다. T는 카메라 자세(4x4). 본 점들(로봇 자신은 뺌)을 돌려준다."""
        v, u = np.mgrid[2:depth.shape[0]:4, 2:depth.shape[1]:4].reshape(2, -1)
        z = depth[v, u].astype(float)
        ok = (z > NEAR) & (z < FAR)
        u, v, z = u[ok], v[ok], z[ok]
        ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], 1) @ T[:3, :3].T
        P = T[:3, 3] + ray * z[:, None]
        for t in np.arange(0, FAR, 10.0):                     # 물체 앞 30mm까지는 빈 곳이다
            go = t < z - 30
            if not go.any():
                break
            i, ok = self.cells(T[:3, 3] + ray[go] * t)
            i = i[ok]
            self.free[i[:, 0], i[:, 1], i[:, 2]] = True
        P = P[~inside(P, q, 25)]
        i, ok = self.cells(P)
        where, count = np.unique(i[ok], axis=0, return_counts=True)
        i = where[count >= HITS]
        self.solid[i[:, 0], i[:, 1], i[:, 2]] = True
        self.refresh()
        return P

    def refresh(self):
        """칸마다 가장 가까운 막힌 칸까지의 거리. 손은 모르는 곳도 막힌 것으로 본다. 팔은 낮은 곳만 그렇게 본다."""
        known = self.free & ~self.solid
        low = ~known & (self.centers[..., 2] < self.table + 150)
        self.far_tool = distance_transform_edt(np.pad(known, 1), sampling=CELL)[1:-1, 1:-1, 1:-1]
        self.far_arm = distance_transform_edt(~(self.solid | low), sampling=CELL)
        self.far_seen = distance_transform_edt(~self.solid, sampling=CELL)   # 본 물건(과 책상)까지만. 모르는 곳은 빈 곳으로 본다

    def room(self, q, seen_only=False):
        """관절각 q에서 막힌 곳까지 남는 거리: (손, 팔). 음수면 닿는다.
        seen_only면 손목 카메라로 본 물건과 책상만 막힌 것으로 본다. 깨끗한 작업장에서만 쓴다."""
        out = []
        tool, arm = (self.far_seen, self.far_seen) if seen_only else (self.far_tool, self.far_arm)
        for which, far, outside in ((TOOL_BALLS, tool, 1000.0 if seen_only else 0.0), (ARM_BALLS, arm, 1000.0)):
            c, r = body(q, which)
            if which is ARM_BALLS:                            # 어깨는 움직여도 자리가 거의 그대로다
                away = (which[0] > 1) | ((which[0] == 1) & (which[1][:, 0] > 150))
                c, r = c[away], r[away]
            i, ok = self.cells(c)
            d = np.full(len(c), outside)
            d[ok] = far[i[ok, 0], i[ok, 1], i[ok, 2]]
            out.append(float((d - r).min()))
        return out

    def stand(self, q):
        """지금 서 있는 자리를 알려 준다. (손, 팔)의 여유를 돌려준다.

        팔에 달린 케이블이 물체로 보이면 서 있는 자리의 팔 여유가 이미 MARGIN보다 작을 수 있다.
        그때는 지금보다 더 가까워지지 않는 길을 허락한다. 손의 기준은 바꾸지 않는다."""
        hand, arm = self.room(q)
        self.arm_margin = min(MARGIN, max(CABLE, arm - 1))
        return hand, arm

    def clear(self, path, seen_only=False):
        """길 전체에서 여유가 남는지. seen_only는 room과 같다"""
        for q in path:
            hand, arm = self.room(q, seen_only or self.trust)
            if hand <= MARGIN or arm <= self.arm_margin or own_gap(q) <= MARGIN:
                return False
        return True


def own_gap(q):
    """손과 로봇 자신의 받침, 아래팔 사이의 거리"""
    a, ra = body(q, TOOL_BALLS)
    b, rb = body(q, ARM_BALLS)
    near = ARM_BALLS[0] <= 1
    post = np.array([[0, 0, z] for z in (0.0, 60, 120)])      # 받침 기둥
    b, rb = np.r_[b[near], post], np.r_[rb[near], [110.0] * 3]
    return float((np.linalg.norm(a[:, None] - b[None], axis=2) - ra[:, None] - rb[None]).min())
