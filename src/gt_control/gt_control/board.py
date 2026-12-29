"""타공보드와 걸이 위치 계산. 로봇을 움직이지 않는다. 두산 API에 맞춰 mm, deg를 쓴다.

설정은 gt_bringup/config/board.yaml에 있다. 보드 좌표는 ✕를 원점으로
보드를 정면에서 봤을 때 오른쪽 +x, 위쪽 +y, 보드 면에서 로봇 쪽으로 +z이다.
"""
import os

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def config_file():
    if os.getenv("GT_BOARD_CONFIG"):
        return os.path.abspath(os.path.expanduser(os.environ["GT_BOARD_CONFIG"]))
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("gt_bringup"), "config", "board.yaml")


def load(path=None):
    with open(path or config_file()) as f:
        return yaml.safe_load(f)


def pose_to_mat(p):
    """두산 posx [x, y, z, a, b, c] (ZYZ) -> 4x4"""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("ZYZ", p[3:6], degrees=True).as_matrix()
    T[:3, 3] = p[:3]
    return T


def mat_to_pose(T, near=None):
    """4x4 -> 두산 posx. ZYZ 각도는 두 가지로 나오므로 near에 가까운 것을 고른다."""
    a, b, c = Rotation.from_matrix(T[:3, :3]).as_euler("ZYZ", degrees=True)
    options = ((a, b, c), (a + 180, -b, c + 180))
    if near is not None:
        options = sorted(options, key=lambda e: sum(abs((x - y + 180) % 360 - 180) for x, y in zip(e, near[3:6])))
    return [*map(float, T[:3, 3]), *[float((v + 180) % 360 - 180) for v in options[0]]]


def tip_point(posx, tip):
    """TCP posx에서 닫힌 손끝이 닿은 점"""
    T = pose_to_mat(posx)
    return T[:3, 3] + tip * T[:3, 2]


class Board:
    def __init__(self, cfg):
        self.cfg = cfg
        b = cfg["board"]
        tip = float(cfg.get("tip", 0.0))
        self.touch = b["center_touch"]["posx"]
        self.center = tip_point(self.touch, tip)
        touches = [tip_point(p, tip) for p in b.get("surface_touches") or []]
        if len(touches) >= 2:                            # ✕와 합쳐 3점 이상
            pts = np.array([self.center, *touches])
            n = np.linalg.svd(pts - pts.mean(0))[2][-1]
            self.source = f"손끝으로 댄 점 {len(pts)}개 (✕ 포함)"
            # 3점이면 늘 평면 위에 있으니 4점 이상일 때만 평평한지 알 수 있다
            self.flatness = float(np.abs((pts - pts.mean(0)) @ n).max()) if len(pts) > 3 else None
        else:
            n = -pose_to_mat(self.touch)[:3, 2]          # 그리퍼가 보드를 향했으니 반대가 보드 수직
            self.source = "✕에 댄 그리퍼 방향 (손으로 맞춘 각도라 부정확)"
            self.flatness = None
        if n @ -self.center < 0:                         # 로봇 쪽을 향하게
            n = -n
        self.n = n / np.linalg.norm(n)
        left = np.cross(self.n, [0.0, 0.0, 1.0])
        self.right = -left / np.linalg.norm(left)
        self.up = np.cross(self.n, self.right)
        self.size = b.get("size", [500.0, 500.0])
        self.motion = cfg.get("motion", {})
        self.hooks = cfg.get("hooks", {})

    @property
    def tilt(self):
        """보드가 수직에서 뒤로 누운 각도"""
        return float(np.degrees(np.arccos(np.clip(self.up[2], -1, 1))))

    @property
    def yaw(self):
        """보드 수직이 로봇 +Y 방향에서 돌아간 각도 (+는 -X 쪽으로)"""
        return float(np.degrees(np.arctan2(-self.n[0], self.n[1])))

    def rotation(self):
        """보드 좌표축(오른쪽, 위, 로봇 쪽)을 열로 둔 3x3"""
        return np.stack([self.right, self.up, self.n], 1)

    def point(self, x, y, out=0.0):
        """보드 좌표(mm) -> 로봇 좌표(mm)"""
        return self.center + x * self.right + y * self.up + out * self.n

    def gripper(self, yaw=None):
        """보드를 수직으로 바라보는 그리퍼 자세(3x3). yaw=0이면 11:07에 손으로 댄 자세와 같은 방향."""
        yaw = self.motion.get("finger_yaw", 0.0) if yaw is None else yaw
        R = np.stack([-self.right, self.up, -self.n], 1)
        return R @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()

    def tcp_pose(self, p):
        """닫힌 손끝이 p에 오도록 하는 TCP posx"""
        T = np.eye(4)
        T[:3, :3] = self.gripper()
        T[:3, 3] = p - float(self.cfg.get("tip", 0.0)) * T[:3, 2]
        return mat_to_pose(T, self.touch)

    def grip_pose(self, name):
        """잡는 자세(TCP posx). 펜던트로 잰 grip_pose가 있으면 그대로, 없으면 grip 위치로 계산한다."""
        h = self.hooks[name]
        if h.get("grip_pose"):
            return [float(v) for v in h["grip_pose"]]
        gx, gy = h["grip"]
        return self.tcp_pose(self.point(gx, gy, float(h["standoff"])))

    def shifted(self, pose, offset):
        """자세는 그대로 두고 위치만 offset(mm)만큼 옮긴다."""
        return [*map(float, np.add(pose[:3], offset)), *pose[3:6]]

    def pick_steps(self, name):
        """걸이에서 빼기. [(단계, 설명, posx, 그리퍼)] 그리퍼는 'open', 'close', None"""
        h = self.hooks[name]
        lift = float(h["lift"])
        approach = float(self.motion.get("approach", 100.0))
        retreat = float(self.motion.get("retreat", 120.0))
        grip = self.grip_pose(name)
        lifted = self.shifted(grip, lift * self.up)
        return [
            ("approach", f"잡을 곳 {approach:.0f}mm 앞", self.shifted(grip, approach * self.n), "open"),
            ("grip", "잡을 곳", grip, "close"),
            ("lift", f"보드를 따라 {lift:.0f}mm 위로", lifted, None),
            ("retreat", f"보드에서 {retreat:.0f}mm 물러남", self.shifted(lifted, retreat * self.n), None),
        ]

    def reference(self, name=None):
        """관절각을 풀 때 출발점으로 쓸, 실제로 재 본 (posx, posj). 걸이에서 잡은 자세가 있으면 그것, 없으면 ✕."""
        h = self.hooks.get(name, {})
        if h.get("grip_pose") and h.get("grip_posj"):
            return h["grip_pose"], h["grip_posj"]
        t = self.cfg["board"]["center_touch"]
        return t["posx"], t["posj"]

    def joints(self, pose, name=None, tcp_length=208.4):
        """TCP posx의 관절각(도). 재 본 자세에서 조금씩 옮겨 가며 풀어 같은 팔 모양을 유지한다. 닿지 않으면 None."""
        from gt_control.auto_calib import joints_for
        ref_x, ref_j = self.reference(name)
        A, B = pose_to_mat(ref_x), pose_to_mat(pose)
        tool = np.eye(4)
        tool[2, 3] = tcp_length
        turn = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
        q = np.array(ref_j, float)
        for f in np.linspace(0, 1, 40)[1:]:
            T = np.eye(4)
            T[:3, :3] = A[:3, :3] @ Rotation.from_rotvec(turn * f).as_matrix()
            T[:3, 3] = A[:3, 3] * (1 - f) + B[:3, 3] * f
            q = joints_for(T @ np.linalg.inv(tool), q)
            if q is None:
                return None
        return q

    def hang_steps(self, name):
        """걸이에 걸기. 빼기를 거꾸로 하고, 내려놓은 뒤 벌리고 물러난다."""
        approach, grip, lift, retreat = self.pick_steps(name)
        return [
            ("approach", "빼낸 자리로", retreat[2], None),
            ("insert", "걸이 위로 밀어 넣기", lift[2], None),
            ("lower", "내려서 걸기", grip[2], "open"),
            ("leave", "물러남", approach[2], None),
        ]
