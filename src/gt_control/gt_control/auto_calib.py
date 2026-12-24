#!/usr/bin/env python3
"""
체커보드 자동 촬영과 핸드아이 계산 (두산 M0609 + D435I, ROS2 Jazzy, ROS_DOMAIN_ID=70)

  ros2 run gt_control auto_calib check       계획만 계산해서 보여 준다. 로봇을 움직이지 않는다.
  ros2 run gt_control auto_calib run         천천히 움직이며 찍고 계산한다. 비상정지 버튼을 잡고 사람이 실행한다.
  ros2 run gt_control auto_calib calc 폴더   찍어 둔 사진으로 계산만 다시 한다.

영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지. TCP와 그리퍼는 바꾸지 않는다.
결과는 기록 폴더(settings.DATA_DIR)의 data_날짜_시간/ 에만 저장하고, 설정의 T_gripper2camera.npy는 건드리지 않는다.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.spatial.transform import Rotation

from gt_control import settings
from gt_control.robot import OK_STATES, STATE_NAMES, Robot, Ros, Stop, pose_to_mat, tilt_deg

HERE = settings.DATA_DIR
log = get_logger("auto_calib")

SQUARE = 25.0                 # 체커보드 한 칸(mm)
BOARD = (10, 7)               # 안쪽 꼭짓점 수
TCP_NAME, TCP_LENGTH = "GripperDA_v1", 208.4
X_GUESS = [30.0, 79.0, -205.0]   # TCP에서 본 카메라 위치의 어림값. 자세를 계획할 때만 쓴다(Z는 -184~-223 사이로 불확실)

DISTANCE = 460.0              # 체커보드에서 카메라까지 거리(mm). 더 멀면 팔이 다 펴져서 닿지 않는다
TILT = 15.0                   # 가장 크게 기울이는 각도
SPEED, TURN = 40.0, 8.0       # mm/초, 도/초
MIN_TCP_Z = 250.0             # TCP가 이 높이(베이스 기준) 아래로 가는 자세는 쓰지 않는다. 책상은 약 50~80
MAX_SHIFT = 280.0             # 시작 위치에서 이보다 멀리 가지 않는다(mm)
MAX_JOINT = 45.0              # 시작 자세에서 어느 관절도 이보다 많이 돌지 않는다(도)
REACH = (250.0, 620.0)        # 받침대에서 TCP까지 수평 거리
PUSH_LIMIT = 20.0             # 움직이는 중 이 힘(N)이 더 걸리면 멈춘다
NEAR = 280.0                  # 카메라 앞 이 거리 안에 뭔가 보이면 멈춘다(mm)
SETTLE = 1.2                  # 멈춘 뒤 찍기 전에 기다리는 시간(초)
WINDOW = "auto_calib"


def grid():
    g = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    g[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE
    return g


def corners(bgr, ref=None):
    """꼭짓점 70개. ref(기준 방향)와 반대로 잡히면 순서를 뒤집어 매번 같은 꼭짓점이 처음이 되게 한다."""
    ok, c = cv2.findChessboardCornersSB(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), BOARD, flags=cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    c = c.reshape(-1, 2).astype(np.float32)
    if ref is not None and np.dot(c[BOARD[0] - 1] - c[0], ref) < 0:
        c = c[::-1].copy()
    return c


def board_pose(c, K, dist=None):
    ok, r, t = cv2.solvePnP(grid(), c, K, dist)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    return T


def mat_to_pose(T, near):
    """4x4 -> 두산 posx. ZYZ 각도는 두 가지로 나오므로 near에 가까운 것을 고른다."""
    a, b, c = Rotation.from_matrix(T[:3, :3]).as_euler("ZYZ", degrees=True)
    best = min(((a, b, c), (a + 180, -b, c + 180)),
               key=lambda e: sum(abs((x - y + 180) % 360 - 180) for x, y in zip(e, near[3:6])))
    return [*T[:3, 3], *[float((v + 180) % 360 - 180) for v in best]]


# ---------------------------------------------------------------- 관절 계산
# 드라이버의 motion/ikin은 닿지 않는 위치에도 success와 함께 엉뚱한 값(수천 도)을 준다. 그래서 직접 계산한다.
# 치수는 dsr_description2의 m0609 URDF 값.

LINKS = [((0, 0, 134.5), (0, 0, 0)), ((0, 6.2, 0), (0, -90, -90)), ((411, 0, 0), (0, 0, 90)),
         ((0, -368, 0), (90, 0, 0)), ((0, 0, 0), (-90, 0, 0)), ((0, -121, 0), (90, 0, 0))]


def forward(q):
    """관절각(도) -> 관절마다의 4x4 여섯 개. 마지막이 플랜지."""
    T, out = np.eye(4), []
    for (xyz, rpy), a in zip(LINKS, q):
        L = np.eye(4)
        L[:3, :3] = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix() @ \
            Rotation.from_euler("z", a, degrees=True).as_matrix()
        L[:3, 3] = xyz
        T = T @ L
        out.append(T)
    return out


def flange_error(q, goal):
    F = forward(q)[-1]
    turn = Rotation.from_matrix(goal[:3, :3] @ F[:3, :3].T).as_rotvec()
    return np.concatenate([goal[:3, 3] - F[:3, 3], turn * 200])


def joints_for(goal, q):
    """q에서 이어지는 관절각. 못 찾으면 None."""
    q = np.array(q, float)
    for _ in range(30):
        e = flange_error(q, goal)
        if np.abs(e).max() < 0.01:
            return q
        J = np.stack([(e - flange_error(q + d, goal)) / 0.01 for d in np.eye(6) * 0.01], 1)
        q = q + np.clip(np.linalg.lstsq(J, e, rcond=None)[0], -5, 5)
    return None


def follow_line(a, b, q):
    """TCP가 a에서 b로 직선으로 가는 동안의 관절각들. 중간에 풀리지 않으면 None."""
    A, B, off, out = pose_to_mat(a), pose_to_mat(b), np.eye(4), []
    off[2, 3] = TCP_LENGTH
    turn = Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).as_rotvec()
    for f in np.linspace(0, 1, 9)[1:]:
        T = np.eye(4)
        T[:3, :3] = A[:3, :3] @ Rotation.from_rotvec(turn * f).as_matrix()
        T[:3, 3] = A[:3, 3] * (1 - f) + B[:3, 3] * f
        q = joints_for(T @ np.linalg.inv(off), q)
        if q is None:
            return None
        out.append(q)
    return np.array(out)


# ---------------------------------------------------------------- 자세 계획

def views():
    """(기울기, 방향, 화면 회전, 거리 추가). 작은 것부터 큰 것 순서."""
    v = [(0, 0, 0, 0), (0, 0, TILT * 0.7, 0), (0, 0, -TILT * 0.7, 0)]
    v += [(TILT / 2, a, 0, 0) for a in (0, 90, 180, 270)]
    v += [(TILT, a, TILT * 0.7 * (-1) ** i, 0) for i, a in enumerate(range(0, 360, 45))]
    v += [(TILT * 0.8, a, -TILT * 0.7 * (-1) ** i, 30) for i, a in enumerate((315, 225, 135, 45))]
    return v + [(0, 0, 0, 30)]


def plan(start, X, center):
    """체커보드 중앙을 계속 바라보는 카메라 자세들 -> TCP posx 목록"""
    cam0 = pose_to_mat(start) @ X
    out = []
    for tilt, az, roll, more in views():
        t, a = np.radians([tilt, az])
        up = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
        x = cam0[:3, 0] - np.dot(cam0[:3, 0], up) * up
        x /= np.linalg.norm(x)
        C = np.eye(4)
        C[:3, :3] = np.stack([x, np.cross(-up, x), -up], 1) @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        C[:3, 3] = center + up * (DISTANCE + more)
        out.append(mat_to_pose(C @ np.linalg.inv(X), start))
    return out


class Rig:
    def __init__(self):
        self.ros = Ros()
        try:
            self.robot = Robot(self.ros)
            self.ros.wait_camera()
        except BaseException:
            self.ros.close()
            raise
        fx, fy, cx, cy = self.ros.K
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        self.ref = None

    def state(self):
        s = self.robot.state()
        if s not in OK_STATES:
            raise Stop(f"로봇 상태가 '{STATE_NAMES.get(s, s)}'입니다. 티치펜던트를 확인하세요.")

    def tcp_ok(self):
        off, name = self.robot.tcp_offset(), self.robot.tcp()
        if name != TCP_NAME or abs(off[2, 3] - TCP_LENGTH) > 1 or np.abs(off[:2, 3]).max() > 1 \
                or np.abs(off[:3, :3] - np.eye(3)).max() > 0.01:
            raise Stop(f"TCP가 '{name}'({off[2, 3]:.1f}mm)입니다. 펜던트에서 {TCP_NAME}을 선택한 뒤 다시 실행하세요.")

    def fresh(self):
        """지금부터 새로 찍힌 영상"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3:
            t, bgr, dep = self.ros.frame()
            if t > t0 + 0.15 and dep is not None:
                return bgr, dep
            time.sleep(0.02)
        raise Stop("새 카메라 영상이 오지 않습니다.")

    def make_plan(self):
        """움직이지 않고 계획만 세워 검사한다."""
        self.state()
        self.tcp_ok()
        self.start = self.robot.posx()
        self.q0 = self.robot.posj()
        off = np.eye(4)
        off[2, 3] = TCP_LENGTH
        gap = np.linalg.norm((forward(self.q0)[-1] @ off)[:3, 3] - self.start[:3])
        if gap > 3:                                    # 내 계산이 실제 로봇과 맞는지 매번 확인
            raise Stop(f"계산한 위치와 로봇이 알려 준 위치가 {gap:.1f}mm 다릅니다. 팔이 멈춰 있을 때 다시 실행하세요.")
        if tilt_deg(self.start) > 5:
            raise Stop(f"시작할 때 그리퍼가 {tilt_deg(self.start):.0f}도 기울어 있습니다. 수직으로 세운 뒤 다시 실행하세요.")
        bgr, _ = self.fresh()
        c = corners(bgr)
        if c is None:
            raise Stop("체커보드 전체가 보이지 않습니다. 화면 가운데에 오게 팔을 옮겨 주세요.")
        self.ref = c[BOARD[0] - 1] - c[0]
        X = np.eye(4)
        X[:3, :3] = np.load(settings.path(settings.load()["calibration"]))[:3, :3]
        X[:3, 3] = X_GUESS
        B = board_pose(c, self.K)
        center = (pose_to_mat(self.start) @ X @ B @ [*grid().mean(0), 1.0])[:3]
        poses = plan(self.start, X, center)
        good, why, here, q = [], [], self.start, self.q0
        for i, p in enumerate(poses, 1):
            r = float(np.hypot(p[0], p[1]))
            shift = float(np.linalg.norm(np.subtract(p[:3], self.start[:3])))
            if p[2] < MIN_TCP_Z:
                why.append(f"{i}번: 너무 낮음 ({p[2]:.0f}mm)")
            elif not REACH[0] < r < REACH[1]:
                why.append(f"{i}번: 받침대에서 {r:.0f}mm")
            elif shift > MAX_SHIFT:
                why.append(f"{i}번: 시작 위치에서 {shift:.0f}mm")
            else:
                path = follow_line(here, p, q)         # 바로 앞 자세에서 직선으로 가는 길 전체를 검사
                if path is None:
                    why.append(f"{i}번: 팔이 닿지 않음")
                elif np.abs(path - self.q0).max() > MAX_JOINT:
                    why.append(f"{i}번: 관절이 {np.abs(path - self.q0).max():.0f}도 돌아야 함")
                elif np.abs(np.sin(np.radians(path[:, 4]))).min() < 0.3 or np.abs(path[:, 2]).max() > 140 \
                        or np.abs(path[:, 2]).min() < 25:
                    why.append(f"{i}번: 팔이 꺾이거나 펴지는 위험한 자세에 가까움")
                else:
                    good.append((p, path))
                    here, q = p, path[-1]
        home = follow_line(here, self.start, q)
        if home is None or np.abs(home - self.q0).max() > MAX_JOINT:
            raise Stop("시작 위치로 돌아오는 길을 계산할 수 없습니다.")
        self.poses = [g[0] for g in good]
        log.info(f"체커보드 중앙(어림): x {center[0]:.0f}, y {center[1]:.0f}, z {center[2]:.0f}mm")
        log.info(f"쓸 수 있는 자세 {len(good)}개 / {len(poses)}개")
        for w in why:
            log.info(" ".join(map(str, ("  제외", w))))
        if len(good) < 12:
            raise Stop("쓸 수 있는 자세가 너무 적습니다. 체커보드가 화면 가운데에 오게 팔을 옮겨 주세요.")
        P, J = np.array(self.poses), np.concatenate([g[1] for g in good])
        d = P[:, :3] - self.start[:3]
        arm = np.array([[T[:3, 3] for T in forward(j)] for j in J])
        cam = np.array([(pose_to_mat(p) @ X)[:3, 3] for p in self.poses])
        log.info(f"  실제 위치와 계산의 차이 {gap:.2f}mm (정상)")
        for k, n in enumerate(("앞뒤(x)", "좌우(y)", "위아래(z)")):
            log.info(f"  {n}: 지금 위치에서 {min(d[:, k].min(), 0):+.0f} ~ {max(d[:, k].max(), 0):+.0f}mm")
        log.info(f"  가장 낮은 TCP 높이 {P[:, 2].min():.0f}mm, 가장 큰 기울기 {max(tilt_deg(p) for p in self.poses):.0f}도")
        log.info(f"  팔꿈치 높이 {arm[:, 2, 2].min():.0f} ~ {arm[:, 2, 2].max():.0f}mm, "
              f"카메라 위치 x {cam[:, 0].min():.0f} ~ {cam[:, 0].max():.0f}, y {cam[:, 1].min():.0f} ~ {cam[:, 1].max():.0f}, "
              f"z {cam[:, 2].min():.0f} ~ {cam[:, 2].max():.0f}mm")
        log.info(" ".join(map(str, ("  관절별 최대 회전:", " ".join(f"J{i + 1} {v:.0f}도" for i, v in enumerate(np.abs(J - self.q0).max(0)))))))

    # ---- 움직이기 (run에서만)
    def show(self, note):
        _, bgr, dep = self.ros.frame()
        h, w = bgr.shape[:2]
        if dep is not None:                            # 카메라 앞을 막는 것이 있는지
            mid = dep[h // 6:h * 5 // 6, w // 4:w * 5 // 6]
            if ((mid > 0) & (mid < NEAR)).mean() > 0.01:
                raise Stop(f"카메라 앞 {NEAR / 10:.0f}cm 안에 물체가 있습니다.")
        img = cv2.resize(bgr, None, fx=0.6, fy=0.6)
        cv2.putText(img, note + "   ESC = STOP", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(WINDOW, img)
        if cv2.waitKey(10) & 0xFF == 27:
            raise Stop("Esc를 눌러 멈췄습니다.")

    def move(self, pose, note):
        goal = pose_to_mat(pose)

        def left():
            now = pose_to_mat(self.robot.posx())
            ang = np.degrees(np.linalg.norm(Rotation.from_matrix(now[:3, :3].T @ goal[:3, :3]).as_rotvec()))
            return float(np.linalg.norm(now[:3, 3] - goal[:3, 3])), float(ang)

        self.state()
        mm, deg = left()
        if mm < 0.3 and deg < 0.05:
            return
        limit, base = max(mm / SPEED, deg / TURN) * 2 + 8, self.robot.push()
        t0 = moved = time.monotonic()
        last = (mm, deg)
        try:
            self.robot.call("motion/move_line", pos=[float(v) for v in pose], vel=[SPEED, TURN], acc=[SPEED, TURN],
                            time=0.0, radius=0.0, ref=0, mode=0, blend_type=0, sync_type=1)
            while True:
                self.show(note)
                self.state()
                now = left()
                if np.linalg.norm(self.robot.push() - base) > PUSH_LIMIT:
                    raise Stop("평소보다 큰 힘이 걸렸습니다. 어딘가 닿았는지 확인하세요.")
                if now[0] < 0.5 and now[1] < 0.1 and not self.robot.busy():
                    return
                if abs(now[0] - last[0]) > 0.05 or abs(now[1] - last[1]) > 0.02:
                    last, moved = now, time.monotonic()
                elif time.monotonic() - moved > 2.5:
                    raise Stop("목표에 닿기 전에 로봇이 멈췄습니다.")
                if time.monotonic() - t0 > limit:
                    raise Stop("이동이 예상보다 오래 걸립니다.")
        except BaseException:
            self.robot.stop()
            raise

    def shoot(self):
        t0 = time.monotonic()
        while time.monotonic() - t0 < SETTLE:
            self.show("WAIT")
        before = self.robot.posx()
        bgr, _ = self.fresh()
        after = self.robot.posx()
        if np.abs(np.subtract(before[:3], after[:3])).max() > 0.2:
            raise Stop("찍는 동안 로봇이 움직였습니다.")
        return bgr, after

    def run(self):
        out = os.path.join(HERE, time.strftime("data_%m%d_%H%M%S"))
        os.makedirs(out)
        data = dict(poses=[], file_name=[], K=self.K.tolist(), square=SQUARE, tcp=TCP_NAME)
        cv2.namedWindow(WINDOW)
        self.robot.set_mode(1)                         # 자동 모드
        for i, p in enumerate(self.poses, 1):
            self.move(p, f"MOVING {i}/{len(self.poses)}")
            bgr, pose = self.shoot()
            if corners(bgr, self.ref) is None:
                log.info(f"{i}/{len(self.poses)} 체커보드가 다 안 보여 건너뜀")
                continue
            name = f"{i:02d}.png"
            cv2.imwrite(os.path.join(out, name), bgr)
            data["poses"].append(pose)
            data["file_name"].append(name)
            with open(os.path.join(out, "calibrate_data.json"), "w") as f:
                json.dump(data, f, indent=1)
            log.info(f"{i}/{len(self.poses)} 저장")
        self.move(self.start, "GOING BACK")
        log.info("시작 위치로 돌아왔습니다. 이제 로봇은 움직이지 않습니다.")
        return out


# ---------------------------------------------------------------- 계산

def solve(G, C, method=cv2.CALIB_HAND_EYE_PARK):
    R, t = cv2.calibrateHandEye([g[:3, :3] for g in G], [g[:3, 3] for g in G],
                                [c[:3, :3] for c in C], [c[:3, 3] for c in C], method=method)
    X = np.eye(4)
    X[:3, :3], X[:3, 3] = R, t.ravel()
    return X


def spread(G, C, X, k=1.0):
    """모든 사진에서 체커보드 중앙이 로봇 좌표로 얼마나 흩어지는지. (평균 위치, 거리들)"""
    m = [*(grid().mean(0) * k), 1.0]
    P = np.array([(g @ X @ c @ m)[:3] for g, c in zip(G, C)])
    return P.mean(0), np.linalg.norm(P - P.mean(0), axis=1)


def spread_at(G, C, k):
    """한 칸 크기가 k배였다면 얼마나 흩어지는지"""
    S = [c.copy() for c in C]
    for s in S:
        s[:3, 3] *= k
    return spread(G, S, solve(G, S), k)[1].mean()


def calc(folder):
    with open(os.path.join(folder, "calibrate_data.json")) as f:
        d = json.load(f)
    G, px, ref, size = [], [], None, None
    for name, p in zip(d["file_name"], d["poses"]):
        img = cv2.imread(os.path.join(folder, name))
        size = img.shape[1::-1]
        c = corners(img, ref)
        if c is None:
            log.info(" ".join(map(str, ("체커보드를 찾지 못해 제외:", name))))
            continue
        ref = c[BOARD[0] - 1] - c[0] if ref is None else ref
        G.append(pose_to_mat(p))
        px.append(c)
    if len(G) < 8:
        raise Stop(f"쓸 수 있는 사진이 {len(G)}장뿐입니다.")
    # RealSense 공장 값은 왜곡이 0이라, 기울인 사진일수록 어긋나고 Z가 약 10mm 달라졌다. 그래서 사진으로 다시 구한다.
    K0 = np.array(d["K"])
    rms, K, D, _, _ = cv2.calibrateCamera([grid()] * len(px), px, size, K0.copy(), None,
                                          flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3)
    C = [board_pose(c, K, D) for c in px]
    X = solve(G, C)
    mean, err = spread(G, C, X)
    log.info(f"사진 {len(G)}장, 렌즈 값도 사진으로 구함 (fx {K[0, 0]:.1f}, 공장 값 {K0[0, 0]:.1f}, 오차 {rms:.2f}픽셀)")
    log.info(" ".join(map(str, ("카메라 위치(TCP 기준, mm):", np.round(X[:3, 3], 1)))))
    log.info(f"체커보드가 흩어진 정도: 평균 {err.mean():.2f}mm, 최대 {err.max():.2f}mm")
    log.info(" ".join(map(str, ("체커보드 중앙(로봇 좌표, mm):", np.round(mean, 1)))))

    log.info("[검산]")
    half = np.array([solve(G[i::2], C[i::2])[:3, 3] for i in (0, 1)])
    log.info(" ".join(map(str, ("  사진을 반씩 나눠 계산한 차이(mm):", np.round(np.abs(half[0] - half[1]), 1)))))
    for n, m in (("TSAI", cv2.CALIB_HAND_EYE_TSAI), ("DANIILIDIS", cv2.CALIB_HAND_EYE_DANIILIDIS)):
        log.info(" ".join(map(str, (f"  다른 계산법 {n}:", np.round(solve(G, C, m)[:3, 3], 1)))))
    C0 = [board_pose(c, K0) for c in px]
    X0 = solve(G, C0)
    log.info(" ".join(map(str, ("  공장 렌즈 값을 쓰면:", np.round(X0[:3, 3], 1), f"흩어짐 {spread(G, C0, X0)[1].mean():.2f}mm"))))
    best = min(np.arange(20, 30.01, 0.1), key=lambda s: spread_at(G, C, s / d["square"]))
    log.info(f"  사진에 가장 잘 맞는 한 칸 크기: {best:.1f}mm (넣은 값 {d['square']:.1f}mm)")

    new = os.path.join(folder, "T_gripper2camera_lens.npy")
    np.save(new, X)
    log.info(" ".join(map(str, ("저장:", new))))
    log.info("원래 T_gripper2camera.npy는 바꾸지 않았습니다.")
    return X


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "calc" and len(sys.argv) == 3:
        return calc(sys.argv[2])
    if cmd not in ("check", "run"):
        return print(__doc__)
    rig = Rig()
    try:
        rig.make_plan()
        if cmd == "check":
            return log.info("계획만 확인했습니다. 로봇은 움직이지 않았습니다.")
        log.info("이제 로봇이 움직입니다. 위 범위에 손, 케이블, 벽이 없는지 보고 비상정지 버튼을 잡으세요.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
            return log.info("움직이지 않고 끝냅니다.")
        now = rig.robot.posx()                         # 묻는 동안 팔이 옮겨졌으면 계획이 맞지 않는다
        if np.abs(np.subtract(now[:3], rig.start[:3])).max() > 1:
            raise Stop("계획을 세운 뒤 팔이 움직였습니다. 다시 실행하세요.")
        out = rig.run()
    finally:
        cv2.destroyAllWindows()
        rig.ros.close()
    calc(out)


def cli():
    try:
        main()
    except Stop as e:
        sys.exit(f"\n멈춤: {e}")
    except KeyboardInterrupt:
        sys.exit("\n사용자가 멈췄습니다.")


if __name__ == "__main__":
    cli()
