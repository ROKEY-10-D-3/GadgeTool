#!/usr/bin/env python3
"""
받침 위 너트 구멍을 손목 D435로 찾아, 그리퍼 끝을 구멍 바로 위로 맞춘다. (두산 M0609 + RG2 + D435I, ROS2 Jazzy)

  python3 -m gt_control.nut.nut_drive look      지금 자리에서 한 장 찍어 구멍의 로봇 좌표와 갈 자세만 알려 준다. 로봇은 움직이지 않는다.
  python3 -m gt_control.nut.nut_drive align     웹캠으로 찾고, 그 위로 가서 손목 카메라로 재며 구멍 위까지 맞춘다. 로봇이 움직인다.
  python3 -m gt_control.nut.nut_drive photo F   저장된 손목 사진 F에서 구멍 픽셀만 찾아 본다. 로봇과 카메라가 없어도 된다.

먼저 웹캠(gt_vision.webcam_nut)으로 찾은 자리 위로 팔을 옮겨, 손목 카메라가 바로 아래를 보게 둔다.
roboton과 realsense가 켜져 있어야 한다. TCP는 설정(ruler_hold.yaml의 tcp)과 같아야 한다.
"""
import argparse
import os
import time

import cv2
import numpy as np
from rclpy.logging import get_logger

class RunLog:
    """ROS 2 Logger로 내보내면서, 실행 폴더가 정해졌으면 log.txt에도 남긴다."""

    def __init__(self):
        self.ros, self.file = get_logger("nut_drive"), None

    def start(self, folder):
        self.file = os.path.join(folder, "log.txt")

    def _keep(self, level, text):
        if self.file:
            with open(self.file, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {level} {text}\n")

    def info(self, text):
        self.ros.info(text)
        self._keep("INFO", text)

    def error(self, text):
        self.ros.error(text)
        self._keep("ERROR", text)


log = RunLog()
RUNS = "nut_runs"   # 실행마다 ~/gadgetool_data/nut_runs/날짜_시각_명령/ 에 사진과 log.txt를 남긴다

TIP = 31.0          # TCP에서 닫힌 손끝까지(mm). tool_shoot와 같다
ABOVE = 50.0        # look이 알려 주는 자세: 구멍 위 이만큼(mm)에 손끝
LOOK_ABOVE = 90.0   # align이 멈추는 높이: 구멍 위 이만큼(mm)에 손끝. 카메라가 너트에서 약 30cm라 거리를 잴 수 있다
FIRST_Z = 250.0     # 웹캠으로 찾은 자리 위로 처음 갈 때 TCP 높이(mm)
TOP = 40.0          # 판 윗면에서 너트 윗면까지(mm). 웹캠 좌표를 이 높이로 바꾼다
GOOD = 2.0          # 남은 오차가 이 안(mm)이면 맞춘 것
TRIES = 4           # 재고 옮기기를 이만큼까지 되풀이한다
# ---------------------------------------------------------------- 안전. 이유를 모르고 바꾸지 말 것
SPEED, TURN = 40.0, 20.0      # 직선 이동 속도(mm/초, 도/초)
REACH = (250.0, 720.0)        # 베이스 축에서 TCP까지 수평 거리(mm). 가까우면 몸통에, 멀면 팔을 다 뻗어 특이점에 걸린다
AREA_X, AREA_Y = (80.0, 760.0), (-330.0, 330.0)    # 판(웹캠 맞춤의 테두리)의 대략 범위(mm)
LOWEST_Z = 120.0              # TCP를 이보다 낮게 보내지 않는다(mm)
MAX_STEP = 400.0              # 한 번에 이보다 멀리(mm) 옮기지 않는다
MAX_FIX = 40.0                # 손목 카메라로 고치는 양이 이보다 크면(mm) 다른 것을 찾은 것으로 보고 멈춘다
PUSH_LIMIT = 15.0             # 움직이는 중 이 힘(N)이 더 걸리면 멈춘다
MOVE_TIMEOUT = 30.0           # 한 번 이동이 이보다 오래 걸리면 멈춘다(초)
DARK_V = 70         # 이보다 어두우면(HSV의 V) 검은 너트로 본다
RING_MIN = 300      # 너트의 검은 영역은 이보다 넓다(픽셀)


def find_hole(bgr):
    """빨강 받침 위 검은 너트의 구멍. (구멍 가운데 u, v, 너트 픽셀 마스크, 구멍이 보였는지) 또는 None.

    구멍이 막혀 보이지 않으면 검은 영역의 가운데로 대신한다."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(red)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[k, :4]
    # 빨강 덩어리를 볼록하게 감싸서 그 안의 검은 곳만 본다(바깥의 검은 공구 손잡이는 빠진다).
    # 케이블이 받침을 가로질러 빨강이 끊겨도 너트가 안에 들도록 메우기 대신 볼록 껍질을 쓴다.
    blob = (lab == k).astype(np.uint8) * 255
    cs, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inside = np.zeros_like(blob)
    cv2.drawContours(inside, [cv2.convexHull(np.vstack(cs))], -1, 255, -1)
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, DARK_V)) & inside
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m, dl, ds, dc = cv2.connectedComponentsWithStats(dark)
    if m < 2:
        return None
    # 너트는 둥글다: 가로세로가 비슷한 것 가운데 가장 넓은 것(가로지르는 케이블 조각은 길쭉해서 빠진다)
    w, h = ds[1:, cv2.CC_STAT_WIDTH], ds[1:, cv2.CC_STAT_HEIGHT]
    round_ = (np.minimum(w, h) / np.maximum(w, h)) > 0.6
    j = 1 + int(np.argmax(ds[1:, cv2.CC_STAT_AREA] * round_))
    if not round_[j - 1] or ds[j, cv2.CC_STAT_AREA] < RING_MIN:
        return None
    ring = (dl == j).astype(np.uint8)
    # 구멍: 너트 고리 안쪽의 구멍(자식 윤곽)
    cs, tree = cv2.findContours(ring * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    holes = [c for c, t in zip(cs, tree[0]) if t[3] >= 0 and cv2.contourArea(c) > 20]
    if holes:
        c = max(holes, key=cv2.contourArea)
        mo = cv2.moments(c)
        return mo["m10"] / mo["m00"], mo["m01"] / mo["m00"], ring.astype(bool), True
    # 구멍 속이 어둡게 보여 고리와 붙으면 바깥 원의 가운데를 쓴다
    (u, v), _ = cv2.minEnclosingCircle(max(cs, key=cv2.contourArea))
    return float(u), float(v), ring.astype(bool), False


def to_base(u, v, z, K, T):
    """카메라 픽셀(u, v)과 거리 z(mm) -> 로봇 좌표"""
    P = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0])
    return (T @ P)[:3]


def aim(K, T, z):
    """카메라 화면 한가운데의 시선이 높이 z인 면과 만나는 로봇 좌표(XY)"""
    ray = T[:3, :3] @ np.linalg.inv(K) @ [K[0, 2], K[1, 2], 1.0]
    return (T[:3, 3] + ray * (z - T[2, 3]) / ray[2])[:2]


def draw(bgr, found):
    out = bgr.copy()
    if found is None:
        cv2.putText(out, "no nut", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        return out
    u, v, ring, hole = found
    out[ring] = (0.5 * out[ring] + [0, 127, 0]).astype(np.uint8)
    cv2.drawMarker(out, (round(u), round(v)), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
    h, w = out.shape[:2]
    cv2.drawMarker(out, (w // 2, h // 2), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 20, 1)
    cv2.putText(out, f"hole ({u:.0f}, {v:.0f}){'' if hole else ' ?'}", (round(u) + 15, round(v) - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    return out


def safe_goal(goal, now):
    """가도 되는 자세인지. 아니면 까닭(문자열), 되면 None. 로봇 없이 시험할 수 있게 따로 뺐다."""
    x, y, z = goal[:3]
    if not (AREA_X[0] <= x <= AREA_X[1] and AREA_Y[0] <= y <= AREA_Y[1]):
        return f"목표 ({x:.0f}, {y:.0f})가 판 범위 X{AREA_X} Y{AREA_Y} 밖입니다."
    r = float(np.hypot(x, y))
    if not REACH[0] <= r <= REACH[1]:
        return f"목표 ({x:.0f}, {y:.0f})가 베이스에서 {r:.0f}mm라 팔이 닿기 좋은 거리 {REACH[0]:.0f}~{REACH[1]:.0f}mm 밖입니다."
    if z < LOWEST_Z:
        return f"목표 높이 {z:.0f}mm가 {LOWEST_Z:.0f}mm보다 낮습니다."
    step = float(np.linalg.norm(np.subtract(goal[:3], now[:3])))
    if step > MAX_STEP:
        return f"한 번에 {step:.0f}mm를 옮기려 합니다({MAX_STEP:.0f}mm까지)."
    return None


def hover(P, pose, above):
    """구멍 윗면 P 위 above(mm)에 손끝이 오는 TCP 자세. 손목 방향은 지금 그대로."""
    return [float(P[0]), float(P[1]), float(P[2] + above + TIP), *[float(a) for a in pose[3:6]]]


class Arm:
    """로봇, 손목 카메라, 손-눈 맞춤 값"""

    def __init__(self, tag):
        from gt_control.common import settings
        from gt_control.common.robot import Robot, Ros, Stop
        self.Stop = Stop
        self.cfg = settings.load()
        self.X = np.load(settings.path(self.cfg["calibration"]))      # TCP에서 본 카메라
        self.folder = os.path.join(settings.DATA_DIR, RUNS, time.strftime("%m%d_%H%M%S_") + tag)
        os.makedirs(self.folder, exist_ok=True)
        log.start(self.folder)
        log.info(f"기록 폴더: {self.folder}")
        self.ros = Ros()
        try:
            self.robot = Robot(self.ros)
            self.ros.wait_camera()
        except BaseException:
            self.ros.close()
            raise
        fx, fy, cx, cy = self.ros.K
        self.K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])

    def close(self):
        self.ros.close()

    def check_stop(self):
        """말로 시킬 때 gt_task가 멈추라는 말을 여기서 본다."""

    def ready(self):
        """움직여도 되는 상태인지 보고 지금 자세를 돌려준다."""
        from gt_control.common.robot import OK_STATES, STATE_NAMES, tilt_deg
        s = self.robot.state()
        if s not in OK_STATES:
            raise self.Stop(f"로봇 상태가 '{STATE_NAMES.get(s, s)}'입니다. 티치펜던트를 확인하세요.")
        if self.robot.tcp() != self.cfg["tcp"]:
            raise self.Stop(f"TCP가 '{self.robot.tcp()}'입니다. 펜던트에서 {self.cfg['tcp']}을 선택한 뒤 다시 실행하세요.")
        pose = self.robot.posx()
        if tilt_deg(pose) > 10:
            raise self.Stop(f"그리퍼가 {tilt_deg(pose):.0f}도 기울어 있습니다. 바로 아래를 보게 한 뒤 다시 실행하세요.")
        return pose

    def shot(self):
        """멈춘 자리에서 부른 뒤에 찍힌 컬러와 거리 한 장, 그때의 TCP 자세"""
        pose = self.robot.posx()
        t0 = time.monotonic()
        while True:
            self.check_stop()
            t, bgr, dep = self.ros.frame()
            if t > t0 + 0.15 and dep is not None:
                break
            if time.monotonic() - t0 > 3:
                raise self.Stop("새 카메라 영상이 오지 않습니다.")
            time.sleep(0.02)
        if np.abs(np.array(self.robot.posx()[:3]) - pose[:3]).max() > 0.5:
            raise self.Stop("찍는 동안 팔이 움직였습니다.")
        return bgr, dep, pose

    def measure(self, tag, shots=3):
        """손목 카메라로 구멍 윗면의 로봇 좌표, 그때의 TCP 자세, 화면 한가운데가 보는 점(XY).
        shots장을 찍어 가운데값을 쓰고, 서로 3mm 넘게 다르면 잘못 찾은 것으로 보고 멈춘다. 사진을 남긴다."""
        from gt_control.common.robot import pose_to_mat
        got = []
        for k in range(shots):
            bgr, dep, pose = self.shot()
            found = find_hole(bgr)
            name = os.path.join(self.folder, f"wrist_{tag}" + (f"_{k + 1}" if k else ""))
            cv2.imwrite(name + ".png", bgr)
            cv2.imwrite(name + "_marked.png", draw(bgr, found))
            if k == 0:
                log.info(f"손목 사진: {name}_marked.png")
            if found is None:
                raise self.Stop("손목 카메라에서 너트를 못 찾았습니다. 표시한 사진을 보세요.")
            u, v, ring, hole = found
            z = dep[ring].astype(float)
            z = z[z > 100]                                    # 0은 거리를 못 잰 곳
            if len(z) < 30:
                raise self.Stop(f"너트까지 거리를 잴 수 없습니다(쓸 만한 점 {len(z)}개). D435는 28cm보다 가까우면 못 잽니다.")
            dist = float(np.median(z))
            T = pose_to_mat(pose) @ self.X
            got.append(to_base(u, v, dist, self.K, T))
            if k == 0:
                log.info(f"구멍 픽셀 ({u:.0f}, {v:.0f}){'' if hole else ' (구멍이 안 보여 너트 가운데로 대신)'}, 카메라에서 {dist:.0f}mm")
        got = np.array(got)
        P = np.median(got, axis=0)
        spread = float(np.linalg.norm(got[:, :2] - P[:2], axis=1).max())
        if spread > 3.0:
            raise self.Stop(f"{shots}장에서 잰 구멍 자리가 {spread:.1f}mm까지 다릅니다. 표시한 사진을 보세요.")
        C = aim(self.K, T, P[2])
        log.info(f"구멍 윗면 x={P[0]:.1f} y={P[1]:.1f} z={P[2]:.1f} ({shots}장 차이 {spread:.1f}mm), 화면 가운데가 보는 곳 ({C[0]:.1f}, {C[1]:.1f})")
        return P, pose, C

    def move(self, goal, note):
        """곧게 옮기고 멈출 때까지 지켜본다. 힘이 걸리거나 오래 걸리거나 Ctrl+C면 세운다."""
        now = self.robot.posx()
        why = safe_goal(goal, now)
        if why:
            raise self.Stop(why)
        if np.linalg.norm(np.subtract(goal[:3], now[:3])) < 1.0:
            log.info(f"{note}: 이미 그 자리입니다.")
            return
        log.info(f"{note}: ({now[0]:.1f}, {now[1]:.1f}, {now[2]:.1f}) → ({goal[0]:.1f}, {goal[1]:.1f}, {goal[2]:.1f})")
        base = self.robot.push()
        self.check_stop()
        try:
            self.robot.start_line(goal, SPEED, TURN)
            t0 = time.monotonic()
            while not self.robot.busy():                      # 받은 뒤 움직이기 시작할 때까지
                self.check_stop()
                if np.linalg.norm(np.subtract(self.robot.posx()[:3], now[:3])) > 1:
                    break
                if time.monotonic() - t0 > 2.0:
                    from gt_control.common.robot import STATE_NAMES
                    st = self.robot.state()
                    raise self.Stop(f"로봇이 명령을 받고도 움직이지 않습니다(상태 '{STATE_NAMES.get(st, st)}'). "
                                    "펜던트에 알림(특이점, 작업 영역, 관절 한계)이 떴는지 보세요.")
                time.sleep(0.05)
            while self.robot.busy():
                self.check_stop()
                if np.linalg.norm(self.robot.push() - base) > PUSH_LIMIT:
                    raise self.Stop(f"움직이는 중 힘이 {PUSH_LIMIT:.0f}N 넘게 걸렸습니다. 무언가에 닿았는지 보세요.")
                if time.monotonic() - t0 > MOVE_TIMEOUT:
                    raise self.Stop("이동이 너무 오래 걸립니다.")
                time.sleep(0.05)
        except BaseException:
            self.robot.stop()
            raise
        got = self.robot.posx()
        if np.linalg.norm(np.subtract(got[:3], goal[:3])) > 2:
            raise self.Stop(f"목표에 닿지 못했습니다: ({got[0]:.1f}, {got[1]:.1f}, {got[2]:.1f})")
        time.sleep(0.5)                                       # 흔들림이 가라앉게


def look(args):
    arm = Arm("look")
    try:
        pose = arm.ready()
        P, pose, _ = arm.measure("look")
    finally:
        arm.close()
    goal = hover(P, pose, ABOVE)
    log.info(f"지금 TCP: x={pose[0]:.1f} y={pose[1]:.1f} z={pose[2]:.1f} → 옮길 양 dx={P[0] - pose[0]:+.1f} dy={P[1] - pose[1]:+.1f}")
    print("\n손끝을 구멍 위 {:.0f}mm로 옮기는 명령 (로봇이 움직임, 확인 후 실행):".format(ABOVE))
    print('ros2 service call /dsr01/dsr_controller2/motion/move_line dsr_msgs2/srv/MoveLine '
          f'"{{pos: [{goal[0]:.1f}, {goal[1]:.1f}, {goal[2]:.1f}, {goal[3]:.2f}, {goal[4]:.2f}, {goal[5]:.2f}], '
          'vel: [30.0, 20.0], acc: [30.0, 20.0], time: 0.0, radius: 0.0, ref: 0, mode: 0, blend_type: 0, sync_type: 0}"')


def webcam_spot(top, device, folder):
    """웹캠으로 한 장 찍어 너트 윗면의 로봇 좌표 (x, y, z). 사진과 표시한 그림을 folder에 남긴다. 로봇이 서 있을 때만 부른다."""
    from gt_vision import webcam_nut
    from gt_vision.coordinate_transform import Webcam
    img = webcam_nut.shoot(device)
    webcam, size = Webcam.load(), img.shape[1::-1]

    def on_board(nut):                                        # 판 밖의 빨강·노랑(펜던트 비상정지 버튼 등)은 뺀다
        got = webcam_nut.where(nut, webcam, top, size)
        ok = got is not None and (webcam.board is None or webcam.on_board(got[0], got[1]))
        if not ok:
            log.info(f"판 밖의 후보를 뺐습니다: 웹캠 픽셀 ({nut.u:.0f}, {nut.v:.0f})")
        return ok
    nut = webcam_nut.find(img, on_board)
    cv2.imwrite(os.path.join(folder, "webcam.png"), img)
    cv2.imwrite(os.path.join(folder, "webcam_marked.png"), webcam_nut.draw(img, nut))
    log.info(f"웹캠 사진: {folder}/webcam_marked.png")
    if nut is None:
        return None
    log.info(f"웹캠 픽셀 ({nut.u:.0f}, {nut.v:.0f}){'' if nut.dark else ' (검은 볼트를 못 보고 빨강 윗면 가운데로 대신)'}")
    return webcam_nut.where(nut, webcam, top, size)


def summary(folder, row):
    """실행 결과 한 줄을 nut_runs/runs.csv에 덧붙인다(여러 번 견주기용)."""
    import csv
    path = os.path.join(os.path.dirname(folder), "runs.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["folder", "result", "start_x", "start_y", "webcam_x", "webcam_y",
                        "hole_x", "hole_y", "hole_z", "webcam_err_x", "webcam_err_y", "fixes", "last_dx", "last_dy", "note"])
        w.writerow([os.path.basename(folder), *row])


def align(args):
    from gt_control.common.robot import Stop
    arm = Arm("align")
    try:
        aim_at(arm, args)
    except Stop as e:
        log.error(f"멈춤: {e}")
        raise SystemExit(1)
    except KeyboardInterrupt:
        log.error("Ctrl+C로 멈췄습니다.")
        raise SystemExit(1)
    finally:
        arm.close()


def aim_at(arm, args):
    """손끝을 너트 구멍 위 LOOK_ABOVE에 맞춘다. 못 하면 Stop. 결과는 runs.csv에 남긴다."""
    from gt_control.common.robot import Stop
    row = {"result": "fail", "start": None, "webcam": None, "hole": None, "fixes": 0, "last": None, "note": ""}
    try:
        pose = arm.ready()
        row["start"] = pose[:2]
        log.info(f"시작 TCP: ({pose[0]:.1f}, {pose[1]:.1f}, {pose[2]:.1f}), 손목 ({pose[3]:.2f}, {pose[4]:.2f}, {pose[5]:.2f})")
        if args.x is not None:
            spot = (args.x, args.y, None)
            log.info(f"주어진 자리 ({args.x:.1f}, {args.y:.1f})로 갑니다.")
        else:
            spot = webcam_spot(args.top, args.device, arm.folder)
            if spot is None:
                raise Stop("웹캠에서 받침을 못 찾았습니다.")
            log.info(f"웹캠으로 찾은 너트: x={spot[0]:.1f} y={spot[1]:.1f} z={spot[2]:.1f}")
        row["webcam"] = spot[:2]
        arm.move([spot[0], spot[1], FIRST_Z, *pose[3:6]], "웹캠으로 찾은 자리 위로")
        # 너트가 손목 화면 한가운데에 오도록 같은 높이에서 옮긴다. 가운데에서 재야 가장 정확하고,
        # 화면 아래쪽에 늘어진 로봇 케이블에 가리지 않는다. 그다음 손끝을 구멍 위로 한 번에 옮긴다.
        for i in range(1, TRIES + 1):
            P, pose, C = arm.measure(f"try{i}")
            off = P[:2] - C
            log.info(f"{i}번째: 화면 가운데까지 남은 양 dx={off[0]:+.1f} dy={off[1]:+.1f}mm")
            row["hole"], row["last"], row["fixes"] = P, off, i - 1
            if i > 1 and np.hypot(*off) > MAX_FIX:
                raise Stop(f"고칠 양 {np.hypot(*off):.0f}mm가 너무 큽니다. 다른 것을 찾았을 수 있습니다.")
            if np.hypot(*off) <= GOOD:
                goal = hover(P, pose, LOOK_ABOVE)
                arm.move(goal, f"손끝을 구멍 위 {LOOK_ABOVE:.0f}mm로")
                log.info(f"맞췄습니다. 구멍 윗면 x={P[0]:.1f} y={P[1]:.1f} z={P[2]:.1f}, "
                         f"TCP ({goal[0]:.1f}, {goal[1]:.1f}, {goal[2]:.1f})")
                row["result"] = "ok"
                return
            arm.move([pose[0] + off[0], pose[1] + off[1], *pose[2:6]], f"{i}번째: 너트를 화면 가운데로")
        raise Stop(f"{TRIES}번 옮겨도 너트가 화면 가운데 {GOOD:.0f}mm 안에 들지 않았습니다.")
    except Stop as e:
        row["note"] = str(e)
        raise
    except KeyboardInterrupt:
        row["note"] = "Ctrl+C"
        raise
    finally:
        f = lambda v, i: "" if v is None else f"{v[i]:.1f}"
        err = lambda i: "" if row["webcam"] is None or row["hole"] is None else f"{row['webcam'][i] - row['hole'][i]:+.1f}"
        summary(arm.folder, [row["result"], f(row["start"], 0), f(row["start"], 1), f(row["webcam"], 0), f(row["webcam"], 1),
                             f(row["hole"], 0), f(row["hole"], 1), f(row["hole"], 2), err(0), err(1), row["fixes"],
                             f(row["last"], 0), f(row["last"], 1), row["note"]])
        log.info(f"결과를 {os.path.dirname(arm.folder)}/runs.csv에 덧붙였습니다.")


def photo(args):
    bgr = cv2.imread(args.file)
    if bgr is None:
        raise SystemExit(f"사진을 못 읽음: {args.file}")
    found = find_hole(bgr)
    print(None if found is None else f"구멍 픽셀 ({found[0]:.1f}, {found[1]:.1f}), 구멍 보임={found[3]}")
    if args.out:
        cv2.imwrite(args.out, draw(bgr, found))


def main():
    p = argparse.ArgumentParser(description="손목 D435로 너트 구멍 찾기")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("look", help="한 장 찍어 구멍 좌표와 갈 자세만 알려 준다. 로봇 안 움직임")
    al = sub.add_parser("align", help="웹캠으로 찾고 손목 카메라로 구멍 위까지 맞춘다. 로봇이 움직인다")
    al.add_argument("--top", type=float, default=TOP, help="판 윗면에서 너트 윗면까지(mm)")
    al.add_argument("--device", default="/dev/video0")
    al.add_argument("--x", type=float, help="웹캠 대신 이 자리(mm)에서 시작")
    al.add_argument("--y", type=float)
    ph = sub.add_parser("photo", help="저장된 사진에서 구멍 픽셀 찾기")
    ph.add_argument("file")
    ph.add_argument("--out")
    a = p.parse_args()
    {"look": look, "align": align, "photo": photo}[a.cmd](a)


if __name__ == "__main__":
    main()
