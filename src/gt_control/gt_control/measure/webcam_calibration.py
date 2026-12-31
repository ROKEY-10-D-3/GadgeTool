#!/usr/bin/env python3
"""
고정된 웹캠(C270)을 로봇 베이스 좌표에 맞춘다. 로봇은 움직이지 않고, 지금 자세를 읽기만 한다.

  python3 -m gt_control.measure.webcam_calibration lens      웹캠 앞에서 체커보드를 기울여 들어 렌즈를 잰다. 처음 한 번만
  python3 -m gt_control.measure.webcam_calibration shoot     판 위의 체커보드를 손목 카메라와 웹캠으로 함께 찍어 맞춘다
  python3 -m gt_control.measure.webcam_calibration board     판의 네 꼭짓점을 클릭해 테두리를 정한다
  python3 -m gt_control.measure.webcam_calibration click 점.yaml    체커보드 대신, 좌표를 아는 점을 순서대로 클릭해 맞춘다
                                                          (파일 내용: 베이스 XY(mm)의 목록. - [350, 100])

체커보드는 안쪽 꼭짓점 10x7이다. 한 칸이 25mm가 아니면 shoot에 --square로 실제 길이를 적는다.
인쇄할 때 줄어드는 일이 많으니 자로 11칸을 재서 11로 나눈다. 결과는 기록 폴더(~/gadgetool_data)의 webcam.json에 남는다.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml
from gt_vision.coordinate_transform import BadCalibration, Webcam, default_file, errors, fit, plane
from rclpy.logging import get_logger

from gt_control.common import settings
from gt_control.common.auto_calib import BOARD, SQUARE, TCP_NAME, board_pose, corners, grid
from gt_control.common.robot import Robot, Ros, Stop, pose_to_mat
from gt_control.common.tool_shoot import TIP, Pen

log = get_logger("webcam_calibration")

NAME, SIZE = "C270", (1280, 720)
LENS_SHOTS, SHOTS = 15, 4     # 렌즈를 잴 때와 맞출 때 필요한 장수
FLOOR_GAP, LEAN = 15.0, 3.0   # 손목 카메라로 본 체커보드의 높이(mm)와 기울기(도)가 책상과 이보다 다르면 쓰지 않는다
STILL = 0.05                  # 찍는 동안 관절이 이보다 움직였으면(도) 다시 찍는다
WINDOW = "webcam"
WHITE, GREEN, RED = (255, 255, 255), (0, 220, 0), (0, 0, 255)


def lens_file():
    return os.path.join(settings.DATA_DIR, "webcam_lens.json")


# ---------------------------------------------------------------- 계산

def same_order(bgr, c):
    """첫 칸이 늘 검은 칸이 되게 꼭짓점 순서를 맞춘다. 두 카메라가 체커보드를 반대쪽에서 봐도 같은 꼭짓점이 처음이 된다."""
    cell = 16
    to = grid()[:, :2] / grid()[:, :2].max(0) * [(BOARD[0] - 1) * cell, (BOARD[1] - 1) * cell]
    H = cv2.findHomography(c, to.astype(np.float32))[0]
    flat = cv2.warpPerspective(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), H, ((BOARD[0] - 1) * cell, (BOARD[1] - 1) * cell))
    mean = flat.reshape(BOARD[1] - 1, cell, BOARD[0] - 1, cell)[:, 4:12, :, 4:12].mean((1, 3))
    dark = np.add.outer(np.arange(BOARD[1] - 1), np.arange(BOARD[0] - 1)) % 2 == 0
    return c if mean[dark].mean() < mean[~dark].mean() else c[::-1].copy()


def see(bgr):
    """체커보드 꼭짓점. 작게 보이면 키워서 한 번 더 찾는다."""
    c = corners(bgr)
    if c is None:
        c = corners(cv2.resize(bgr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        c = None if c is None else (c + 0.5) / 2 - 0.5
    return None if c is None else same_order(bgr, c.astype(np.float32))


def in_base(c, K, camera, table, square=SQUARE):
    """손목 카메라에서 본 꼭짓점의 베이스 좌표(70x3). 책상에 평평하게 놓이지 않았으면 Stop."""
    T = board_pose(c, K)
    T[:3, 3] *= square / SQUARE                              # 칸이 작으면 그만큼 가까이 있는 것이다
    T = camera @ T
    P = grid() * square / SQUARE @ T[:3, :3].T + T[:3, 3]
    lean = np.degrees(np.arccos(min(1.0, abs(T[2, 2]))))
    gap = P[:, 2].mean() - table
    if lean > LEAN or abs(gap) > FLOOR_GAP:
        raise Stop(f"체커보드가 책상 면과 다릅니다(높이 차이 {gap:+.1f}mm, 기울기 {lean:.1f}도). "
                   "한 칸의 길이(--square), 평평한지, 손목 카메라를 건드린 적이 없는지 확인하세요.")
    return P


def solve(shots, lens=None, checks=()):
    """[(웹캠 픽셀 70x2, 베이스 좌표 70x3)] -> webcam.json에 쓸 내용. checks는 검증에만 쓴다."""
    K, dist = (None, None) if lens is None else (np.array(lens["K"]), np.array(lens["dist"]))

    def model(some):
        px, P = np.concatenate([s[0] for s in some]).astype(float), np.concatenate([s[1] for s in some]).astype(float)
        flat = px if K is None else cv2.undistortPoints(px.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
        H, used = fit(flat, P[:, :2])
        pose = None
        if K is not None:
            ok, r, t = cv2.solvePnP(P[used], px[used].reshape(-1, 1, 2), K, dist)
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
            H = plane(K, pose, P[:, 2].mean())               # 체커보드를 놓지 않은 구석까지 넓혀도 덜 휜다
        return dict(size=list(SIZE), H=H.tolist(), plane_z=float(P[:, 2].mean()), K=None if K is None else K.tolist(),
                    dist=None if K is None else dist.tolist(), pose=None if pose is None else pose.tolist(), board=None)
    data = model(shots)
    pairs = [(data, s) for s in checks]
    how = "검증용으로 찍은 것"
    if not pairs and len(shots) >= 3:                        # 한 장씩 빼고 맞춘 뒤, 뺀 장으로 확인한다
        pairs, how = [(model([s for s in shots if s is not one]), one) for one in shots], "한 장씩 빼고 확인"
    if pairs:
        got = np.concatenate([Webcam(m).to_world(s[0]) for m, s in pairs])
        data["check"] = dict(errors(got, np.concatenate([s[1][:, :2] for _, s in pairs])), how=how)
    return data


# ---------------------------------------------------------------- 화면과 장치

def cam_number():
    """웹캠의 장치 번호(/dev/video뒤의 숫자)"""
    root = "/sys/class/video4linux"
    found = sorted(int(d[5:]) for d in os.listdir(root) if NAME in open(f"{root}/{d}/name").read() and open(f"{root}/{d}/index").read().strip() == "0")
    if not found:
        raise Stop(f"{NAME} 웹캠을 찾지 못했습니다. USB를 확인하세요.")
    return found[0]


class Cam:
    def __init__(self):
        self.cap = cv2.VideoCapture(cam_number(), cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.read()

    def read(self):
        ok, img = self.cap.read()
        if not ok:
            raise Stop("웹캠 영상이 오지 않습니다. ffplay 같은 다른 프로그램이 웹캠을 쓰고 있으면 끄세요.")
        if img.shape[1::-1] != SIZE:
            raise Stop(f"웹캠 영상이 {SIZE}가 아니라 {img.shape[1::-1]}입니다.")
        return img

    def fresh(self):
        for _ in range(5):                                   # 쌓여 있던 옛 영상을 버린다
            img = self.read()
        return img

    def close(self):
        self.cap.release()


def save(file, data):
    if os.path.exists(file):
        os.replace(file, file + ".old")
    with open(file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    log.info(f"저장: {file} (전에 있던 것은 .old로 남김)")


def read_lens():
    if not os.path.exists(lens_file()):
        log.warning("렌즈를 재지 않아 왜곡과 공구 높이를 보정하지 못합니다. lens를 먼저 하는 것이 좋습니다.")
        return None
    with open(lens_file(), encoding="utf-8") as f:
        return json.load(f)


def lens(cam, pen):
    """체커보드를 여러 방향으로 기울이면 알아서 찍는다."""
    seen, last = [], None
    while len(seen) < LENS_SHOTS:
        img = cam.read()
        c = corners(img)
        text = "체커보드 전체가 보이게 들어 주세요"
        if c is not None:
            cv2.drawChessboardCorners(img, BOARD, c.reshape(-1, 1, 2), True)
            still = last is not None and np.abs(c - last).max() < 1.5
            new = all(min(np.abs(c - s).max(), np.abs(c[::-1] - s).max()) > 50 for s in seen)
            text = "좋아요. 다른 곳으로 옮기고 다르게 기울여 주세요" if not new else "잠깐 멈춰 주세요"
            if still and new:
                seen.append(c)
        last = c
        cv2.imshow(WINDOW, pen.write(img, [(f"렌즈 {len(seen)}/{LENS_SHOTS}  {text}  [Esc = 끝내기]", 14, 8, WHITE, 28)]))
        if cv2.waitKey(1) & 0xFF == 27:
            raise Stop("Esc를 눌러 멈췄습니다.")
    data = solve_lens(seen)
    log.info(f"렌즈: 초점거리 {data['K'][0][0]:.0f}픽셀, 오차 {data['error']:.2f}픽셀(1보다 작아야 좋음)")
    save(lens_file(), data)


def solve_lens(seen):
    n = len(seen)
    e, K, dist, *_, view = cv2.calibrateCameraExtended([grid()] * n, [c.reshape(-1, 1, 2) for c in seen], SIZE, None, None, flags=cv2.CALIB_FIX_K3)
    if e > 1.5:
        raise Stop(f"렌즈 오차가 {e:.1f}픽셀로 큽니다. 체커보드가 휘지 않게 들고 다시 해 주세요.")
    return dict(size=list(SIZE), K=K.tolist(), dist=dist.ravel().tolist(), error=float(e), time=time.strftime("%Y-%m-%d %H:%M:%S"))


class Wrist:
    """손목 카메라 영상과 그때의 자세. 읽기만 한다."""

    def __init__(self):
        self.cfg = settings.load()
        self.X, self.table = np.load(settings.path(self.cfg["calibration"])), self.cfg["table_z"] - TIP
        self.ros = Ros()
        try:
            self.ros.wait_camera()
            self.robot = Robot(self.ros)
            if self.robot.tcp() != TCP_NAME:
                raise Stop(f"로봇의 TCP가 {TCP_NAME}이 아닙니다({self.robot.tcp()}). 펜던트에서 고친 뒤 다시 실행하세요.")
        except BaseException:
            self.ros.close()
            raise

    def shot(self):
        """(영상, K 3x3, 베이스에서 본 카메라 4x4)"""
        before, asked = self.robot.posj(), time.monotonic()
        while self.ros.color[0] < asked + 0.3:               # 부른 뒤에 찍힌 영상을 기다린다
            if time.monotonic() - asked > 3:
                raise Stop("손목 카메라 영상이 끊겼습니다.")
            time.sleep(0.02)
        img, pose = self.ros.frame()[1], self.robot.posx()
        if np.abs(self.robot.posj() - before).max() > STILL:
            raise Stop("찍는 동안 로봇이 움직였습니다. 멈춘 뒤 다시 찍어 주세요.")
        fx, fy, cx, cy = self.ros.K
        return img, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), pose_to_mat(pose) @ self.X


def shoot(cam, pen, square=SQUARE):
    wrist = Wrist()
    shots, checks, text, color = [], [], "체커보드를 판에 놓고 스페이스를 누르세요", WHITE
    try:
        while True:
            img, small = cam.read(), cv2.resize(wrist.ros.frame()[1], (426, 240))
            for px, _ in shots + checks:
                cv2.polylines(img, [np.int32(px[[0, BOARD[0] - 1, -1, -BOARD[0]]])], True, GREEN, 2)
            img[-240:, -426:] = small
            cv2.imshow(WINDOW, pen.write(img, [
                (f"맞추기 {len(shots)}장(최소 {SHOTS}), 검증 {len(checks)}장", 14, 8, WHITE, 28), *((line, 14, 44 + 34 * i, color, 28) for i, line in enumerate(text.replace("). ", ").\n").split("\n"))),
                ("스페이스 = 찍기, v = 검증용으로 찍기, u = 마지막 것 취소, Enter = 계산, Esc = 끝내기", 14, 686, WHITE, 22)]))
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                raise Stop("Esc를 눌러 멈췄습니다. 저장하지 않았습니다.")
            if key == ord("u") and (shots or checks):
                (checks or shots).pop()
                text, color = "마지막 것을 지웠습니다", WHITE
            if key in (10, 13):
                if len(shots) >= SHOTS:
                    break
                text, color = f"{SHOTS}장 이상 찍어야 합니다", RED
            if key in (32, ord("v")):
                try:
                    hand, K, camera = wrist.shot()
                    a, b = see(hand), see(cam.fresh())
                    if a is None or b is None:
                        raise Stop("체커보드가 보이지 않습니다: " + ", ".join(n for n, c in (("손목 카메라", a), ("웹캠", b)) if c is None))
                    P = in_base(a, K, camera, wrist.table, square)
                    (shots if key == 32 else checks).append((b, P))
                    text, color = f"찍음: x {P[:, 0].mean():.0f}, y {P[:, 1].mean():.0f}, 높이 {P[:, 2].mean():.1f}mm. 다른 곳으로 옮기세요", GREEN
                except Stop as e:
                    text, color = str(e), RED
                log.info(text)
    finally:
        wrist.ros.close()
    with open(os.path.join(settings.DATA_DIR, time.strftime("webcam_shots_%m%d_%H%M%S.json")), "w") as f:
        json.dump({k: [[np.asarray(v).tolist() for v in s] for s in some] for k, some in (("shots", shots), ("checks", checks))}, f)
    data = solve(shots, read_lens(), checks)
    data["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    finish(data)


def finish(data):
    if data.get("check"):
        c = data["check"]
        log.info(f"오차({c['how']}, 점 {c['count']}개): 평균 {c['mean']:.1f}, 최대 {c['max']:.1f}, RMSE {c['rmse']:.1f}mm")
    save(default_file(), data)


def pick(cam, pen, count, title):
    """영상에서 점 count개를 클릭한다."""
    points = []
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, lambda e, u, v, *_: points.append((u, v)) if e == cv2.EVENT_LBUTTONDOWN and len(points) < count else None)
    while True:
        img = cam.read()
        marks = [(title(len(points)), 14, 8, WHITE, 28), ("u = 마지막 점 취소, r = 모두 지우기, Enter = 끝, Esc = 그만두기", 14, 686, WHITE, 22)]
        for i, (u, v) in enumerate(points):
            cv2.drawMarker(img, (u, v), RED, cv2.MARKER_CROSS, 16, 2)
            marks.append((f"{i + 1} ({u}, {v})", u + 10, v - 26, RED, 22))
        cv2.imshow(WINDOW, pen.write(img, marks))
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            raise Stop("Esc를 눌러 멈췄습니다. 저장하지 않았습니다.")
        if key == ord("u") and points:
            points.pop()
        if key == ord("r"):
            points.clear()
        if key in (10, 13) and len(points) == count:
            return np.array(points, float)


def board(cam, pen):
    with open(default_file(), encoding="utf-8") as f:
        data = json.load(f)
    px = pick(cam, pen, 4, lambda n: f"판의 꼭짓점을 둘레를 따라 차례로 클릭하세요 ({n}/4)")
    data["board"] = Webcam(data).to_world(px).tolist()
    if not cv2.isContourConvex(np.float32(data["board"])):
        raise Stop("꼭짓점 순서가 엇갈렸습니다. 둘레를 따라 차례로 클릭하세요.")
    side = np.linalg.norm(np.diff(data["board"] + data["board"][:1], axis=0), axis=1)
    log.info("판의 네 변: " + ", ".join(f"{s:.0f}" for s in side) + "mm. 줄자로 잰 길이와 비교해 보세요.")
    save(default_file(), data)


def click(cam, pen, file):
    with open(file, encoding="utf-8") as f:
        XY = np.array(yaml.safe_load(f), float).reshape(-1, 2)
    px = pick(cam, pen, len(XY), lambda n: f"{n}/{len(XY)}  다음 점: x {XY[n][0]:g}, y {XY[n][1]:g}" if n < len(XY) else "다 찍었습니다. Enter를 누르세요")
    data = solve([(px, np.c_[XY, np.full(len(XY), settings.load()["table_z"] - TIP)])], read_lens())
    data["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    log.warning("클릭으로 맞춘 것은 오차를 확인하지 않았습니다.")
    finish(data)


def main():
    p = argparse.ArgumentParser(prog="webcam_calibration", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("lens", "shoot", "board", "click"))
    p.add_argument("points", nargs="?", help="click에서 쓸 좌표 파일")
    p.add_argument("--square", type=float, default=SQUARE, help=f"체커보드 한 칸의 실제 길이(mm), 기본 {SQUARE:g}")
    a = p.parse_args()
    if not 5 <= a.square <= 100:
        p.error("--square는 5에서 100 사이여야 합니다")
    if (a.what == "click") != bool(a.points):
        p.error("좌표 파일은 click에만, 꼭 하나 적습니다")
    if a.what == "board" and not os.path.exists(default_file()):
        raise Stop("shoot을 먼저 하세요.")
    cam = Cam()
    try:
        {"lens": lens, "shoot": lambda c, q: shoot(c, q, a.square), "board": board, "click": lambda c, q: click(c, q, a.points)}[a.what](cam, Pen())
    finally:
        cam.close()
        cv2.destroyAllWindows()


def cli():
    try:
        main()
    except (Stop, BadCalibration) as e:
        sys.exit(f"\n멈춤: {e}")
    except KeyboardInterrupt:
        sys.exit("\n사용자가 멈췄습니다.")


if __name__ == "__main__":
    cli()
