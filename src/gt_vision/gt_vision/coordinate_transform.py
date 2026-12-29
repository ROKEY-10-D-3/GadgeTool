"""고정된 웹캠의 픽셀과 로봇 베이스 좌표를 서로 바꾼다. ROS와 로봇 없이 쓴다. 길이는 mm.

    from gt_vision.coordinate_transform import pixel_to_world, world_to_pixel
    x, y = pixel_to_world(650, 420)            # 체커보드를 놓았던 면(판 윗면) 위의 점
    x, y = pixel_to_world(650, 420, z=25)      # 베이스 높이가 25mm인 면 위의 점. 렌즈를 재어 두었어야 한다

값은 gt_control의 webcam_calibration이 만든 webcam.json에서 읽는다. 웹캠을 옮기면 다시 만들어야 한다.
"""
import json
import os

import cv2
import numpy as np


class BadCalibration(Exception):
    """좌표를 바꿀 수 없거나 믿을 수 없음"""


def default_file():
    return os.path.join(os.path.expanduser(os.getenv("GT_DATA_DIR", "~/gadgetool_data")), "webcam.json")


def fit(pixels, world, limit=8.0):
    """(픽셀 -> XY 행렬 3x3, 쓴 점인지 표시). limit: 이보다 많이(mm) 어긋난 점은 잘못 찍은 것으로 보고 뺀다."""
    p, w = np.asarray(pixels, float).reshape(-1, 2), np.asarray(world, float).reshape(-1, 2)
    if len(p) != len(w) or len(p) < 4:
        raise BadCalibration("짝이 맞는 기준점이 4개 이상 있어야 합니다.")
    for pts in (p, w):
        s = np.linalg.svd(pts - pts.mean(0), compute_uv=False)
        if s[0] == 0 or s[1] / s[0] < 0.02:
            raise BadCalibration("기준점이 거의 한 줄에 있습니다. 넓게 퍼뜨려 주세요.")
    H, used = cv2.findHomography(p, w, cv2.RANSAC if len(p) > 4 else 0, limit)
    if H is None or not np.isfinite(H).all() or abs(np.linalg.det(H / np.linalg.norm(H))) < 1e-12:
        raise BadCalibration("기준점으로 변환 행렬을 구할 수 없습니다. 세 점이 한 줄에 있는지 확인하세요.")
    used = used.ravel().astype(bool)
    if used.mean() < 0.8:
        raise BadCalibration(f"기준점 {len(p)}개 가운데 {used.sum()}개만 서로 맞습니다. 순서나 좌표가 틀린 점이 있습니다.")
    if len(np.unique(np.sign(np.c_[p, np.ones(len(p))][used] @ H[2]))) > 1:
        raise BadCalibration("기준점의 순서가 꼬였습니다.")
    return H, used


def plane(K, pose, z):
    """카메라 자세로 구한, 왜곡을 편 픽셀 -> 높이 z인 면의 베이스 XY 행렬"""
    H = np.linalg.inv(K @ np.column_stack([pose[:3, 0], pose[:3, 1], pose[:3, 2] * z + pose[:3, 3]]))
    return H / H[2, 2]


def errors(got, true):
    """평균, 최대, RMSE (mm)"""
    e = np.linalg.norm(np.asarray(got) - np.asarray(true), axis=1)
    return dict(mean=float(e.mean()), max=float(e.max()), rmse=float(np.sqrt((e ** 2).mean())), count=len(e))


class Webcam:
    def __init__(self, data):
        self.size = tuple(data["size"])                      # 맞출 때의 영상 크기 (가로, 세로)
        self.H = np.array(data["H"], float)                  # 왜곡을 편 픽셀 -> plane_z 면의 베이스 XY
        self.back = np.linalg.inv(self.H)
        self.z = float(data["plane_z"])
        self.K = None if data.get("K") is None else np.array(data["K"], float)
        self.dist = None if data.get("dist") is None else np.array(data["dist"], float)
        self.pose = None if data.get("pose") is None else np.array(data["pose"], float)      # 베이스 -> 카메라 4x4
        self.board = None if data.get("board") is None else np.array(data["board"], np.float32)

    @classmethod
    def load(cls, file=None):
        file = file or default_file()
        try:
            with open(file, encoding="utf-8") as f:
                return cls(json.load(f))
        except FileNotFoundError:
            raise BadCalibration(f"{file}이 없습니다. webcam_calibration을 먼저 실행하세요.") from None

    def scale(self, size):
        """맞출 때와 영상 크기가 다르면 그 비율. 가로세로 비율까지 다르면 쓸 수 없다."""
        if size is None:
            return 1.0
        a, b = self.size[0] / size[0], self.size[1] / size[1]
        if abs(a / b - 1) > 0.005:
            raise BadCalibration(f"영상 크기 {tuple(size)}의 비율이 맞출 때의 {self.size}와 다릅니다.")
        return a

    def flatten(self, uv):
        """렌즈 왜곡을 편 픽셀"""
        if self.K is None:
            return uv
        return cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)

    def to_world(self, pixels, z=None, size=None):
        """픽셀 (n, 2) -> 베이스 XY (n, 2). z: 점이 놓인 높이. 없으면 판 윗면. 수평선 위쪽 픽셀은 nan."""
        uv = self.flatten(np.asarray(pixels, float).reshape(-1, 2) * self.scale(size))
        one = np.c_[uv, np.ones(len(uv))]
        if z is None or abs(z - self.z) < 1e-9:
            q = one @ self.H.T
            good = q[:, 2] * np.sign(self.H[2] @ [self.size[0] / 2, self.size[1] - 1, 1]) > 1e-12
            return np.where(good[:, None], q[:, :2] / np.where(good, q[:, 2], 1)[:, None], np.nan)
        if self.pose is None:
            raise BadCalibration("높이를 넣으려면 렌즈를 먼저 재야 합니다(webcam_calibration lens).")
        R, t = self.pose[:3, :3], self.pose[:3, 3]
        rays, eye = one @ np.linalg.inv(self.K).T @ R, -R.T @ t
        far = (z - eye[2]) / np.where(np.abs(rays[:, 2]) < 1e-9, np.nan, rays[:, 2])
        return np.where((far > 0)[:, None], eye[:2] + rays[:, :2] * far[:, None], np.nan)

    def to_pixel(self, points, z=None, size=None):
        """베이스 XY (n, 2) -> 픽셀 (n, 2)"""
        xy = np.asarray(points, float).reshape(-1, 2)
        if z is None or abs(z - self.z) < 1e-9:
            q = np.c_[xy, np.ones(len(xy))] @ self.back.T
            uv = q[:, :2] / q[:, 2:]
            if self.K is not None:                           # 왜곡을 다시 넣는다
                n = np.c_[(uv - self.K[:2, 2]) / [self.K[0, 0], self.K[1, 1]], np.ones(len(uv))]
                uv = cv2.projectPoints(n, np.zeros(3), np.zeros(3), self.K, self.dist)[0].reshape(-1, 2)
        else:
            if self.pose is None:
                raise BadCalibration("높이를 넣으려면 렌즈를 먼저 재야 합니다(webcam_calibration lens).")
            P = np.c_[xy, np.full(len(xy), float(z))]
            uv = cv2.projectPoints(P, cv2.Rodrigues(self.pose[:3, :3])[0], self.pose[:3, 3], self.K, self.dist)[0].reshape(-1, 2)
        return uv / self.scale(size)

    def on_board(self, x, y, margin=0.0):
        """판 안의 점인지. margin(mm)만큼은 밖이어도 된다."""
        if self.board is None:
            raise BadCalibration("판의 테두리를 아직 정하지 않았습니다(webcam_calibration board).")
        return bool(np.isfinite([x, y]).all() and cv2.pointPolygonTest(self.board, (float(x), float(y)), True) >= -margin)


_webcam = None


def webcam():
    """기본 파일을 한 번만 읽어 둔다. 다시 맞췄으면 프로그램을 다시 켠다."""
    global _webcam
    if _webcam is None:
        _webcam = Webcam.load()
    return _webcam


def pixel_to_world(u, v, z=None, size=None):
    return tuple(float(a) for a in webcam().to_world([[u, v]], z, size)[0])


def world_to_pixel(x, y, z=None, size=None):
    return tuple(float(a) for a in webcam().to_pixel([[x, y]], z, size)[0])
