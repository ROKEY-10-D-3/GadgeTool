"""가상의 손목 카메라와 웹캠으로 체커보드를 찍어 맞춘다. 진짜 카메라와 로봇은 쓰지 않는다."""
import cv2
import numpy as np
import pytest
from gt_vision.coordinate_transform import BadCalibration, Webcam, fit

from gt_control.measure import coordinate_test as ct
from gt_control.measure import webcam_calibration as wc
from gt_control.common.auto_calib import BOARD, SQUARE
from gt_control.common.robot import Stop

TABLE, W, H = 11.6, *wc.SIZE
K1 = np.array([[910.0, 0, 640], [0, 910, 360], [0, 0, 1]])
K2, DIST = np.array([[1150.0, 0, 650], [0, 1150, 350], [0, 0, 1]]), np.array([0.05, -0.12, 0, 0])


def look(eye, at, up):
    """베이스에서 본 카메라 4x4"""
    z = np.subtract(at, eye) / np.linalg.norm(np.subtract(at, eye))
    x = np.cross(z, up) / np.linalg.norm(np.cross(z, up))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, np.cross(z, x), z]), eye
    return T


WRIST = look((420, 0, 600), (420, 0, 0), (1, 0, 0))
CAM = look((1500, 0, 750), (430, 0, 0), (0, 0, 1))          # 판 건너편에서 로봇을 마주 본다


def place(x, y, deg):
    a, T = np.radians(deg), np.eye(4)
    T[:3, :3] = [[np.cos(a), np.sin(a), 0], [np.sin(a), -np.cos(a), 0], [0, 0, -1]]
    T[:3, 3] = np.array([x, y, TABLE]) - T[:3, :3] @ [112.5, 75, 0]
    return T


def photo(board, camera, K, dist=None):
    s, n = 10, (BOARD[0] + 3, BOARD[1] + 3)                  # 1mm를 0.4픽셀로 그린 체커보드와 흰 테두리
    tile = np.add.outer(np.arange(n[1]), np.arange(n[0])) % 2 * 255
    tile[[0, -1]] = tile[:, [0, -1]] = 255
    img = np.kron(tile, np.ones((s * 2, s * 2))).astype(np.uint8)
    M = K @ (np.linalg.inv(camera) @ board)[:3, [0, 1, 3]] @ np.array([[SQUARE / 20, 0, -2 * SQUARE + SQUARE / 40], [0, SQUARE / 20, -2 * SQUARE + SQUARE / 40], [0, 0, 1]])
    out = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_AREA, borderValue=200)
    if dist is not None:
        g = np.stack(np.meshgrid(np.arange(W), np.arange(H)), -1).reshape(-1, 1, 2).astype(np.float32)
        m = cv2.undistortPoints(g, K, dist, P=K).reshape(H, W, 2)
        out = cv2.remap(out, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderValue=200)
    out = cv2.GaussianBlur(out, (3, 3), 0) + np.random.default_rng(0).normal(0, 3, (H, W))
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="module")
def shots():
    out = []
    for x, y, deg in ((300, -110, 0), (300, 120, 180), (540, 110, 20), (520, -120, 200), (420, 0, 90)):
        b = place(x, y, deg)
        wrist = look((x + 20, y - 15, 560), (x, y, 0), (1, 0, 0))     # 자리마다 팔을 체커보드 위로 옮긴다
        a, c = wc.see(photo(b, wrist, K1)), wc.see(photo(b, CAM, K2, DIST))
        assert a is not None and c is not None, (x, y, deg)
        out.append((c, wc.in_base(a, K1, wrist, TABLE)))
    return out


LENS = dict(K=K2.tolist(), dist=DIST.tolist())


def true_pixel(P):
    T = np.linalg.inv(CAM)
    return cv2.projectPoints(np.array(P, float), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K2, DIST)[0].reshape(-1, 2)


def test_판_전체에서_좌표가_맞고_높이도_보정됨(shots):
    data = wc.solve(shots, LENS)
    cam, spots = Webcam(data), np.array([[x, y] for x in (200, 400, 650) for y in (-250, 0, 250)], float)
    assert data["check"]["max"] < 3
    for z in (None, TABLE + 20):
        px = true_pixel(np.c_[spots, np.full(9, z or TABLE)])
        assert np.abs(cam.to_world(px, z) - spots).max() < 3
        assert np.abs(cam.to_pixel(spots, z) - px).max() < 2
    high = true_pixel([[400, 0, TABLE + 20]])                # 높이를 무시하면 로봇 쪽으로 크게 빗나간다
    assert cam.to_world(high)[0, 0] < 380
    assert np.abs(cam.to_world(px / 2, z, size=(640, 360)) - cam.to_world(px, z)).max() < 0.01


def test_체커보드를_놓지_않은_구석도_맞음(shots):
    """2026-12-28 실기: 로봇 쪽에만 놓고 맞췄더니 반대편 구석이 40mm 틀어졌다."""
    rng = np.random.default_rng(1)
    near = [(px + rng.normal(0, 0.3, px.shape), P + rng.normal(0, 0.5, P.shape)) for px, P in (shots[0], shots[1], shots[4])]
    corner = np.array([[760.0, -310], [760, 290]])
    assert np.abs(Webcam(wc.solve(near, LENS)).to_world(true_pixel(np.c_[corner, [TABLE, TABLE]])) - corner).max() < 6


def test_확인_화면이_좌표를_바르게_그림(shots):
    data = wc.solve(shots, LENS)
    data["board"] = [[760, -310], [100, -310], [100, 290], [760, 290]]
    cam, img = Webcam(data), np.zeros((H, W, 3), np.uint8)
    marks = ct.overlay(img, cam, 100)
    assert img.any() and {"+X", "+Y", "200", "-300"} <= {m[0] for m in marks}
    u, v = true_pixel([[400, 100, TABLE + 20]])[0]
    assert ct.say(cam, (u, v), cam.z + 20) == "X 400  Y 100" and "판 밖" in ct.say(cam, (5, 715))
    assert ct.say(cam, (640, 0)) == "판 면과 만나지 않음" or "판 밖" in ct.say(cam, (640, 0))


def test_렌즈를_안_재도_판_위는_되고_높이는_거절(shots):
    cam = Webcam(wc.solve(shots))
    assert np.abs(cam.to_world(true_pixel([[400, 0, TABLE]])) - [400, 0]).max() < 6
    with pytest.raises(BadCalibration, match="렌즈"):
        cam.to_world([[600, 400]], z=30)


def test_꼭짓점_순서가_뒤집혀도_같은_순서(shots):
    img = photo(place(420, 0, 30), WRIST, K1)
    c = wc.see(img)
    assert np.allclose(wc.same_order(img, c[::-1].copy()), c)


def test_검증용은_계산에_쓰지_않음(shots):
    c = wc.solve(shots[:4], LENS, shots[4:])["check"]
    assert c["count"] == 70 and c["mean"] < 2 and "검증" in c["how"]


def test_책상에_평평하지_않으면_거절():
    b = place(420, 0, 0)
    b[2, 3] += 40
    with pytest.raises(Stop, match="책상 면"):
        wc.in_base(wc.see(photo(b, WRIST, K1)), K1, WRIST, TABLE)


def test_칸이_작게_인쇄됐으면_실제_길이로_맞춤():
    """2026-12-28 실기: 한 칸이 22.4mm인 체커보드를 25mm로 보고 45mm 아래에 있다고 했다."""
    k, eye = 22.4 / 25, look((420, 0, 400), (420, 0, 0), (1, 0, 0))
    b = place(420, 0, 90)
    small = b @ np.diag([k, k, 1, 1])
    small[:3, 3] = [420, 0, TABLE] + b[:3, :3] @ [-112.5 * k, -75 * k, 0]
    c = wc.see(photo(small, eye, K1))
    with pytest.raises(Stop, match="square"):
        wc.in_base(c, K1, eye, TABLE)
    P = wc.in_base(c, K1, eye, TABLE, 22.4)
    assert abs(P[:, 2].mean() - TABLE) < 1 and np.abs(P[:, :2].mean(0) - [420, 0]).max() < 1


def test_렌즈를_잼():
    seen = []
    for i in range(12):
        r = cv2.Rodrigues(np.radians([25 * np.cos(i), 25 * np.sin(i), 10 * i]))[0]
        P = (wc.grid() - [112.5, 75, 0]) @ r.T + [80 * np.cos(2 * i), 50 * np.sin(2 * i), 500 + 20 * i]
        seen.append(cv2.projectPoints(P, np.zeros(3), np.zeros(3), K2, DIST)[0].reshape(-1, 2).astype(np.float32))
    assert abs(wc.solve_lens(seen)["K"][0][0] - 1150) < 5


@pytest.mark.parametrize("px, world", [
    ([[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 0], [1, 1]]),
    ([[0, 0], [10, 10], [20, 20], [30, 30]], [[0, 0], [100, 0], [100, 100], [0, 100]]),
    ([[0, 0], [100, 0], [0, 100], [100, 100]], [[0, 0], [100, 0], [100, 100], [0, 100]])])
def test_잘못된_기준점은_거절(px, world):
    with pytest.raises(BadCalibration):
        fit(px, world)


def test_비율이_다른_영상과_판_밖은_거절(shots):
    data = wc.solve(shots, LENS)
    data["board"] = [[100, -300], [750, -300], [750, 300], [100, 300]]
    cam = Webcam(data)
    with pytest.raises(BadCalibration, match="비율"):
        cam.to_world([[10, 10]], size=(640, 480))
    assert cam.on_board(400, 0) and not cam.on_board(800, 0) and cam.on_board(800, 0, 60) and not cam.on_board(np.nan, 0)
