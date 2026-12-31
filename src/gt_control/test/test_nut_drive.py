"""nut_drive의 로봇 없이 되는 부분: 구멍 찾기, 갈 자세, 안전 범위"""
import cv2
import numpy as np

from gt_control.nut import nut_drive as nd

POSE = [500.0, 100.0, 250.0, 90.0, 180.0, 90.0]


def picture(hole=True, center=(640, 400)):
    img = np.full((720, 1280, 3), 235, np.uint8)                    # 흰 판
    cx, cy = center
    cv2.rectangle(img, (cx - 70, cy - 50), (cx + 70, cy + 50), (30, 30, 210), -1)    # 빨강 받침
    cv2.rectangle(img, (cx - 70, cy + 50), (cx + 70, cy + 80), (30, 210, 230), -1)   # 노랑
    cv2.circle(img, center, 30, (20, 20, 20), -1)                   # 검은 너트
    if hole:
        cv2.circle(img, center, 10, (40, 160, 230), -1)             # 구멍 너머로 보이는 노랑
    cv2.rectangle(img, (100, 100), (300, 140), (20, 20, 20), -1)    # 받침 밖의 검은 공구 손잡이
    return img


def test_finds_hole_center():
    u, v, ring, hole = nd.find_hole(picture(center=(700, 420)))
    assert hole and abs(u - 700) < 2 and abs(v - 420) < 2
    assert ring[420, 700 + 20] and not ring[120, 200]                # 손잡이는 너트가 아니다


def test_hole_not_seen_uses_nut_center():
    u, v, _, hole = nd.find_hole(picture(hole=False))
    assert not hole and abs(u - 640) < 2 and abs(v - 400) < 2


def test_nothing_on_white():
    assert nd.find_hole(np.full((720, 1280, 3), 235, np.uint8)) is None


def test_to_base_center_pixel_is_straight_ahead():
    K = np.array([[600, 0, 640], [0, 600, 360], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, 3] = [10, 20, 30]
    assert np.allclose(nd.to_base(640, 360, 300, K, T), [10, 20, 330])


def test_hover_keeps_wrist_and_adds_tip():
    g = nd.hover([515.0, 96.0, 52.0], POSE, 90)
    assert g[:3] == [515.0, 96.0, 52.0 + 90 + nd.TIP] and g[3:] == POSE[3:]


def test_safe_goal():
    assert nd.safe_goal(nd.hover([515, 96, 52], POSE, 90), POSE) is None
    assert "판 범위" in nd.safe_goal([900, 0, 250, *POSE[3:]], POSE)
    assert nd.safe_goal([290, 31, 250, *POSE[3:]], [367, 7, 216, *POSE[3:]]) is None      # 판 안쪽, 로봇 가까이
    assert "닿기 좋은 거리" in nd.safe_goal([150, 20, 250, *POSE[3:]], [367, 7, 216, *POSE[3:]])
    assert "닿기 좋은 거리" in nd.safe_goal([700, 300, 250, *POSE[3:]], [600, 200, 250, *POSE[3:]])
    assert "낮" in nd.safe_goal([500, 100, 60, *POSE[3:]], POSE)
    assert "한 번에" in nd.safe_goal([320, -300, 700, *POSE[3:]], POSE)


def test_summary_and_log_go_to_run_folder(tmp_path):
    run = tmp_path / "nut_runs" / "1229_160000_align"
    run.mkdir(parents=True)
    nd.log.start(str(run))
    nd.log.info("시험 줄")
    nd.summary(str(run), ["ok", "1", "2", "3", "4", "5", "6", "7", "+1", "-1", 1, "0.5", "-0.5", ""])
    nd.summary(str(run), ["fail"] + [""] * 13)
    assert "시험 줄" in (run / "log.txt").read_text(encoding="utf-8")
    lines = (tmp_path / "nut_runs" / "runs.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("folder,result") and len(lines) == 3
    nd.log.file = None


def test_cable_across_block_still_finds_nut():
    img = picture(center=(700, 420))
    cv2.line(img, (300, 470), (1100, 470), (25, 25, 25), 14)        # 받침 아래쪽을 가로지르는 검은 케이블
    u, v, _, _ = nd.find_hole(img)
    assert abs(u - 700) < 4 and abs(v - 420) < 6


def test_aim_straight_down_camera():
    K = np.array([[600, 0, 640], [0, 600, 360], [0, 0, 1.0]])
    T = np.diag([1.0, -1, -1, 1])                                   # 바로 아래를 보는 카메라
    T[:3, 3] = [400, 50, 450]
    assert np.allclose(nd.aim(K, T, 52), [400, 50])
