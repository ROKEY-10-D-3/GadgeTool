import os

import numpy as np
import pytest

from gt_control.rack import board as bd

CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "gt_bringup", "config", "board.yaml")


@pytest.fixture
def board():
    cfg = bd.load(CONFIG)
    cfg["board"]["surface_touches"] = []    # 그리퍼 방향으로 구한 보드 (시험용 기준)
    return bd.Board(cfg)


def test_axes_are_orthonormal(board):
    R = board.rotation()
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_board_faces_robot_and_left_is_plus_x(board):
    assert board.n @ -board.center > 0          # 보드 앞면이 받침 쪽을 본다
    assert board.right[0] < 0                    # 정면에서 왼쪽이 +X (2026-12-28 확인)
    assert board.up[2] > 0


def test_tcp_pose_puts_fingertip_on_target(board):
    target = board.point(-50, 120, 35)
    pose = board.tcp_pose(target)
    assert np.allclose(bd.tip_point(pose, board.cfg["tip"]), target, atol=1e-6)
    # 그리퍼는 보드를 수직으로 바라본다
    assert np.allclose(bd.pose_to_mat(pose)[:3, 2], -board.n, atol=1e-9)


def test_pick_moves_up_along_board_then_away(board):
    steps = board.pick_steps("A3")
    tip = [bd.tip_point(p, board.cfg["tip"]) for _, _, p, _ in steps]
    h = board.hooks["A3"]
    assert (tip[2] - tip[1]) @ board.up == pytest.approx(h["lift"])
    assert (tip[3] - tip[2]) @ board.n == pytest.approx(board.motion["retreat"])
    assert [g for *_, g in steps] == ["open", "close", None, None]


def test_hang_is_pick_reversed(board):
    pick = [p for _, _, p, _ in board.pick_steps("A1")]
    hang = [p for _, _, p, _ in board.hang_steps("A1")]
    assert hang == pick[::-1]


def test_three_touches_define_plane(board):
    cfg = bd.load(CONFIG)
    tip, T = cfg["tip"], bd.pose_to_mat(cfg["board"]["center_touch"]["posx"])
    touches = []
    for x, y in ((150, 150), (-150, 150), (0, -200)):    # 같은 면 위의 점을 만들어 넣는다
        p = board.point(x, y)
        T2 = T.copy()
        T2[:3, 3] = p - tip * T[:3, 2]
        touches.append(bd.mat_to_pose(T2))
    cfg["board"]["surface_touches"] = touches
    b2 = bd.Board(cfg)
    assert np.allclose(b2.n, board.n, atol=1e-6)
    assert b2.flatness == pytest.approx(0.0, abs=1e-6)
    cfg["board"]["surface_touches"] = touches[:2]           # ✕와 합쳐 3점이면 면은 구하지만 평평한지는 모른다
    b3 = bd.Board(cfg)
    assert np.allclose(b3.n, board.n, atol=1e-6)
    assert b3.flatness is None


def test_mat_to_pose_roundtrip():
    p = [595.05, -378.37, 297.04, 81.44, -114.53, -89.73]
    assert np.allclose(bd.mat_to_pose(bd.pose_to_mat(p), p), p, atol=1e-6)


def test_measured_grip_pose_is_used_as_is():
    b = bd.Board(bd.load(CONFIG))
    measured = b.hooks["A3"]["grip_pose"]
    steps = b.pick_steps("A3")
    assert steps[1][2] == pytest.approx(measured)
    for _, _, pose, _ in steps:                  # 모든 단계에서 잡은 자세의 방향을 그대로 쓴다
        assert pose[3:] == pytest.approx(measured[3:])
