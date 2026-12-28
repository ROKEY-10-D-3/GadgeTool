"""board_return: 바닥에서 잡는 손목 방향을 머리 방향에 맞춰 고르는지. 로봇과 카메라 없이 계산만 본다."""
import pytest

from gt_control import board as bd
from gt_control.board_return import hand_axis, same_hand
from gt_control.posture import candidates

TABLE = 11.6


@pytest.fixture(scope="module")
def board():
    return bd.Board(bd.load())


def test_hang_pose_holds_handle_along_gripper_y(board):
    k, sign = hand_axis(board, "A3")
    assert k == 1 and sign == -1.0            # 걸 때 그리퍼 y는 손잡이 끝(아래)을 향한다


@pytest.mark.parametrize("head_deg", [0.0, 45.0, 90.0, 160.0, 250.0, 300.0])
def test_exactly_one_flip_puts_head_up(board, head_deg):
    axis = hand_axis(board, "A3")
    ways = candidates(450.0, 0.0, (head_deg + 90) % 180, TABLE, tilts=(0,), height=10.0)
    good = {round(float(same_hand(q, head_deg, axis)), 2) for _, _, _, q, why in ways if not why}
    assert any(v > 0.7 for v in good) or not good
    flips = {"반 바퀴" in name for _, name, _, q, why in ways if not why and same_hand(q, head_deg, axis) > 0.7}
    assert len(flips) <= 1                    # 머리가 위로 오는 건 반 바퀴 중 한쪽뿐


def test_reversed_head_picks_other_flip(board):
    axis = hand_axis(board, "A3")
    pick = lambda h: {"반 바퀴" in n for _, n, _, q, why in candidates(450.0, 0.0, (h + 90) % 180, TABLE, tilts=(0,), height=10.0)
                      if not why and same_hand(q, h, axis) > 0.7}
    a, b = pick(30.0), pick(210.0)
    assert a and b and a != b
