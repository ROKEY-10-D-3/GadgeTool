"""누운 공구를 집을 때의 그리퍼 높이. 잡을 점과 폭은 gt_vision의 grasp.py가 계산한다. 길이는 mm."""
from gt_control.robot import finger_reach

CLEAR = 3.0                   # 오므렸을 때 손끝과 책상 사이
RUBBER = 10.0                 # 손끝 고무 두께. ruler_hover와 같은 값
TIP = 31.0                    # 닫힌 손끝이 TCP보다 더 나온 길이. ruler_hover와 같은 값


def tcp_height(table_z, table_width, close_to, clear=CLEAR):
    """공구를 놓쳐 close_to까지 다 오므라들어도 손끝이 책상에서 clear만큼 떠 있을 TCP 높이.
    RG2는 오므릴수록 손끝이 내려가므로 벌린 폭이 아니라 오므린 폭으로 계산한다."""
    tip = TIP - (finger_reach(table_width + RUBBER) - finger_reach(close_to + RUBBER))
    return table_z - TIP + tip + clear
