"""누운 공구를 집을 때의 그리퍼 높이. 잡을 점과 폭은 gt_vision의 grasp.py가 계산한다. 길이는 mm."""
from gt_control.common.robot import finger_reach

CLEAR = 3.0                   # 오므렸을 때 손끝과 책상 사이
RUBBER = 10.0                 # 손끝 고무 두께. ruler_hover와 같은 값
TIP = 31.0                    # 닫힌 손끝이 TCP보다 더 나온 길이. ruler_hover와 같은 값
PAD = 10.0                    # 손끝의 맨 끝에서 공구에 닿힐 고무 면까지. 표준 손끝의 고무는 길이가 30이다(OnRobot CAD)

THIN = 4.0                    # 손끝이 공구 윗면보다 적어도 이만큼은 내려가야 잡는다


def tip_length(width, table_width):
    """그 폭으로 벌렸을 때 손끝이 TCP보다 더 나온 길이"""
    return TIP - (finger_reach(table_width + RUBBER) - finger_reach(width + RUBBER))


def grip_height(table_z, table_width, width, close_to, top, floor=0.0, clear=CLEAR):
    """누운 공구를 집을 (TCP 높이, 오므린 뒤의 손끝 높이, 바닥 때문에 올렸는지). 손끝 높이는 바닥에서 잰다.
    width: 공구 폭, close_to: 오므리라고 명령할 폭, top: 바닥에서 공구 윗면까지, floor: 설정한 책상보다 바닥이 높은 만큼,
    clear: 공구를 놓쳐 다 오므라들었을 때 손끝과 바닥 사이.
    공구 두께의 가운데에 손끝의 맨 끝이 아니라 PAD만큼 위, 고무 면이 닿게 한다. 맨 끝을 맞추면 공구의 위쪽 절반만 문다.
    공구를 놓쳐 close_to까지 오므라들어도 바닥에 닿지 않게 한다. 그래서 못 잡을 만큼 얇으면 None."""
    base = table_z - TIP + floor
    want = base + top / 2 - PAD + tip_length(width, table_width)
    safe = tcp_height(table_z + floor, table_width, close_to, clear)
    z = max(want, safe)
    tip = z - tip_length(width, table_width) - base
    return None if tip > top - THIN else (z, tip, safe > want)


def tcp_height(table_z, table_width, close_to, clear=CLEAR):
    """공구를 놓쳐 close_to까지 다 오므라들어도 손끝이 책상에서 clear만큼 떠 있을 TCP 높이.
    RG2는 오므릴수록 손끝이 내려가므로 벌린 폭이 아니라 오므린 폭으로 계산한다."""
    return table_z - TIP + tip_length(close_to, table_width) + clear
