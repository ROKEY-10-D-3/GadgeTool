"""걸린 공구에서 잡을 자리를 고른다. 로봇은 움직이지 않는다. 길이는 mm.

hung_look이 잰 자리들을 무게중심에 가까운 것부터 늘어놓는다. 손이 들어가는지는 board_look이 차례로 길을 계산해 본다.
무게중심은 tools.json의 balance(머리 쪽 끝에서 무게중심까지)와 top(머리 쪽 끝에서 거는 점까지)으로 안다.
거는 점은 망치면 머리 밑면, 렌치면 구멍 가운데다. 둘 중 하나라도 없으면 사진에서 본 면적의 중심을 무게중심으로 보고,
그것도 모르면(공구가 다 보이지 않으면) 등록한 grip에 가까운 것부터 쓴다."""
import math
from typing import NamedTuple

ONE_SIDE = "한쪽 후크에만 걸렸을 수 있으니 두 후크에 다시 걸어 주세요."

TWIST = 0.15                  # Nm. 눕혔을 때 이보다 크게 돌아가려 하면 잡지 않는다. 40N, 마찰 0.4, 닿는 반지름 5mm로 어림한 값. 실기로 고친다
SAME = 5.0                    # 등록한 자리와 이만큼 안이면 등록한 폭을 쓴다. 자로 잰 값이 사진보다 정확하다


class Grab(NamedTuple):
    grip: float               # 거는 점에서 잡을 곳까지
    side: float               # 잡을 곳이 예상한 자리에서 오른쪽으로 벗어난 거리
    width: float
    depth: float              # 판에서 공구 두께의 가운데까지
    roll: float               # 자루 끝이 오른쪽으로 기운 각도(도)
    twist: float              # 눕혔을 때 돌아가려는 힘(Nm). 무게나 무게중심을 모르면 nan


def center(m, tool):
    """(거는 점에서 무게중심까지 아래로 잰 거리, 무엇으로 정했는지)"""
    if "balance" in tool and "top" in tool:
        return tool["balance"] - tool["top"], "등록한 무게중심"
    if math.isfinite(m.middle):
        return m.middle + m.up, "보이는 면적의 중심"
    return tool["grip"], "등록한 자리"


def choices(m, tool, depth):
    """잡아 볼 [Grab]. 좋은 것부터. m은 hung_look.Hung, depth는 판에서 공구 두께의 가운데까지"""
    (mid, by), out = center(m, tool), []
    for down, side, width in m.spots:
        grip = down + m.up                                   # down은 예상한 거는 점에서, grip은 실제 거는 점에서 잰다
        twist = float("nan")
        if "weight" in tool and by != "등록한 자리":
            twist = tool["weight"] / 1000 * 9.81 * abs(grip - mid) / 1000
        if twist > TWIST:
            continue
        near = abs(grip - tool["grip"]) <= SAME
        out.append(Grab(grip, side, tool["width"] if near else width, depth, m.roll, twist))
    return sorted(out, key=lambda g: abs(g.grip - mid))
