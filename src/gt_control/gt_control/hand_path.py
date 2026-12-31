"""가운데에서 오른손 위까지의 왕복 경로. 로봇 받침대 기준, mm, 도, 초."""
from typing import NamedTuple

import numpy as np

from gt_control import board_take as bt
from gt_control import hang, posture
from gt_control.auto_calib import forward
from gt_control.hand_contact import GAP, MARGIN

# 모형 공구 시연용 추정값. 손가락은 x축으로 펴고 손잡이는 +y를 향한다.
LOW, HIGH = (300, 120, 80), (600, 200, 200)
GRASP = {"hammer": (70, 135), "wrench": (45, 110)}    # 거는 점부터 집게, 손바닥 중심까지
HALF = 40.0                  # 손의 y 방향 반폭
ABOVE = 40.0                 # 마지막에 수직으로 내리는 거리
SPEED, DOWN, JOINT = 70.0, 30.0, 8.0    # 접근, 수직 이동(mm/초), 관절(도/초)


class Plan(NamedTuple):
    tool: dict               # 인출할 때부터 이 파지점을 써야 한다
    flange: np.ndarray       # 전달 자리의 집게 자세(4x4)
    clear: float
    release: float           # 수령 확인 뒤 벌릴 폭
    go: np.ndarray           # 관절각들
    back: np.ndarray         # 손과 공구가 빠진 뒤에만 쓴다
    seconds: float           # 편도 예상 시간. 가감속과 수령 대기는 뺀다


def seconds(path, distance, speed):
    turn = np.abs(np.diff(path, axis=0)).sum(0).max()
    return max(distance / speed, turn / JOINT)


def plan(palm, name, rack, tools, *, gap=GAP, grip=None, deep=None, table_z=42.639, others=()):
    """rack, tools는 hang.load의 결과다. 이미 잡았다면 거는 점부터 문 곳까지를 grip, 물린 깊이를 deep으로 준다.
    가운데에서 이미 손잡이가 +y를 향해야 한다(board_take의 camera_up=False). 안 되면 Stop.
    """
    palm = np.asarray(palm, float)
    if palm.shape != (3,) or not ((palm >= LOW) & (palm <= HIGH)).all():
        raise bt.Stop("손 중심이 전달 구역 밖입니다.")
    if name not in GRASP or name not in tools:
        raise bt.Stop("망치와 큰 렌치만 건넬 수 있습니다.")
    bite, at = GRASP[name]
    if grip is not None:
        bite = grip
    tool = tools[name]
    half = tool["thick"] / 2
    if deep is None:
        deep = tool.get("deep", min(bt.PAD, half))
    if not np.isfinite(deep):
        raise bt.Stop("물린 깊이를 확인하세요.")
    tool = dict(tool, grip=bite, deep=deep)
    end = tool.get("down", 160)
    ring = tool["hole"] / 2 + 4 if tool["way"] == "hole" else 0
    if not (2 * ring < bite < at < end - 2 * ring and np.isfinite(gap) and gap > 0):
        raise bt.Stop("손잡이 길이, 잡을 자리와 전달 높이를 확인하세요.")
    x, y, z = palm
    clear = min(at, y - bt.MIDDLE[1]) - bite - HALF - hang.FINGER
    if clear < MARGIN:
        raise bt.Stop(f"집게와 손 사이 옆 여유가 {clear:.1f}mm뿐입니다.")

    F = posture.tool_pose(bt.MIDDLE[0], bt.MIDDLE[1] + bite, 0, bt.MIDDLE[2])
    middle = bt.pose(F)
    target = np.array([x, y - at + bite, z + gap + half + hang.reach(tool)])
    above = target + [0, 0, ABOVE]
    F[:3, 3] = above
    bt.pose(F)   # 직선을 잘게 나누기 전에 손 위까지 닿는지 본다
    toward = bt.line(middle, [above])
    down = bt.line(toward[-1], [target])
    go = np.vstack([toward, down[1:]])
    distance = np.linalg.norm(above - forward(middle)[-1, :3, 3])
    duration = seconds(toward, distance, SPEED) + seconds(down, ABOVE, DOWN)

    # 책상에 내려앉지 않으므로 전달 높이 그대로 벌릴 폭을 구한다.
    take = bt.Take(dict(table_z=table_z))
    take.tool, take.camera_up = tool, False
    take.rack, take.sticks = rack, hang.rods(rack)
    take.wide = tool["width"] + hang.OPEN
    take.clear_path(go, [tool["width"]], others, carrying=True)
    points, radius = hang.solid(tool)
    T = hang.held(go[-1], tool, take.camera_up)
    release = take.release_width(go[-1], points @ T[:3, :3].T + T[:3, 3], radius)
    widest = min(release + bt.SLIP, bt.grip.MAX_WIDTH)
    take.clear_path(go[-1:], np.arange(max(0, tool["width"] - bt.SLIP), widest + 1), others)
    take.clear_path(go[::-1], [release - bt.SLIP, release, widest], others)
    return Plan(tool, forward(go[-1])[-1], clear, release, go, go[::-1], duration)
