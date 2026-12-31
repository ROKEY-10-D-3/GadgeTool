"""같은 손 위치를 만드는 여러 팔 자세 가운데, 바닥에 닿지 않고 여유가 가장 큰 것을 고른다. 길이는 mm, 각도는 도.

  ros2 run gt_control posture 450 0 30       x, y에 누운 공구를 30도 방향으로 잡을 자세들을 비교한다. 로봇은 움직이지 않는다.
  ros2 run gt_control posture map 그림.png    책상 위 어디까지 잡을 수 있는지 그린다

어깨(앞, 뒤) x 팔꿈치(위, 아래) x 손목(그대로, 뒤집음)으로 최대 8가지다. 손 위치(posx)만 주고 직선으로 움직이면
로봇은 지금의 조합을 유지하므로, 조합을 바꾸려면 먼저 관절 이동으로 가야 한다."""
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
from rclpy.logging import get_logger
from scipy.spatial.transform import Rotation

from gt_control.common import settings
from gt_control.common.auto_calib import forward
from gt_control.common.space import ARM, balls, body, own_gap
from gt_control.common.tool_shoot import HOME, HOME_WRIST, TCP_LENGTH, TIP

log = get_logger("posture")

BASE, SIDE, UPPER, FORE, WRIST = 134.5, 6.2, 411.0, 368.0, 121.0      # 두산 m0609 URDF의 치수
LIMIT = np.array([180, 95, 135, 180, 135, 180.0])    # 쓰기로 한 관절 범위. 로봇의 실제 한계보다 좁거나 같게 둔다
if HOME_WRIST < 0:            # 새 홈은 J4가 180도다. 거기서 양쪽으로 돌 수 있게 넓힌다. 실제 한계는 360도다
    LIMIT[3] = 230.0
FLOOR = 40.0                  # 팔과 카메라가 책상에서 떨어져 있어야 하는 거리(mm)
SELF = 25.0                   # 손과 로봇 받침 사이에 남길 거리(mm)
STRAIGHT, FLAT = 20.0, 20.0   # 팔꿈치(J3)와 손목(J5)이 0도에 이만큼 가까우면 특이 자세로 보고 쓰지 않는다
LIFT = 100.0                  # 공구 위 이 높이에서 똑바로 내려간다
TILTS = (0, 10, 20, 30)       # 똑바로 세워서 안 닿을 때 손을 앞뒤로 기울여 보는 각도

# 바닥 검사에 쓰는 모양: 팔(어깨 빼고), 그리퍼 몸통, 카메라. 손가락 끝은 책상 가까이 가야 하므로 뺀다
LOW_PARTS = balls([p for p in ARM if p[0] >= 1] + [(5, (0, 0, 20), (0, 0, 120), 55), (5, (-30, 78, 15), (95, 78, 15), 50)])


def rot(axis, deg):
    return Rotation.from_euler(axis, deg, degrees=True).as_matrix()


def solutions(flange):
    """플랜지 자세(4x4)를 만드는 [(이름, 관절각)]. 관절은 -180~180도로 돌려준다. 새 홈에서는 J4만 홈에 가까운 쪽(-130~230도)으로 준다."""
    R, w = flange[:3, :3], flange[:3, 3] - WRIST * flange[:3, 2]        # w는 손목 가운데
    out, r2 = [], w[0] ** 2 + w[1] ** 2 - SIDE ** 2
    if r2 < 0:
        return out
    for shoulder, reach in (("앞", np.sqrt(r2)), ("뒤", -np.sqrt(r2))):
        q1 = np.arctan2(w[1], w[0]) - np.arctan2(SIDE, reach)
        up = w[2] - BASE
        c3 = (reach ** 2 + up ** 2 - UPPER ** 2 - FORE ** 2) / (2 * UPPER * FORE)
        if abs(c3) > 1:
            continue
        for q3 in (np.arccos(c3), -np.arccos(c3)):
            q2 = np.arctan2(reach, up) - np.arctan2(FORE * np.sin(q3), UPPER + FORE * np.cos(q3))
            arm = np.degrees([q1, q2, q3])
            R3 = forward([*arm, 0, 0, 0])[2][:3, :3]
            a, b, c = Rotation.from_matrix(R3.T @ R @ rot("x", -90)).as_euler("YZY", degrees=True)
            elbow = UPPER * np.cos(q2)                                 # 어깨에서 팔꿈치까지의 높이
            other = reach * UPPER * np.sin(q2) + up * elbow            # 어깨-손목 선보다 위에 있으면 '위'
            above = elbow > up * other / (reach ** 2 + up ** 2)
            for wrist, (j4, j5, j6) in (("그대로", (-a, b, -c)), ("뒤집음", (180 - a, -b, 180 - c))):
                q = (np.array([*arm, j4, j5, j6]) + 180) % 360 - 180
                if HOME_WRIST < 0 and q[3] < 180 - LIMIT[3] - 80:
                    q[3] += 360
                out.append((f"어깨 {shoulder}, 팔꿈치 {'위' if above else '아래'}, 손목 {wrist}", q))
    return out


def floor_gap(q, table):
    """팔, 그리퍼 몸통, 카메라에서 가장 낮은 곳이 책상에서 떨어진 거리"""
    c, r = body(q, LOW_PARTS)
    away = (LOW_PARTS[0] > 1) | (LOW_PARTS[1][:, 0] > 150)            # 받침에 붙은 어깨는 뺀다
    return float((c[:, 2] - r)[away].min() - table)


def problem(q, table):
    """이 자세를 쓰면 안 되는 이유. 괜찮으면 빈 글."""
    if floor_gap(q, table) < FLOOR:
        return f"바닥에 닿음({floor_gap(q, table):.0f}mm)"
    if (np.abs(q) > LIMIT).any():
        return f"J{int(np.argmax(np.abs(q) - LIMIT)) + 1} 관절 범위 밖"
    if abs(q[2]) < STRAIGHT:
        return "팔이 거의 펴짐"
    if min(abs(q[4]), 180 - abs(q[4])) < FLAT:
        return "손목이 일직선(특이 자세)"
    if own_gap(q) < SELF:
        return "로봇 받침에 닿음"
    return ""


def tool_pose(x, y, yaw, height, tilt=0.0):
    """손끝이 (x, y, height)에 있고 손가락이 yaw 방향으로 오므라드는 플랜지 자세.
    tilt가 +면 손끝이 로봇에서 먼 쪽으로 향하게 기울인다."""
    out = np.array([x, y, 0.0]) / max(np.hypot(x, y), 1e-6)
    axis = np.cross([0, 0, -1.0], out)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(axis * np.radians(tilt)).as_matrix() @ rot("z", yaw) @ rot("y", 180)
    T[:3, 3] = np.array([x, y, height]) - (TCP_LENGTH + TIP) * T[:3, 2]
    return T


def follow(q, poses):
    """q에서 시작해 같은 조합을 유지하며 poses를 차례로 지나는 관절각들. 갑자기 튀면 None."""
    out = [np.array(q, float)]
    for T in poses:
        near = min((s for _, s in solutions(T)), key=lambda s: np.abs(turn(out[-1], s)).max(), default=None)
        if near is None or np.abs(turn(out[-1], near)).max() > 25:
            return None
        out.append(out[-1] + turn(out[-1], near))
    return np.array(out)


def turn(a, b):
    """a에서 b까지 가까운 쪽으로 도는 각도"""
    return (np.asarray(b) - a + 180) % 360 - 180


def candidates(x, y, yaw, table, now=HOME, tilts=TILTS, height=5.0, lift=LIFT):
    """[(점수, 이름, 위에서의 관절각, 잡을 때의 관절각, 쓰면 안 되는 이유)]. 이유가 없는 것부터, 점수가 높은 것부터."""
    out = []
    for tilt in sorted({s * t for t in tilts for s in (1, -1)}, key=abs):
        for flip in (0, 180):                                          # RG2는 반 바퀴 돌려 잡아도 같다
            down = [tool_pose(x, y, yaw + flip, table + height + h, tilt) for h in np.linspace(lift, 0, 6)]
            for name, q in solutions(down[0]):
                path = follow(q, down[1:])
                why = "내려가는 길이 끊김" if path is None else next((w for w in (problem(p, table) for p in path) if w), "")
                path = np.array([q, q]) if path is None else path
                room = min(((LIMIT - np.abs(path)) / LIMIT).min(), np.abs(path[:, 2]).min() / 90, np.abs(np.sin(np.radians(path[:, 4]))).min())
                score = room - np.abs(path[0] - now).max() / 360 - abs(tilt) / 60
                out.append((score, f"{name}, 기울기 {tilt}도" + (", 반 바퀴" if flip else ""), path[0], path[-1], why))
        if any(not o[4] for o in out):                                 # 덜 기울여서 되면 더 기울이지 않는다
            break
    return sorted(out, key=lambda o: (bool(o[4]), -o[0]))


def choose(x, y, yaw, table, now=HOME, tilts=TILTS):
    """가장 나은 자세 (이름, 위에서의 관절각, 잡을 때의 관절각). 없으면 None."""
    best = next(iter(candidates(x, y, yaw, table, now, tilts)), None)
    return None if best is None or best[4] else best[1:4]


def ways(x, y, table, yaws=(0, 45, 90, 135)):
    """칸 하나에서 잡을 수 있는 방향의 비율: (손목 조합과 방향을 고정, 조합을 고름, 기울이기까지)"""
    fixed = []
    for yaw in yaws:
        old = [c for c in candidates(x, y, yaw, table, tilts=(0,)) if "반 바퀴" not in c[1] and "앞, 팔꿈치 위, 손목 그대로" in c[1]]
        fixed.append(any(not c[4] for c in old))
    return np.mean(fixed), np.mean([choose(x, y, w, table, tilts=(0,)) is not None for w in yaws]), \
        np.mean([choose(x, y, w, table) is not None for w in yaws])


def draw_map(table, file, step=50):
    xs, ys = np.arange(100, 1001, step), np.arange(400, -401, -step)
    with Pool(min(8, os.cpu_count() or 1)) as pool:
        share = np.array(pool.starmap(ways, [(x, y, table) for y in ys for x in xs], chunksize=4)).reshape(len(ys), len(xs), 3)
    panels = []
    for k, title in enumerate(("fixed posture", "best of 16 postures", "best + tilt")):
        img = np.full((len(ys) * 28 + 40, len(xs) * 28 + 20, 3), 40, np.uint8)
        for i in range(len(ys)):
            for j in range(len(xs)):
                v = share[i, j, k]
                cv2.rectangle(img, (10 + j * 28, 30 + i * 28), (36 + j * 28, 56 + i * 28), (0, int(60 + 150 * v), int(200 * (1 - v))), -1)
        cv2.putText(img, title + "  right=+x(100~1000) up=+y", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        panels.append(img)
    cv2.imwrite(file, np.hstack(panels))
    return xs, ys, share


def cli():
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    table = settings.load()["table_z"] - TIP
    if a[0] == "map":
        xs, ys, share = draw_map(table, a[1] if len(a) > 1 else "reach.png")
        for k, name in enumerate(("한 조합만 쓸 때", "조합을 고를 때", "기울이기까지 할 때")):
            log.info(f"{name}: 어느 방향으로 놓아도 잡을 수 있는 칸 {(share[..., k] == 1).mean() * 100:.0f}%")
        return
    x, y, yaw = (float(v) for v in (a + ["0"])[:3])
    for score, name, above, grab, why in candidates(x, y, yaw, table)[:16]:
        log.info(f"{'X ' + why if why else f'O 점수 {score:.2f}'} | {name} | J {np.round(grab).astype(int).tolist()} | 바닥까지 {floor_gap(grab, table):.0f}mm")


if __name__ == "__main__":
    cli()
