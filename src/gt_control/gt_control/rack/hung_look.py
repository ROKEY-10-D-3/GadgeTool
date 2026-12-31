"""걸린 공구의 거는 점과 자루를 잰다. 길이는 mm, 자루 끝이 오른쪽으로 기울면 양의 각도(도).

  python3 -m gt_control.rack.hung_look 스캔폴더 hammer 1 2 --scene docs/scene
"""
import argparse
import json
import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from gt_control.rack import hung_find

# ---------------------------------------------------------------- 잡을 자리 고르기
# 걸린 공구에서 잡을 자리를 고른다. 로봇은 움직이지 않는다. 길이는 mm.
#
# hung_look이 잰 자리들을 무게중심에 가까운 것부터 늘어놓는다. 손이 들어가는지는 board_look이 차례로 길을 계산해 본다.
# 무게중심은 tools.json의 balance(머리 쪽 끝에서 무게중심까지)와 top(머리 쪽 끝에서 거는 점까지)으로 안다.
# 거는 점은 망치면 머리 밑면, 렌치면 구멍 가운데다. 둘 중 하나라도 없으면 사진에서 본 면적의 중심을 무게중심으로 보고,
# 그것도 모르면(공구가 다 보이지 않으면) 등록한 grip에 가까운 것부터 쓴다.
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


# ---------------------------------------------------------------- hung_look
S = 4                         # 판을 정면으로 편 사진의 1mm당 화소 수
X, Y = 60, 50                 # 거는 점 왼쪽, 위쪽 여백
PADS = 10.0                   # 손끝 면의 절반 폭. 잡을 곳에서 위아래로 이만큼 닿는다
EVEN = 1.5                    # 손끝이 닿는 동안 옆면이 이보다 들쭉날쭉하면 잡을 곳으로 쓰지 않는다


class Hung(NamedTuple):
    ok: bool
    why: str
    side: float
    up: float
    roll: float
    width: float
    seen: dict
    front: float             # 예상한 자리에서 판 바깥으로 벗어난 거리(mm)
    spots: tuple = ()        # 잡을 만한 곳들 (예상한 거는 점에서 아래로, 오른쪽으로 벗어난 거리, 폭)
    middle: float = float("nan")    # 예상한 거는 점에서 보이는 면적의 중심까지 아래로. 다 보이지 않으면 nan


def seat(tool, out):
    """걸렸을 때 판에서 공구 두께의 가운데까지. 재어 둔 값(seat)이 없으면 거는 길의 끝 out으로 본다."""
    return tool.get("seat", out)


def surface(gray, depth, H, distance, out, thick):
    """자루 안쪽의 깊이를 판 법선 방향 거리로 바꾼다. 판이나 후크, 깊이가 비는 곳은 쓰지 않는다."""
    if depth is None:
        return None
    y, x = np.nonzero((gray[(Y+22)*S:(Y+85)*S, (X-17)*S:(X+17)*S] < np.median(gray)*0.5)[::S, ::S])
    if len(x) < 200:
        return None
    p = H @ np.stack([(x+X-17)*S, (y+Y+22)*S, np.ones_like(x)])
    u, v = np.rint(p[:2] / p[2]).astype(int)
    z = depth[v, u]
    # 같은 광선 위에서는 카메라부터 판까지의 법선 거리도 깊이에 비례한다
    height = out + distance * (p[2] - z) / p[2]
    if ((z > 0) & (height > 70)).mean() > 0.25:
        raise ValueError("공구 앞이 가려짐")
    good = height[(height > 8) & (height < 65)]
    if len(good) < len(x)*0.6 or np.ptp(np.percentile(good, [15, 85])) > 7:
        return None
    return float(np.median(good) - thick/2 - out)


def anchor(mask, tool):
    """자루를 수직으로 돌린 뒤 망치 머리 밑면을 찾는다. 원점은 자루 중심선을 연장한 점."""
    ends = []
    for sign, length in ((-1, tool["left"]), (1, tool["right"])):
        cols = X*S + sign*np.arange(round((tool["neck"]/2+3)*S), round(length*S))
        wing = mask[(Y-40)*S:(Y+12)*S, cols]
        good = wing.sum(0) >= 7*S
        beyond = mask[(Y-40)*S:(Y+12)*S, X*S + sign*round((length+6)*S)]
        if good.mean() < 0.65 or beyond.sum() > 7*S:
            raise ValueError("망치 머리 양쪽이 보이지 않음")
        ends.append(12 - (wing[::-1, good].argmax(0)+0.5)/S)
    y = np.median(np.concatenate(ends))
    if any((abs(e-y) < 3).mean() < 0.55 for e in ends):
        raise ValueError("머리 밑면이 불분명함")
    return 0, y


def silhouette(gray, tool):
    """판을 편 사진에서 공구만 1인 그림"""
    black, white = np.percentile(gray, [3, 50])
    if white < 90 or black > white*0.5:
        raise ValueError("어두운 공구가 보이지 않음")
    dark = (gray < black + (white-black)*0.27).astype(np.uint8)
    # 판 구멍과 검은 표시는 자루와 이어지지 않는다. 흰 글씨는 양쪽 바깥선 사이에 둔다
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    ids = np.flatnonzero(stats[1:, cv2.CC_STAT_HEIGHT] > (tool["grip"]+15)*S) + 1
    ids = [i for i in ids if (labels[Y*S:, (X-18)*S:(X+18)*S] == i).sum() > 300*S*S]
    if len(ids) != 1:
        raise ValueError("공구가 없거나 자루가 가려짐")
    return (labels == ids[0]).astype(np.uint8)


def whole(gray, tool, angle, places):
    """공구 끝까지 편 사진에서 (면적의 중심까지 아래로, 잡을 만한 곳들). 다 보이지 않으면 (nan, 받은 places)
    면적의 중심은 두께와 재질이 고르다고 보고 무게중심 대신 쓴다."""
    nothing = float("nan"), places
    try:
        mask = silhouette(gray, tool)
    except ValueError:
        return nothing
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return nothing
    at = np.nonzero(mask)[0]
    y = np.arange(23, at.max()/S-Y, 0.5)
    rows = mask[((Y+y)*S).astype(int)]
    left, right = rows.argmax(1)/S-X, X-rows[:, ::-1].argmax(1)/S
    return float(at.mean()/S-Y), grips(y, left, right, np.tan(np.radians(angle)), tool)


def outline(gray, tool, seen):
    mask = silhouette(gray, tool)
    y = np.arange(23, tool["grip"]+23, 0.5)
    rows = mask[((Y+y)*S).astype(int)]
    left = rows.argmax(1)/S-X
    right = X-rows[:, ::-1].argmax(1)/S
    mid = (left+right)/2
    good = (rows.sum(1) > 0) & (abs(right-left-tool["width"]) < 5)
    for _ in range(2):
        if good.mean() < 0.8:
            raise ValueError("자루 폭이 다르거나 가려짐")
        slope, offset = np.polyfit(y[good], mid[good], 1)
        good &= abs(mid-slope*y-offset) < 1.3
    angle = np.arctan(slope)
    c, s = np.cos(angle), np.sin(angle)
    center = (X*S, Y*S)
    M = cv2.getRotationMatrix2D(center, -np.degrees(angle), 1)
    M[:, 2] -= M[:, :2] @ [offset*S, 0]
    straight = cv2.warpAffine(mask, M, gray.shape[::-1], flags=cv2.INTER_NEAREST)
    x0, y0 = anchor(straight, tool)
    side, up = offset+c*x0+s*y0, s*x0-c*y0
    if abs(np.degrees(angle)) > 12:
        raise ValueError(f"자루가 {abs(np.degrees(angle)):.0f}도 기울어 있음. {ONE_SIDE}")
    if abs(side) > 13 or abs(up) > 10:
        raise ValueError("거는 점이 예상 범위 밖")
    at = round((Y+y0+tool["grip"])*S)
    band = straight[at-3*S:at+3*S+1]
    a, b = band.argmax(1)/S-X, X-band[:, ::-1].argmax(1)/S
    width = np.median(b-a)
    seen["rows"] = min(seen.get("rows", 1), round(float(good.mean()), 3))
    if (abs(width-tool["width"]) > 4 or (band.sum(1) == 0).any()
            or (abs(a+width/2) > 1.5).mean() > 0.2 or (abs(b-width/2) > 1.5).mean() > 0.2):
        raise ValueError("잡을 곳의 양쪽 윤곽이 불분명함")
    return (side, up, np.degrees(angle), width), grips(y, left, right, slope, tool)


def grips(y, left, right, slope, tool, even=EVEN):
    """{아래로 내려온 거리: (오른쪽, 폭)}. 손끝이 닿는 길이만큼 양쪽 옆면이 곧은 곳만"""
    out = {}
    for down in np.arange(np.ceil((y[0]+PADS)/5)*5, y[-1]-PADS+0.1, 5):
        near = abs(y-down) <= PADS
        a, b = (edge[near]-slope*(y[near]-down) for edge in (left, right))
        if max(np.ptp(np.percentile(e, [5, 95])) for e in (a, b)) > even:
            continue
        low, high = np.percentile(a, 5), np.percentile(b, 95)       # 평평한 손끝은 튀어나온 곳에 먼저 닿는다
        if abs(high-low-tool["width"]) > 5:                          # 자루가 아니라 머리나 반대쪽 끝이다
            continue
        out[float(down)] = (low+high)/2, high-low
    return out


def common(found):
    """모든 사진에서 같은 자리로 잰 곳만 가운데값으로 남긴다."""
    out = []
    for down in sorted(set.intersection(*(set(f) for f in found))):
        v = np.array([f[down] for f in found])
        if (np.ptp(v, axis=0) <= [2, 1.5]).all():
            out.append((down, *np.median(v, axis=0).tolist()))
    return tuple(out)


def through_hole(shots, rack, hook, tool):
    """구멍으로 건 공구. 구멍이 원인지, 공구가 어두운지 따지지 않는다. measure와 같은 값을 돌려준다."""
    from gt_control.rack import hang

    shots = list(shots)
    seen, nan = dict(views=len(shots), depth=0, measured=0), float("nan")
    path_end = (hang.points(tool, [hook], rack)[-1][1] - hook[1]) @ rack.n
    down = (tool["hole"] - hang.ROD) / 2                      # 예상한 구멍 가운데는 후크 자리에서 이만큼 아래다
    front = nan
    try:
        founds = []
        for shot in shots:
            founds.append(hung_find.find(shot, rack, [hook], tool.get("down", 160)))
            seen["measured"] = seen["depth"] = len(founds)
        if len(founds) < 2:
            raise ValueError("사진이 두 장은 있어야 함")
        front = float(np.median([f.front for f in founds]) - tool["thick"] / 2 - seat(tool, path_end))
        rolls = [np.degrees(np.arctan(f.slope)) for f in founds]
        sides = [f.slope * tool["grip"] + f.offset for f in founds]
        spread = [np.ptp(sides), np.ptp(rolls), np.ptp([f.front for f in founds])]
        seen.update(zip(("side_range", "roll_range", "front_range"), np.round(spread, 2).tolist()))
        seen["rows"] = round(min(f.seen for f in founds), 3)
        if (np.array(spread) > [2, 2, 6]).any():
            raise ValueError("사진마다 공구 위치가 다름")
        if not -9 <= front <= 10:
            raise ValueError(f"공구가 앞뒤로 {front:.1f}mm 벗어남")
        side, low, room = hung_find.opening(shots, rack, hook, founds)
        seen["hole"] = round(2 * room, 1)
        if not -6 <= 2 * room - tool["hole"] <= 3:              # 두께에 가려 조금 작게 보인다. 작게 보는 쪽이 안전하다
            raise ValueError(f"구멍이 {2 * room:.1f}mm로 보임(등록 {tool['hole']:.1f}mm)")
        places = common([grips(f.down - down, f.left, f.right, f.slope, tool) for f in founds])
        width = min(places, key=lambda p: abs(p[0] - tool["grip"]))[2] if places else nan
        if not places:
            raise ValueError("손끝이 고르게 닿을 곳이 없음")
    except ValueError as e:
        return Hung(False, str(e), *[nan] * 4, seen, front)
    return Hung(True, "", side, down - low, float(np.median(rolls)), width, seen, front, places)


def measure(shots, rack, hooks, tool):
    """shots는 (BGR, 깊이 mm, K, 카메라에서 로봇으로 가는 4x4)들. 실패하면 보정값은 쓰지 않는다.
    seen은 화면에 든 장수, 깊이를 쓴 장수, 잰 장수, 자루 양쪽이 보인 최소 비율과 사진 간 최대 차이다.
    """
    from gt_control.rack import hang

    seen = dict(views=0, depth=0, measured=0)
    front = float("nan")

    def fail(why):
        return Hung(False, why, *([float("nan")]*4), seen, front)

    if len(hooks) != (1 if tool["way"] == "hole" else 2):
        return fail("후크 수가 맞지 않음")
    if tool["way"] == "hole":
        return through_hole(shots, rack, hooks[0], tool)
    spot = hang.points(tool, hooks, rack)[-1][1]
    path_end = (spot-hooks[0][1]) @ rack.n
    out = seat(tool, path_end)
    spot = spot + rack.n*(out-path_end)
    handle = tool.get("handle", tool["thick"])               # 깊이는 자루에서 잰다. 망치는 머리보다 얇다
    size = (2*X*S, round((Y+tool["grip"]+35)*S))
    values, shifts, found, middles = [], [], [], []
    full = (size[0], round((Y+tool.get("down", 160)+25)*S))     # 면적의 중심은 공구 끝까지 봐야 안다
    why = ""
    for image, depth, K, T in shots:
        if image is None or (depth is not None and depth.shape != image.shape[:2]):
            return fail("컬러와 깊이 사진 확인 필요")
        A = K @ T[:3, :3].T
        H = A @ np.stack([rack.r/S, -rack.u/S, spot-T[:3, 3]-X*rack.r+Y*rack.u], 1)
        p = H @ np.array([[0, size[0], 0, size[0]], [0, 0, size[1], size[1]], [1]*4])
        if not np.isfinite(p).all() or (p[2] <= 0).any() or T[:3, 2] @ rack.n > -0.6:
            continue
        uv = p[:2].T / p[2, :, None]
        if (uv < 1).any() or (uv >= np.array(image.shape[1::-1])-1).any():
            continue
        seen["views"] += 1
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        patch = cv2.warpPerspective(gray, H, size, flags=flags)
        distance = (T[:3, 3]-spot) @ rack.n
        try:
            shift = surface(patch, depth, H, distance, out, handle)
            if shift is not None:
                seen["depth"] += 1
                shifts.append(shift)
                H[:, 2] += A @ rack.n * shift
                patch = cv2.warpPerspective(gray, H, size, flags=flags, borderValue=255)
            value, places = outline(patch, tool, seen)
            values.append(value)
            q = H @ np.array([[0, full[0], 0, full[0]], [0, 0, full[1], full[1]], [1]*4])
            uv, center = q[:2].T / q[2, :, None], float("nan")
            if (uv >= 0).all() and (uv < image.shape[1::-1]).all():
                center, places = whole(cv2.warpPerspective(gray, H, full, flags=flags, borderValue=255), tool, value[2], places)
            found.append(places)
            middles.append(center)
            seen["measured"] += 1
        except ValueError as e:
            why = str(e)
    if shifts:
        front = float(np.median(shifts))
    if why:
        return fail("사진마다 공구가 다르게 보임. " + why if values else why)
    if not values:
        return fail("거는 점과 자루가 한 장에 보이지 않음")
    if len(shifts) != len(values):
        return fail("자루 깊이를 재지 못한 사진이 있음")
    if not abs(front) <= 4:
        return fail("공구가 앞뒤로 4mm 넘게 벗어남")
    spread = np.ptp(values, axis=0)
    seen.update(zip(("side_range", "up_range", "roll_range", "width_range"), spread.round(2).tolist()))
    if (spread > [2, 2, 2, 1.5]).any() or np.ptp(shifts) > 6:
        return fail("사진마다 공구 위치나 폭이 다름")
    return Hung(True, "", *np.median(values, axis=0).tolist(), seen, front, common(found),
                float(np.median(middles)) if np.ptp(middles) <= 6 else float("nan"))


def scan(folder):
    with open(folder / "views.json") as f:
        data = json.load(f)
    for v in data["views"]:
        name = v["name"]
        yield (cv2.imread(str(folder / (name+".png"))), cv2.imread(str(folder / (name+"_depth.png")), -1),
               np.array(data["K"]), np.array(v["camera"]))


def main():
    from gt_control.rack.hang_run import choose, Stop

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="+", type=int)
    parser.add_argument("--scene", default="docs/scene")
    args = parser.parse_args()
    try:
        tool, hooks, rack, _, _ = choose(args.tool, args.hooks, args.scene)
    except Stop as e:
        parser.error(str(e))
    print(measure(scan(args.folder), rack, hooks, tool))


if __name__ == "__main__":
    main()
