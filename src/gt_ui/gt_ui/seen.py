"""인식한 공구(tools_seen)를 화면에 쓸 수 있게 거른다. 형식은 docs/ui.md에 있고, gt_vision과 아직 맞추지 않은 초안이다."""
import json
import math

from gt_ui.voice import TOOLS

FRESH, GONE = 1.0, 3.0                  # 받은 지 이만큼 지나면 흐리게, 지우기(초). static/seen.js와 같은 값
SURE = 0.5                              # 점수가 이보다 낮으면 이름 뒤에 ?를 붙인다. static/seen.js와 같은 값
MOST, CORNERS = 20, 60                  # 화면에 그릴 공구 수와 윤곽 점의 수
LONGEST, WIDEST = 200_000, 10_000       # 이보다 긴 글이나 큰 화면은 잘못 온 것으로 본다


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):          # NaN을 보내면 브라우저가 상태를 못 읽는다
        raise ValueError("숫자가 아님")
    return float(value)


def numbers(values, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"숫자 {count}개가 아님")
    return [number(v) for v in values]


def maybe(work, value):
    """없어도 되는 값. 잘못 왔으면 그 값만 버린다."""
    try:
        return None if value is None else work(value)
    except (ValueError, OverflowError):
        return None


def tool(item, size):
    if not isinstance(item, dict) or not isinstance(item.get("name"), str) or item["name"] not in TOOLS:
        raise ValueError("모르는 공구")

    def inside(point):
        return [round(min(max(v, 0.0), most), 1) for v, most in zip(numbers(point, 2), size)]

    def outline(points):
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError("윤곽이 아님")
        return [inside(p) for p in points[::-(-len(points) // CORNERS)]]
    conf, box = number(item.get("conf")), numbers(item.get("box"), 4)
    box = inside(box[:2]) + inside(box[2:])
    if not 0 <= conf <= 1 or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("점수나 상자가 잘못됨")
    return {"name": item["name"], "label": TOOLS[item["name"]], "conf": round(conf, 2), "box": box,
            "outline": maybe(outline, item.get("outline")), "xyz": maybe(lambda v: numbers(v, 3), item.get("xyz"))}


def clean(text):
    """({size, tools}, 버린 공구 수). 전체를 읽을 수 없으면 ValueError"""
    if len(text) > LONGEST:
        raise ValueError("너무 김")
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or not isinstance(data.get("tools"), list):
            raise ValueError("tools가 없음")
        size = numbers(data.get("size"), 2)
    except (RecursionError, OverflowError) as why:
        raise ValueError(str(why)) from why
    if not all(1 <= v <= WIDEST for v in size):
        raise ValueError("화면 크기가 잘못됨")
    good, bad = [], 0
    for item in data["tools"]:
        try:
            good.append(tool(item, size))
        except (ValueError, OverflowError):
            bad += 1
    good = sorted(good, key=lambda t: -t["conf"])[:MOST]
    return {"size": size, "tools": sorted(good, key=lambda t: (t["name"], t["box"]))}, bad      # 순서가 바뀌며 깜빡이지 않게


def labels(seen):
    """3D 화면의 이름표. 위치를 아는 공구만 {text, at: m, kind}"""
    if not seen:
        return []
    kind = "seen" if seen["age"] < FRESH else "seen old"
    return [{"text": t["label"] + ("" if t["conf"] >= SURE else "?"), "at": [round(v / 1000, 3) for v in t["xyz"]], "kind": kind}
            for t in seen["tools"] if t["xyz"]]
