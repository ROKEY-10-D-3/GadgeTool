"""잡으려는 공구가 등록된 공구인지 가른다. ROS 없이 동작한다.

같은 종류(스패너)여도 재질과 무게가 다르면 다른 공구로 본다. 그래서 YOLO가 알려 주는 종류에 더해,
손목 카메라로 잰 길이와 폭(잡기 전), 들어서 느낀 무게(든 뒤)를 등록된 공구 한 자루 한 자루와 견준다.
공장에서 똑같이 나온 두 자루는 가리지 못하지만, 그런 두 자루는 잡는 곳도 같다.

등록된 공구는 ITEMS 폴더에 한 자루에 파일 하나(JSON)로 둔다. 이 파일을 쓰는 등록 단계와 DB에 넣는 단계는 따로 만든다.
  {"id": "wrench_02", "kind": "wrench", "length_mm": 206, "width_mm": 24, "weight_g": 285, ...}
오차 기준은 처음 값이다. balance_log.csv에 쌓인 값으로 고친다.
"""
import json
import os
import re
from typing import NamedTuple

import cv2
import numpy as np

from gt_control.common import settings

ITEMS = os.path.join(settings.DATA_DIR, "tools")
SURE = 0.6                    # YOLO 확신도가 이보다 낮으면 무슨 공구인지 모른다고 본다
OVERLAP = 0.3                 # 잡으려는 윤곽과 YOLO 윤곽이 작은 쪽 넓이의 이만큼 겹치면 같은 공구로 본다
LENGTH_TOL = 5.0              # mm. 손목 카메라로 잰 길이의 흔들림
WIDTH_TOL = 2.0               # mm. 가장 넓은 곳의 폭
WEIGHT_TOL, WEIGHT_MIN = 0.10, 15.0   # 무게는 등록 무게의 10%와 15g 가운데 큰 쪽까지 같다고 본다
KO = {"hammer": "망치", "cutter": "커터칼", "ruler": "쇠자", "screwdriver": "드라이버", "monkey_wrench": "몽키",
      "wrench": "렌치", "file": "쇠줄", "square": "직각자", "saw": "톱", "pliers": "플라이어"}


class Match(NamedTuple):
    state: str                # known: 크기까지 맞음(무게는 들어 보고 확인), new: 같은 크기의 등록 공구가 없음, unsure: 종류를 모름
    kind: str                 # YOLO가 답한 종류. 모르면 ""
    conf: float
    item: dict                # known일 때 맞은 공구
    why: str


def load(folder=None):
    """등록된 공구들. 읽지 못한 파일은 (파일 이름, 까닭)으로 따로 돌려준다."""
    folder, items, bad = folder or ITEMS, [], []
    if not os.path.isdir(folder):
        return items, bad
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                item = json.load(f)
            float(item["length_mm"]), float(item["width_mm"])
            items.append(dict(item, id=item.get("id") or name[:-5]))
        except (OSError, ValueError, KeyError, TypeError) as e:
            bad.append((name, str(e)))
    return items, bad


def next_id(kind, items, folder=None):
    """kind_01, kind_02처럼 비어 있는 다음 이름. 읽지 못한 파일의 이름도 피한다."""
    folder = folder or ITEMS
    used = {i["id"] for i in items} | ({n[:-5] for n in os.listdir(folder)} if os.path.isdir(folder) else set())
    k = 1
    while f"{kind}_{k:02d}" in used:
        k += 1
    return f"{kind}_{k:02d}"


def good_id(text):
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,39}", text))


def save_item(item, folder=None):
    """한 자루를 folder/id.json으로 남긴다. 같은 이름이 있으면 덮어쓰지 않고 FileExistsError. 남긴 경로."""
    folder = folder or ITEMS
    if not good_id(item["id"]):
        raise ValueError(f"이름에는 영문 소문자, 숫자, _, -만 쓸 수 있습니다: {item['id']}")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, item["id"] + ".json")
    with open(path, "x", encoding="utf-8") as f:                 # "x": 있으면 실패한다
        f.write(json.dumps(item, ensure_ascii=False, indent=2) + "\n")
    return path


def kind_of(outline, named, shape):
    """잡으려는 윤곽(픽셀)과 겹치는 YOLO 윤곽들의 이름 점수 {이름: 평균 확신도}. 높은 것부터.
    named: [(윤곽, 이름, {이름: 확신도})]. 여러 번 찍은 것을 모두 넣는다. 찍을 때마다 답한 이름이 다를 수 있어,
    겹친 윤곽마다의 확신도를 더해 겹친 개수로 나눈다. 한 번만 답한 이름은 점수가 낮아진다."""
    mine = cv2.fillPoly(np.zeros(shape[:2], np.uint8), [np.int32(outline)], 1) > 0
    hits = []
    for line, _, votes in named:
        theirs = cv2.fillPoly(np.zeros(shape[:2], np.uint8), [np.int32(line)], 1) > 0
        small = min(mine.sum(), theirs.sum())
        if small and (mine & theirs).sum() > OVERLAP * small:
            hits.append(votes)
    score = {}
    for votes in hits:
        for n, c in votes.items():
            score[n] = score.get(n, 0.0) + c / len(hits)
    return dict(sorted(score.items(), key=lambda v: -v[1]))


def ko(kind):
    return KO.get(kind, kind or "공구")


def same_size(item, length, width):
    return abs(float(item["length_mm"]) - length) <= LENGTH_TOL and abs(float(item["width_mm"]) - width) <= WIDTH_TOL


def size_text(item):
    return f"{item['id']} {float(item['length_mm']):.0f}x{float(item['width_mm']):.0f}mm"


def identify(score, length, width, items):
    """잡기 전 판단. score: kind_of의 결과, length/width: 손목 카메라로 잰 길이와 가장 넓은 폭(mm)."""
    kind, conf = next(iter(score.items()), ("", 0.0))
    here = f"길이 {length:.0f}mm, 폭 {width:.0f}mm"
    if conf < SURE:
        seen = f"YOLO: {ko(kind)} {conf:.2f}" if kind else "YOLO가 찾지 못함"
        alike = [size_text(i) for i in items if same_size(i, length, width)]
        return Match("unsure", kind if conf else "", conf, None,
                     f"무슨 공구인지 확실하지 않습니다({seen}, {here})." + (f" 크기가 같은 등록 공구: {', '.join(alike)}" if alike else ""))
    same_kind = [i for i in items if i.get("kind") == kind]
    fit = sorted((i for i in same_kind if same_size(i, length, width)),
                 key=lambda i: abs(float(i["length_mm"]) - length) + abs(float(i["width_mm"]) - width))
    if fit:
        return Match("known", kind, conf, fit[0], f"등록된 {ko(kind)} {fit[0]['id']}와 크기가 같습니다({here}). 들어서 무게로 확인합니다.")
    listed = ", ".join(size_text(i) for i in same_kind) or "없음"
    return Match("new", kind, conf, None, f"등록되지 않은 {ko(kind)}입니다({here}, YOLO {conf:.2f}). 등록된 {ko(kind)}: {listed}")


def weight_ok(item, felt_g):
    """들어서 느낀 무게가 등록 무게와 같은지. 등록 무게가 없으면 None"""
    if item.get("weight_g") is None:
        return None
    w = float(item["weight_g"])
    return abs(felt_g - w) <= max(WEIGHT_TOL * w, WEIGHT_MIN)


def center_spot(item, head_known):
    """등록된 무게중심을 지금 본 윤곽의 '가운데에서 화살표 쪽 mm'로 바꾼다. 쓸 수 없으면 None.
    화살표는 머리를 알아냈을 때만 머리 쪽을 가리킨다. 그래서 지금도 머리를 알아냈고(head_known),
    등록할 때도 머리 쪽 기준(center_toward == "head")이었을 때만 방향을 믿는다."""
    c = item.get("center_mm")
    if c is None or not head_known or item.get("center_toward") != "head":
        return None
    return float(c)


def hang_text(hang):
    """등록 파일의 걸기 값(register_hole.hang_entry)을 짧은 글로"""
    if not hang:
        return "없음"
    if hang.get("way") == "hole":
        return f"구멍 {hang.get('hole')}mm, 구멍에서 무게중심까지 {hang.get('grip')}mm"
    return {"head": f"머리 걸침, 머리 끝에서 무게중심까지 {hang.get('grip')}mm", "fork": "갈라진 사이 얹기"}.get(hang.get("way"), "정하지 않음")


def forget(name, folder=None, keep=None):
    """등록된 공구 한 자루를 등록에서 뺀다. 지우지 않고 keep 폴더로 옮겨 되돌릴 수 있게 한다. 옮긴 경로.
    keep: 기본은 ITEMS 옆의 tools_forgotten. 같은 이름이 있어도 덮어쓰지 않게 옮긴 시각을 붙인다."""
    from datetime import datetime
    folder = folder or ITEMS
    keep = keep or os.path.join(os.path.dirname(os.path.abspath(folder)), "tools_forgotten")
    if not good_id(name):
        raise ValueError(f"이름에는 영문 소문자, 숫자, _, -만 쓸 수 있습니다: {name}")
    path = os.path.join(folder, name + ".json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"등록된 공구 {name}이(가) 없습니다: {path}")
    os.makedirs(keep, exist_ok=True)
    to = os.path.join(keep, f"{name}_{datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
    os.replace(path, to)
    return to


def main(argv=None):
    """python3 -m gt_control.measure.tool_known list            등록된 공구를 본다
       python3 -m gt_control.measure.tool_known forget 이름      그 공구를 등록에서 뺀다(tools_forgotten으로 옮김)
       python3 -m gt_control.measure.tool_known forget --all     모두 뺀다. 로봇은 움직이지 않는다"""
    import argparse
    p = argparse.ArgumentParser(description="등록된 공구 보기와 빼기. 로봇은 움직이지 않는다")
    sub = p.add_subparsers(dest="what", required=True)
    sub.add_parser("list", help="등록된 공구를 본다")
    f = sub.add_parser("forget", help="등록에서 뺀다. 지우지 않고 tools_forgotten 폴더로 옮긴다")
    f.add_argument("names", nargs="*", help="뺄 이름(예: monkey_wrench_01)")
    f.add_argument("--all", action="store_true", help="등록된 공구를 모두 뺀다")
    p.add_argument("--folder", default=None, help=argparse.SUPPRESS)
    o = p.parse_args(argv)
    folder = o.folder or ITEMS
    items, bad = load(folder)
    if o.what == "list":
        for i in items:
            print(f"{i['id']}: {ko(i.get('kind'))}, 길이 {float(i['length_mm']):.0f}mm, 폭 {float(i['width_mm']):.0f}mm, "
                  f"무게 {i.get('weight_g')}g, 무게중심 {i.get('center_mm')}mm({i.get('center_toward')} 쪽), 걸기 {hang_text(i.get('hang'))}")
        for name, why in bad:
            print(f"{name}: 읽지 못함({why})")
        if not items and not bad:
            print(f"등록된 공구가 없습니다: {folder}")
        return 0
    names = [i["id"] for i in items] + [n[:-5] for n, _ in bad] if o.all else o.names
    if not names:
        p.error("뺄 이름을 적거나 --all을 붙이세요")
    code = 0
    for name in names:
        try:
            print(f"{name}: 등록에서 뺐습니다. 옮긴 곳: {forget(name, folder)}")
        except (OSError, ValueError) as e:
            print(f"{name}: 빼지 못했습니다. {e}")
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
