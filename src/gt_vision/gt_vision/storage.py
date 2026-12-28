"""공구를 어떻게 보관할지(고리, 두 갈래, 꽂이) 윤곽의 치수로 정한다. 길이는 mm. 기준은 docs/storage.md.

  python3 -m gt_vision.storage 빈책상.png 물건.png [--distance 460] [--holes 23,0] [--save 그림.png]

두 사진은 카메라를 움직이지 않고 찍는다. 처음 보는 물건도 되고, 떨어뜨려 놓으면 여러 개를 한 번에 잰다.
구멍은 그림자와 반짝이는 쇠 때문에 사진으로 믿을 수 없어서, 자로 잰 지름을 사람이 넣는다.
"""
import argparse
import logging
import os
from typing import NamedTuple

import cv2
import numpy as np

HOOK, FORK, HOLDER, ASK = "고리", "두 갈래", "꽂이", "직접 정하기"
HOLE = 12.0                   # 고리에 걸 구멍의 최소 지름. 굵기 5mm 고리에 위아래로 3mm쯤 빗나가도 들어간다
SHOULDER = 8.0                # 머리가 손잡이보다 양쪽으로 각각 이만큼 넓어야 두 갈래에 걸린다
SOLID = 0.7                   # 머리 자리가 이만큼 차 있어야 한다. 벌어진 플라이어 손잡이를 머리로 보지 않게
HEAD = 0.4                    # 머리는 전체 길이의 이 비율 안에서 끝나야 한다. 드라이버의 긴 손잡이를 머리로 보지 않게
SPARE = 6.0                   # 두 갈래 사이를 손잡이보다 이만큼 넓게 둔다
SLIM = 50.0                   # 꽂이에 꽂을 수 있는 폭
LONG = (80.0, 250.0)          # 꽂이에 꽂을 길이. 길면 그만큼 높이 뽑아야 한다
RATIO = 3.0                   # 길이가 폭의 이 배수는 되어야 꽂이에서 서 있다


class Shape(NamedTuple):
    length: float
    width: float
    neck: float               # 머리 바로 아래 손잡이의 폭. 머리가 없으면 0
    shoulder: float           # 머리가 손잡이보다 더 나온 길이. 좌우 가운데 작은 쪽


class Storage(NamedTuple):
    kind: str
    also: tuple               # 기준에 맞는 다른 방식
    why: str
    gap: float                # 만들 거치대 치수: 두 갈래의 간격이나 꽂이의 입구. 해당 없으면 0


def measure(mask, mm):
    """윤곽을 채운 그림(0, 1)과 한 픽셀의 크기 -> Shape"""
    c = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float)
    mid, (w, h), deg = cv2.minAreaRect(c.astype(np.float32))
    a = np.radians(deg + (90 if h > w else 0))
    Q = (c - mid) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])   # 긴 쪽이 가로(x)
    Q = Q * mm * 2                                                                 # 한 칸이 0.5mm
    Q -= Q.min(0) - 2
    size = np.ceil(Q.max(0)).astype(int) + 3
    img = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(img, [np.round(Q).astype(np.int32)], 1)
    img = img[:, img.any(0)]
    low, high = img.argmax(0) / 2, (img.shape[0] - img[::-1].argmax(0)) / 2
    wide, full = high - low, img.sum(0) / 2 / (high - low)
    n, best = len(wide), (0.0, 0.0)
    for side in (1, -1):                                       # 양 끝을 번갈아 머리로 본다
        lo, hi, wd, fl = low[::side], high[::side], wide[::side], full[::side]
        top = int(np.argmax(wd[:int(n * 0.35)]))
        for x in range(top + 10, int(n * HEAD)):
            neck = slice(x, x + 20)                            # 10mm 길이의 손잡이
            left, right = lo[neck].min(), hi[neck].max()
            head = (lo[:x] < left - SHOULDER) & (hi[:x] > right + SHOULDER) & (fl[:x] > SOLID)
            if head.sum() >= 10:                               # 5mm 넘게 이어진 어깨
                out = min(left - np.median(lo[:x][head]), np.median(hi[:x][head]) - right)
                if out > best[1]:
                    best = float(right - left), float(out)
    return Shape(n / 2, min(w, h) * mm, *best)


def decide(shape, hole=0.0):
    """위에서부터 맞는 것을 고른다: 구멍 -> 머리 -> 가늘고 긴 것 -> 사람이 정하기"""
    fits = []
    if hole >= HOLE:
        fits.append((HOOK, f"구멍 {hole:.0f}mm", 0.0))
    if shape.shoulder >= SHOULDER:
        fits.append((FORK, f"머리가 양쪽으로 {shape.shoulder:.0f}mm씩 넓음", shape.neck + SPARE))
    if shape.width <= SLIM and LONG[0] <= shape.length <= LONG[1] and shape.length >= RATIO * shape.width:
        fits.append((HOLDER, f"폭 {shape.width:.0f}mm로 가늘고 긺", shape.width + SPARE))
    if not fits:
        return Storage(ASK, (), "맞는 방식이 없음", 0.0)
    kind, why, gap = fits[0]
    return Storage(kind, tuple(f[0] for f in fits[1:]), why, gap)


def outlines(empty, photo, mm):
    """빈 책상과 달라진 덩어리들(채운 그림). 왼쪽 위부터."""
    a, b = (cv2.GaussianBlur(x, (3, 3), 0).astype(float) for x in (photo, empty))
    diff = np.abs(a - b - np.median(a - b, (0, 1))).max(2)
    m = (diff > 40).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((9, 9)))
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if cv2.contourArea(c) * mm * mm < 500 or min(x, y) < 3 or x + w > m.shape[1] - 3 or y + h > m.shape[0] - 3:
            continue                                           # 작은 얼룩과 화면 끝에 잘린 것
        out.append(cv2.drawContours(np.zeros_like(m), [c], -1, 1, -1))
    return sorted(out, key=lambda k: (cv2.boundingRect(k)[1] // 150, cv2.boundingRect(k)[0]))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = logging.getLogger("storage")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("empty")
    p.add_argument("photo")
    p.add_argument("--distance", type=float, help="카메라에서 책상까지(mm). 없으면 빈책상_depth.png에서 읽는다")
    p.add_argument("--focal", type=float, default=910.0, help="초점거리(픽셀)")
    p.add_argument("--holes", default="", help="번호 순서대로 구멍 지름(mm). 없으면 0")
    p.add_argument("--save", help="번호를 그린 사진")
    a = p.parse_args()
    empty, photo = cv2.imread(a.empty), cv2.imread(a.photo)
    if empty is None or photo is None or empty.shape != photo.shape:
        p.error("두 사진을 읽을 수 없거나 크기가 다릅니다")
    if a.distance is None:
        depth = cv2.imread(os.path.splitext(a.empty)[0] + "_depth.png", cv2.IMREAD_UNCHANGED)
        if depth is None:
            p.error("--distance로 카메라에서 책상까지의 거리를 알려 주세요")
        h, w = depth.shape
        middle = depth[h // 3:h * 2 // 3, w // 3:w * 2 // 3]
        a.distance = float(np.median(middle[middle > 0]))
    mm = a.distance / a.focal
    holes = [float(v) for v in a.holes.split(",") if v]
    for i, m in enumerate(outlines(empty, photo, mm)):
        s = measure(m, mm)
        got = decide(s, holes[i] if i < len(holes) else 0.0)
        log.info(f"{i + 1}번: {got.kind} ({got.why}){', ' + '/'.join(got.also) + '도 됨' if got.also else ''} | "
                 f"길이 {s.length:.0f}, 폭 {s.width:.0f}, 목 {s.neck:.0f}mm" + (f" | 거치대 치수 {got.gap:.0f}mm" if got.gap else ""))
        x, y, *_ = cv2.boundingRect(m)
        cv2.drawContours(photo, cv2.findContours(m, cv2.RETR_EXTERNAL, 2)[0], -1, (0, 200, 0), 2)
        cv2.putText(photo, str(i + 1), (x, max(y - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    if a.save:
        cv2.imwrite(a.save, photo)


if __name__ == "__main__":
    main()
