"""
고정된 웹캠으로 물건 사진을 모은다. 로봇은 움직이지 않는다. (C270)
웹캠과 배경이 그대로라, 물건을 옮길 때마다 한 장이면 된다. 빈 판 사진과 비교해 물건 자리를 안다.

  python3 -m gt_control.measure.webcam_shoot "너트 플레이트" 볼트      웹캠만 찍는다. 이름은 큰 것부터 적는다
  python3 -m gt_control.measure.webcam_shoot --mix 망치,직각자 "너트 플레이트,볼트"      여러 공구를 섞어 찍는다

--mix는 앞의 공구를 화면에 나온 순서대로 하나씩 놓으며 Enter. 놓은 것은 치우지 않고 쌓아 간다. 놓을 때마다 이름을 붙이므로 서로 닿아도 된다.
다 놓으면 뒤의 물건(큰 것부터)만 옮기며 MOVES번 찍고, 판을 비워 다음 배치로 간다. 놓아 둔 공구가 조금 밀리면 윤곽이 따라간다. 많이 움직였으면 u로 배치를 다시 한다. 끊겼으면 --resume 폴더로 이어 찍는다.
판 모서리가 가려 클릭하기 어려우면 --board "x,y x,y ..."로 쓸 영역의 점을 둘레를 따라 적는다. 그러면 클릭하지 않는다.

로봇 촬영과 함께 하려면 tool_shoot run에 --webcam "너트 플레이트,볼트"를 붙인다.
처음에 흰 판의 네 모서리를 클릭하고, 판을 비우고 Enter. 그다음부터 물건을 옮기고 Enter. 끝내려면 q나 Esc, 처음부터 다시 하려면 r. 화면에 적힌 이름이 맞는지 보고 찍는다.
볼트를 끼운 모습은 두 물건이 하나로 보여서 찍지 못한다. 웹캠이나 조명이 바뀌었으면 처음부터 다시 찍는다.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_control.common import settings
from gt_control.common.robot import Stop
from gt_control.common.tool_shoot import GREEN, RED, WHITE, Pen
from gt_control.measure.webcam_calibration import WINDOW, Cam

log = get_logger("webcam_shoot")

TOP = os.path.join(settings.DATA_DIR, "webcam_photos")
CHANGED = 28                  # 빈 판과 색이 이만큼 다르면 물건으로 본다
SOFT = 25                     # 밝기가 이 픽셀보다 넓게 서서히 바뀌면 그림자로 본다
SMALL = 60                    # 이보다 작은 덩어리(픽셀)는 버린다
MOVED = 12.0                  # 모든 물건이 앞 사진에서 이만큼(픽셀)도 옮겨지지 않았으면 다시 놓게 한다

MOVES = 6                     # --mix에서 한 배치마다 뒤의 물건을 옮겨 찍는 수
NEAR = 41                     # 이 픽셀 안에 있는 조각은 한 공구로 본다 (흰 판과 색이 비슷한 쇠는 끊겨 보인다)
SAME = 0.6                    # 놓아 둔 공구가 앞 윤곽과 이만큼 겹치면 살짝 밀린 것으로 보고 윤곽만 고친다. 덜 겹치면 다시 놓게 한다
EDGE = 5                      # 붙어 있는 물건을 나눌 때 놓아 둔 공구 둘레에서 빼는 픽셀


def board(corners, size):
    """클릭한 네 모서리의 안쪽(0/1 그림). 판 밖에서 사람이 움직여도 물건으로 보지 않게 한다."""
    out = np.zeros(size[:2], np.uint8)
    line = np.int32(corners)                                      # 네 점은 클릭 순서를 모르고, 더 많으면 --board로 차례대로 적은 것이다
    cv2.fillPoly(out, [cv2.convexHull(line) if len(line) == 4 else line], 1)
    return cv2.erode(out, np.ones((5, 5)))


def light(a, b, ok):
    """b가 a의 밝기가 되게 곱할 값. 자리마다 달라진 밝기(그림자, 자동 노출)를 물건을 빼고 넓게 어림한다."""
    k = 4                                                         # 넓게 보는 일이라 줄여서 빨리 한다
    a, b = (cv2.resize(x, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA) for x in (a, b))
    ok = (cv2.resize(ok, a.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0) & (b.min(2) > 60)
    ratio = (a + 1) / (b + 1)
    out = np.ones_like(a) * (np.median(ratio[ok], 0) if ok.any() else 1).astype(np.float32)
    for _ in range(4):
        w = (ok & (np.abs(a - b * out).max(2) < CHANGED)).astype(np.float32)
        full = cv2.GaussianBlur(w, (0, 0), SOFT / k)[..., None]
        near = cv2.GaussianBlur(ratio * w[..., None], (0, 0), SOFT / k) / np.maximum(full, 1e-6)
        out = np.where(full > 0.02, near, out)
    return out


def things(img, empty, inside):
    """빈 판과 달라진 덩어리의 윤곽 [Nx2]. 큰 것부터. inside: board()"""
    a, b = (cv2.GaussianBlur(x, (3, 3), 0).astype(np.float32) for x in (img, empty))
    gain = cv2.resize(light(a, b, inside), a.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    m = (np.abs(a - np.minimum(b * gain, 255)).max(2) > CHANGED).astype(np.uint8) * inside
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((7, 7)))
    found = [c for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(c) >= SMALL]
    return [c[:, 0] for c in sorted(found, key=cv2.contourArea, reverse=True)]


def problem(found, names, last):
    """찍으면 안 되는 이유. 괜찮으면 빈 글."""
    if len(found) != len(names):
        return f"물건 {len(names)}개가 {len(found)}개로 보입니다. 서로 떼어 놓고 손과 다른 물건을 치우세요."
    if last and max(np.linalg.norm(c.mean(0) - b) for c, b in zip(found, last)) < MOVED:
        return "앞 사진과 자리가 같습니다. 물건을 옮기세요."
    return ""


def shoot(cam, names, out, corners, show=cv2.imshow, key=cv2.waitKey):
    """q를 누를 때까지 찍고 장수를 돌려준다. corners: 클릭한 판 모서리가 쌓이는 목록"""
    os.makedirs(out, exist_ok=True)
    pen, empty, inside, last, n, note = Pen(), None, None, [], 0, ""
    while True:
        img = cam.read()
        view, found, text = img.copy(), [], f"웹캠: 흰 판의 네 모서리를 클릭하세요 ({len(corners)}/4)"
        for p in corners[:4]:
            cv2.circle(view, p, 5, RED, -1)
        if inside is None and len(corners) >= 4:
            text = "웹캠: 판을 비우고 손을 뺀 뒤 Enter"
        if empty is not None:
            found, text = things(img, empty, inside), f"웹캠: {n}장 찍음. 물건을 옮기고 손을 뺀 뒤 Enter, 끝내기 q, 처음부터 r"
        for c in found:
            cv2.drawContours(view, [c[:, None]], -1, GREEN, 2)
        if inside is not None:
            cv2.drawContours(view, cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, WHITE, 1)
        items = [(text, 20, 15, WHITE, 28), (note, 20, 55, RED, 28)]
        view = pen.write(view, items + [(name, int(c[:, 0].max()) + 8, int(c[:, 1].min()), GREEN, 22) for c, name in zip(found, names)])
        show(WINDOW, view)
        k = key(30) & 0xFF
        if k in (27, ord("q")):
            return n
        if k == ord("r"):                                         # 모서리 클릭부터 다시. 찍은 것은 덮어쓴다
            corners.clear()
            empty, inside, last, n, note = None, None, [], 0, ""
        if k not in (13, 10) or len(corners) < 4:
            continue
        img = cam.fresh()
        if empty is None:
            empty, inside = img, board(corners, img.shape)
            cv2.imwrite(os.path.join(out, "empty.png"), empty)
            cv2.imwrite(os.path.join(out, "board.png"), inside * 255)
            continue
        found = things(img, empty, inside)
        note = problem(found, names, last)
        if note:
            continue
        n, last = n + 1, [c.mean(0) for c in found]
        cv2.imwrite(os.path.join(out, f"{n:03d}.png"), img)
        with open(os.path.join(out, "shots.json"), "w", encoding="utf-8") as f:
            json.dump(dict(names=names, count=n), f, ensure_ascii=False)


def filled(lines, size):
    out = np.zeros(size[:2], np.uint8)
    cv2.fillPoly(out, [np.int32(c) for c in lines], 1)
    return out


def joined(found, size):
    """가까운 조각끼리 묶은 목록 [[윤곽, ...], ...]"""
    near = cv2.dilate(filled(found, size), np.ones((NEAR, NEAR), np.uint8)) if found else np.zeros(size[:2], np.uint8)
    marks, groups = cv2.connectedComponents(near)[1], {}
    for c in found:
        groups.setdefault(int(marks[c[0][1], c[0][0]]), []).append(c)
    return list(groups.values())


def lines(mask):
    return [c[:, 0] for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if cv2.contourArea(c) >= SMALL]


def follow(found, placed):
    """빈 판과 비교한 덩어리를 (윤곽을 고친 놓아 둔 공구, 새로 생긴 윤곽, 안 되는 이유)로 나눈다. found: things()"""
    size = (max([int(c[:, 1].max()) for c in found + [p for t in placed for p in t["parts"]]] + [0]) + 60,
            max([int(c[:, 0].max()) for c in found + [p for t in placed for p in t["parts"]]] + [0]) + 60)
    old, mine, new = [filled(t["parts"], size) for t in placed], [[] for _ in placed], []
    wide = np.zeros(size, np.uint8)
    for o in old:
        wide |= cv2.dilate(o, np.ones((2 * EDGE + 1, 2 * EDGE + 1), np.uint8))
    for c in found:
        m = filled([c], size)
        hit = [i for i, o in enumerate(old) if (m & o).sum() > 0.05 * min(int(m.sum()), int(o.sum()))]
        rest = lines(cv2.morphologyEx(m & (1 - wide), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
        if not hit:
            new.append(c)
        elif len(hit) == 1 and (m & old[hit[0]]).sum() > SAME * m.sum():
            mine[hit[0]].append(c)                                # 이 공구만 있는 덩어리
        else:                                                     # 공구끼리 또는 새 물건과 붙었다. 놓아 둔 공구는 앞 윤곽을 쓴다
            for i in hit:
                mine[i] += lines(m & old[i])
            new += rest
    out, why = [], ""
    for t, o, parts in zip(placed, old, mine):
        m = filled(parts, size) if parts else np.zeros(size, np.uint8)
        if (m & o).sum() < SAME * max(int((m | o).sum()), 1):
            why = why or f"{t['name']}이(가) 가려졌거나 움직였습니다. 하얀 윤곽에 맞게 되돌리세요. 안 되면 u"
            parts = t["parts"]
        out.append(dict(name=t["name"], parts=parts))
    return out, sorted(new, key=cv2.contourArea, reverse=True), why


def mix(cam, still, moving, out, corners, resume=False, show=cv2.imshow, key=cv2.waitKey):
    """공구를 하나씩 놓으며 찍고, 다 놓으면 moving만 옮기며 찍는다. q를 누르면 장수를 돌려준다."""
    os.makedirs(out, exist_ok=True)
    pen, shots, note, inside, before = Pen(), [], "", None, None
    placed, moves, last, turn, first = [], 0, [], 0, 0             # before: 이 배치의 빈 판, turn: 배치 번호, first: 이 배치의 첫 사진

    def turned():
        k = turn % max(len(still), 1)
        return still[k:] + still[:k]

    if resume:
        with open(os.path.join(out, "shots.json"), encoding="utf-8") as f:
            shots = json.load(f)["shots"]
        turn, inside = shots[-1]["turn"] - 1, board(corners, cam.read().shape)
        first = next(i for i, s in enumerate(shots) if s["turn"] == turn + 1)
        moves = sum(len(s["things"]) > len(still) for s in shots[first:])
        if moves >= MOVES or (not moving and len(shots[-1]["things"]) == len(still)):
            turn, moves = turn + 1, 0
        else:
            each = [dict(name=t["name"], parts=[np.array(p) for p in t["parts"]]) for t in shots[-1]["things"]]
            placed, last = each[:len(still)], [t["parts"][0].mean(0) for t in each[len(still):]]
            before = cv2.imread(os.path.join(out, f"empty{turn + 1}.png"))

    def look(img):
        """(놓아 둔 공구, 새로 놓인 물건들, 안 되는 이유)"""
        kept, found, why = follow(things(img, before, inside), placed)
        if len(placed) < len(still):
            groups = joined(found, img.shape)
            new = [dict(name=order[len(placed)], parts=groups[0])] if len(groups) == 1 else []
            why = why or ("" if new else f"새로 놓은 것이 {len(groups)}개로 보입니다. 하나만 더 놓고 손을 빼세요.")
        else:
            new, why = [dict(name=n, parts=[c]) for n, c in zip(moving, found)], why or problem(found, moving, last)
        edge = inside & (1 - cv2.erode(inside, np.ones((7, 7), np.uint8)))
        if not why and any((filled(t["parts"], img.shape) & edge).any() for t in new):
            why = "하얀 선에 걸렸습니다. 물건 전체를 선 안쪽에 놓으세요."
        return kept, new, why

    order = turned()
    while True:
        img = cam.read()
        view, kept, new = img.copy(), [], []
        for p in corners[:4]:
            cv2.circle(view, p, 5, RED, -1)
        if len(corners) < 4:
            text = f"웹캠: 흰 판의 네 모서리를 클릭하세요 ({len(corners)}/4)"
        elif before is None:
            text = f"{turn + 1}번째 배치: 판을 모두 비우고 손을 뺀 뒤 Enter, 끝내기 q"
        else:
            kept, new, _ = look(img)
            what = f"놓은 것은 두고 [{order[len(placed)]}] 추가로 놓고" if len(placed) < len(still) else f"{', '.join(moving)}만 옮기고 ({moves}/{MOVES})"
            text = f"{turn + 1}번째 배치: {what} 손을 뺀 뒤 Enter, 배치 다시 u, 끝내기 q"
        for t, colour in [(t, WHITE) for t in kept] + [(t, GREEN) for t in new]:
            cv2.drawContours(view, [c[:, None] for c in t["parts"]], -1, colour, 2)
        if inside is not None:
            cv2.drawContours(view, cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, WHITE, 1)
        tags = [(t["name"], int(np.vstack(t["parts"])[:, 0].max()) + 8, int(np.vstack(t["parts"])[:, 1].min()), GREEN, 22) for t in kept + new]
        show(WINDOW, pen.write(view, [(text, 20, 15, WHITE, 28), (f"{len(shots)}장 찍음", 20, 680, WHITE, 22), (note, 20, 55, RED, 28)] + tags))
        k = key(30) & 0xFF
        if k in (27, ord("q")):
            return len(shots)
        if k == ord("u") and before is not None:                  # 이 배치에서 찍은 것은 버린다
            del shots[first:]
            placed, moves, last, before, note = [], 0, [], None, ""
        elif k in (13, 10) and len(corners) >= 4:
            img = cam.fresh()
            if before is None:
                before, inside, first, note = img, board(corners, img.shape), len(shots), ""
                order = turned()
                cv2.imwrite(os.path.join(out, f"empty{turn + 1}.png"), img)
                cv2.imwrite(os.path.join(out, "board.png"), inside * 255)
                continue
            kept, new, note = look(img)
            if note:
                continue
            name = f"{len(shots) + 1:03d}.png"
            cv2.imwrite(os.path.join(out, name), img)
            shots.append(dict(file=name, turn=turn + 1, things=[dict(name=t["name"], parts=[c.tolist() for c in t["parts"]]) for t in kept + new]))
            if len(placed) < len(still):
                placed = kept + new
            else:
                placed, moves, last = kept, moves + 1, [t["parts"][0].mean(0) for t in new]
            if moves >= MOVES or (not moving and len(placed) == len(still)):
                placed, moves, last, before, turn = [], 0, [], None, turn + 1
        else:
            continue
        with open(os.path.join(out, "shots.json"), "w", encoding="utf-8") as f:
            json.dump(dict(mix=True, count=len(shots), shots=shots), f, ensure_ascii=False)


def session(names, out, still=None, corners=(), resume=False):
    """웹캠을 열어 찍고 닫는다."""
    cam, corners = Cam(), list(corners)
    try:
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, lambda e, x, y, *_: corners.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN and len(corners) < 4 else None)
        log.info(f"웹캠 사진 {mix(cam, still, names, out, corners, resume) if still else shoot(cam, names, out, corners)}장: {out}")
    finally:
        cam.close()
        cv2.destroyWindow(WINDOW)


def main():
    names, still, corners = sys.argv[1:], None, []
    folder = os.path.join(TOP, time.strftime("%Y%m%d_%H%M%S"))
    resume = "--resume" in names
    if resume:
        i = names.index("--resume")
        folder = os.path.expanduser("".join(names[i + 1:i + 2]))
        del names[i:i + 2]
        if not os.path.exists(os.path.join(folder, "shots.json")):
            return log.error(f"이어 찍을 폴더가 아닙니다: {folder}")
    if "--board" in names:
        i = names.index("--board")
        corners = [tuple(int(v) for v in p.split(",")) for p in " ".join(names[i + 1:i + 2]).split()]
        del names[i:i + 2]
        if len(corners) < 4:
            return print(__doc__)
    if names[:1] == ["--mix"]:
        still, names = ([x.strip() for x in a.split(",")] for a in (names[1:] + ["", ""])[:2])
    every = names + (still or [])
    if not every or not all(every) or every[0].startswith("-") or len(set(every)) != len(every):
        return print(__doc__)
    try:
        session(names, folder, still, corners, resume)
    except Stop as e:
        log.error(str(e))


if __name__ == "__main__":
    main()
