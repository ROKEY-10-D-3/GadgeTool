#!/usr/bin/env python3
"""걸이 자리마다 공구가 있는지 화면에 보여 준다. 로봇에 연결하지 않고 움직이지도 않는다.

yolo-detection 컨테이너 안에서 실행한다(docs/scene_scan.md).

  python3 -m gt_vision.rack_view                         카메라로 본다. 자리 등록도 여기서 한다
  python3 -m gt_vision.rack_view --images 폴더           같은 자세에서 찍은 사진(images) 전체로 한 번 판단한다
  python3 -m gt_vision.rack_view --images 폴더 --edit    저장된 사진 위에서 자리를 등록한다

마우스로 끌기 = 새 자리, 누르기 = 자리 고르기, 0~9 = 있어야 할 공구, e = 지금 모습을 빈 자리 사진으로,
x = 고른 자리 지우기, w = 파일로 저장, Space = 결과 남기기, n = 다음 사진(--edit), q = 끝내기
"""
import argparse
import glob
import json
import os
import sys
import time
from collections import deque

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_vision import ruler_detect as rd
from gt_vision.rack import EMPTY, FRAMES, OTHER, PRESENT, UNKNOWN, WEAK, Seen, Slot, judge, outside

log = get_logger("rack_view")
WINDOW = "rack_view"
MODEL = "tools12_s17.pt"   # 손목 카메라용 최신 모델
NOT_TOOLS = ("nut_plate", "bolt")  # 최신 모델은 너트 플레이트와 볼트도 알아본다. 공구가 아니라서 뺀다
KEEP = 10                     # 최근 몇 장으로 판단할지
STALE = 1.0                   # 영상이 이만큼(초) 끊기면 전에 본 것을 버린다
SMALLEST = 20                 # 이보다 작게(픽셀) 끌면 자리로 만들지 않는다
LOOK = {PRESENT: (rd.GREEN, "OK"), EMPTY: ((0, 200, 255), "EMPTY"), OTHER: (rd.RED, "WRONG"), UNKNOWN: ((170, 170, 170), "UNKNOWN")}
WHY = {"둘 이상": "TWO TOOLS", "점수": "WEAK", "걸쳐": "ON THE EDGE", "빈 자리 사진": "NO EMPTY PHOTO", "가려짐": "BLOCKED?",
       "모자람": "WAIT", "장마다": "UNSTABLE"}


class Finder:
    def __init__(self):
        import torch
        from ultralytics import YOLO
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(MODEL)
        self.names = [self.model.names[i] for i in range(len(self.model.names))]

    def find(self, bgr):
        r = self.model.predict(bgr, classes=[i for i, n in self.model.names.items() if n not in NOT_TOOLS], conf=WEAK, imgsz=640, retina_masks=True, device=self.device, verbose=False)[0]
        if r.masks is None:
            return []
        masks = [m.cpu().numpy().astype(np.uint8) for m in r.masks.data]
        return [Seen.of(self.names[int(c)], float(s), m) for c, s, m in zip(r.boxes.cls, r.boxes.conf, masks) if m.any()]


def save(folder, slots, size):
    """자리는 rack.json에, 빈 자리 사진은 그 옆에 남긴다. size는 화면의 (가로, 세로)"""
    os.makedirs(folder, exist_ok=True)
    rows = []
    for i, s in enumerate(slots):
        photo = None if s.empty is None else f"empty_{i + 1}.png"
        if photo and not cv2.imwrite(os.path.join(folder, photo), s.empty):
            raise OSError(f"빈 자리 사진을 저장하지 못했습니다: {photo}")
        rows.append({"name": s.name, "tool": s.tool, "box": list(s.box), "empty": photo})
    with open(os.path.join(folder, "rack.json"), "w", encoding="utf-8") as f:
        json.dump({"size": list(size), "slots": rows}, f, ensure_ascii=False, indent=2)


def load(folder):
    """(자리 목록, 화면 크기). 등록한 적이 없으면 ([], None)"""
    path = os.path.join(folder, "rack.json")
    if not os.path.exists(path):
        return [], None
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    slots = []
    for r in data["slots"]:
        empty = cv2.imread(os.path.join(folder, r["empty"])) if r["empty"] else None
        if r["empty"] and empty is None:
            log.warning(f"{r['name']}: 빈 자리 사진 {r['empty']}이 없습니다. 비어 있는지 판단하지 않습니다.")
        slots.append(Slot(r["name"], r["tool"], tuple(r["box"]), empty))
    return slots, tuple(data["size"])


def line(s):
    extra = f" - {s.seen}" if s.state == OTHER else f" - {s.why}" if s.why else ""
    return f"{s.slot.name}({s.slot.tool}): {s.state}{extra} [{s.agree:.0%}]"


def report(states, stray):
    for s in states:
        log.info(line(s))
    for tool, box in stray:
        log.info(f"자리 밖: {tool}, 화면 위치 {box}")


def draw(bgr, states, stray, chosen=None):
    """창에는 한글을 쓸 수 없어 영어로 쓴다."""
    img = bgr.copy()
    for i, s in enumerate(states):
        x0, y0, x1, y1 = s.slot.box
        color, word = LOOK[s.state]
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 4 if i == chosen else 2)
        detail = s.seen if s.state == OTHER else next((e for k, e in WHY.items() if k in s.why), "")
        rd.text(img, f"{s.slot.name} {s.slot.tool}", (x0, max(y0 - 8, 20)), color, 0.6)
        rd.text(img, f"{word} {detail}", (x0 + 4, y0 + 22), color, 0.6)
    for tool, (x0, y0, x1, y1) in stray:
        cv2.rectangle(img, (x0, y0), (x1, y1), rd.WHITE, 1)
        rd.text(img, f"{tool} OUTSIDE", (x0, min(y1 + 20, img.shape[0] - 5)), rd.WHITE, 0.5)
    return img


class Editor:
    """마우스와 키로 자리를 고친다."""

    def __init__(self, slots, names):
        self.slots, self.names = slots, names
        self.chosen, self.start, self.end = None, None, None
        self.unsaved, self.size = False, None

    def mouse(self, event, x, y, *_):
        if self.size:
            x, y = min(max(x, 0), self.size[0]), min(max(y, 0), self.size[1])
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = self.end = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.start:
            self.end = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.start:
            (a, b), self.start = self.start, None
            box = (min(a, x), min(b, y), max(a, x), max(b, y))
            if box[2] - box[0] >= SMALLEST and box[3] - box[1] >= SMALLEST:
                used = {s.name for s in self.slots}
                name = next(f"S{i}" for i in range(1, len(used) + 2) if f"S{i}" not in used)
                self.slots.append(Slot(name, self.names[0], box))
                self.chosen, self.unsaved = len(self.slots) - 1, True
            else:
                self.chosen = next((i for i, s in enumerate(self.slots)
                                    if s.box[0] <= x < s.box[2] and s.box[1] <= y < s.box[3]), None)

    def key(self, k, bgr):
        if self.chosen is None:
            return
        s = self.slots[self.chosen]
        if ord("0") <= k <= ord("9") and k - ord("0") < len(self.names):
            s.tool = self.names[k - ord("0")]
        elif k == ord("e"):
            s.empty = bgr[s.box[1]:s.box[3], s.box[0]:s.box[2]].copy()
            log.info(f"{s.name}: 지금 모습을 빈 자리 사진으로 정했습니다.")
        elif k == ord("x"):
            del self.slots[self.chosen]
            self.chosen = None
        else:
            return
        self.unsaved = True


class Photos:
    """--edit에서 카메라 대신 쓰는 사진. n을 누를 때마다 다음 장으로 넘어간다."""
    still = True

    def __init__(self, files):
        self.files, self.i = files, 0

    def frame(self):
        return self.i, cv2.imread(self.files[self.i % len(self.files)]), None

    def next(self):
        self.i += 1

    def close(self):
        pass


def window(finder, source, folder, slots, size, need):
    still = getattr(source, "still", False)
    editor, frames = Editor(slots, finder.names), deque(maxlen=KEEP)
    last, bgr, told = None, None, time.monotonic()
    log.info("0~9 = " + ", ".join(f"{i} {n}" for i, n in enumerate(finder.names)))
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, editor.mouse)
    try:
        while True:
            f, now = source.frame(), time.monotonic()
            if f and f[0] != last:
                if not still and last is not None and f[0] - last > STALE:
                    frames.clear()
                last, bgr = f[0], f[1]
                editor.size = (bgr.shape[1], bgr.shape[0])
                if size and size != editor.size:
                    sys.exit(f"등록할 때와 화면 크기가 다릅니다: {size} -> {editor.size}")
                frames.append((bgr, finder.find(bgr)))
                told = time.monotonic()
            elif not still and now - told > 5:
                told = now
                frames.clear()
                log.warning("카메라 영상이 오지 않습니다. 다른 터미널에서 realsense가 켜져 있는지 확인하세요.")
            if bgr is None:
                time.sleep(0.02)
                continue
            if not still and now - last > STALE:       # 멈춘 영상으로 판단하지 않는다
                frames.clear()
            states, stray = judge(slots, frames, need), outside(slots, frames)
            view = draw(bgr, states, stray, editor.chosen)
            if editor.start:
                cv2.rectangle(view, editor.start, editor.end, rd.WHITE, 1)
            rd.text(view, f"{len(frames)} frames  drag:new 0-9:tool e:empty x:delete w:save Space:log q:quit" + ("  *unsaved" if editor.unsaved else ""),
                    (12, view.shape[0] - 20), size=0.6)
            cv2.imshow(WINDOW, view)
            k = cv2.waitKey(15) & 0xFF
            if k == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("w"):
                save(folder, slots, editor.size)
                size, editor.unsaved = editor.size, False
                log.info(f"자리 {len(slots)}개를 저장했습니다: {folder}")
            elif k == ord(" "):
                report(states, stray)
            elif k == ord("n") and still:
                source.next()
            else:
                editor.key(k, bgr)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        source.close()
    if editor.unsaved:
        log.warning("저장하지 않은 변경은 버렸습니다. 남기려면 끝내기 전에 w를 누르세요.")


def from_files(finder, files, slots, size, out, need):
    if not slots:
        sys.exit("등록한 자리가 없습니다. 먼저 --edit이나 카메라 화면에서 등록하세요.")
    frames = []
    for p in files:
        bgr = cv2.imread(p)
        if (bgr.shape[1], bgr.shape[0]) != size:
            sys.exit(f"등록할 때와 화면 크기가 다릅니다: {p}")
        frames.append((bgr, finder.find(bgr)))
    states, stray = judge(slots, frames, need), outside(slots, frames)
    log.info(f"사진 {len(frames)}장으로 판단했습니다.")
    report(states, stray)
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, "rack.png"), draw(frames[-1][0], states, stray))
    log.info(f"그림: {out}/rack.png")


def main():
    ap = argparse.ArgumentParser(description="걸이 자리마다 공구가 있는지 확인한다. 로봇은 움직이지 않는다")
    ap.add_argument("--rack", default=os.path.join(rd.MODEL_DIR, "rack"), help="자리를 저장하고 읽을 폴더")
    ap.add_argument("--images", metavar="폴더", help="카메라 대신 images가 든 폴더. 모두 같은 자세에서 찍은 것이어야 한다")
    ap.add_argument("--edit", action="store_true", help="--images의 사진 위에서 자리를 등록한다")
    ap.add_argument("--need", type=int, default=FRAMES, help="판단에 필요한 최소 장수")
    ap.add_argument("--out", default="/tmp/rack_view", help="--images의 그림을 남길 폴더")
    a = ap.parse_args()
    if a.edit and not a.images:
        ap.error("--edit은 --images와 함께 씁니다. 카메라 화면에서는 바로 등록할 수 있습니다")
    if not 1 <= a.need <= KEEP:
        ap.error(f"--need는 1~{KEEP}이어야 합니다")
    rack, out = os.path.abspath(a.rack), os.path.abspath(a.out)
    files = sorted(glob.glob(os.path.join(os.path.abspath(a.images), "images", "*.png"))) if a.images else None
    if files == []:
        sys.exit(f"사진이 없습니다: {a.images}/images")
    slots, size = load(rack)
    os.chdir(rd.MODEL_DIR)
    if not os.path.exists(MODEL):
        sys.exit(f"{rd.MODEL_DIR}에 {MODEL}이 없습니다. GT_MODEL_DIR을 확인하세요.")
    finder = Finder()
    if files and not a.edit:
        from_files(finder, files, slots, size, out, a.need)
    else:
        window(finder, Photos(files) if files else rd.Camera(), rack, slots, size, a.need)


if __name__ == "__main__":
    main()
