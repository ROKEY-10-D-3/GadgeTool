"""웹캠 사진에서 볼트(너트) 받침을 찾는다. ROS와 로봇 없이 쓴다. 길이는 픽셀.

받침은 빨강 블록 위에 볼트가 서 있고, 빨강 바로 아래에 노랑 블록이 붙어 있다.
빨강만 보면 보드마카 뚜껑이나 플라이어 손잡이도 잡히므로, 노랑이 아래에 붙은 빨강 덩어리만 받침으로 본다.
볼트 머리는 그 빨강 안의 검은 영역이다. 십자 홈 방향은 웹캠으로는 너무 작아서 읽지 않는다(손목 카메라 몫).
"""
from typing import NamedTuple

import cv2
import numpy as np

RED_MIN = 1500       # 받침의 빨강 덩어리는 이보다 넓다(픽셀 수)
YELLOW_MIN = 800     # 그 아래 노랑도 이보다 넓다
DARK_MIN = 40        # 볼트 머리의 검은 영역은 이보다 넓다


class Nut(NamedTuple):
    """찾은 볼트 머리의 픽셀 중심과 받침 상자(x, y, w, h). dark가 False면 검은 영역을 못 찾아 빨강 윗면 가운데로 대신한 것이다."""
    u: float
    v: float
    box: tuple
    dark: bool


def masks(img):
    """빨강, 노랑, 검정 영역"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    yellow = cv2.inRange(hsv, (18, 120, 120), (35, 255, 255))
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 60))
    k = np.ones((5, 5), np.uint8)
    return [cv2.morphologyEx(m, cv2.MORPH_OPEN, k) for m in (red, yellow)] + [dark]


def find(img, keep=None):
    """받침 위 볼트 머리. 못 찾으면 None. 받침 후보가 여럿이면 노랑이 많이 붙은 것부터 보고,
    keep(Nut)이 주어지면 그것이 참인 첫 후보를 고른다(예: 판 위에 있는 것만. 펜던트의 비상정지 버튼도 빨강 위 노랑이다)."""
    red, yellow, dark = masks(img)
    n, _, stats, _ = cv2.connectedComponentsWithStats(red)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < RED_MIN:
            continue
        below = yellow[y + h // 2:min(y + 2 * h, img.shape[0]), x:x + w]   # 빨강 아래쪽 반부터 한 블록 높이까지
        s = int(np.count_nonzero(below))
        if s >= YELLOW_MIN:
            boxes.append((s, (x, y, w, h)))
    for _, box in sorted(boxes, key=lambda b: -b[0]):
        nut = head(box, red, dark)
        if keep is None or keep(nut):
            return nut
    return None


def head(box, red, dark):
    """받침 상자 안의 볼트 머리. 볼트는 빨강 윗면에 있다: 빨강 상자 안에서 빨강이 아닌 검은 곳"""
    x, y, w, h = (int(v) for v in box)
    top = dark[y:y + h, x:x + w] & ~red[y:y + h, x:x + w]
    m, _, st, cen = cv2.connectedComponentsWithStats(top)
    if m > 1:
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[j, cv2.CC_STAT_AREA] >= DARK_MIN:
            return Nut(float(x + cen[j][0]), float(y + cen[j][1]), (x, y, w, h), True)
    return Nut(x + w / 2, y + h / 4, (x, y, w, h), False)


def where(nut, webcam, top, size=None):
    """볼트 머리의 베이스 좌표 (x, y, z) mm. top: 판 윗면에서 볼트 머리 윗면까지 높이(mm).

    웹캠이 비스듬히 내려다보므로 높이를 넣지 않으면 볼트가 웹캠에서 먼 쪽으로 밀려 나온다.
    판 밖이거나 수평선 위면 None."""
    z = webcam.z + top
    xy = webcam.to_world([[nut.u, nut.v]], z, size)[0]
    if not np.isfinite(xy).all():
        return None
    return float(xy[0]), float(xy[1]), float(z)


def draw(img, nut):
    """확인용 그림"""
    out = img.copy()
    if nut is None:
        cv2.putText(out, "no nut", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        return out
    x, y, w, h = nut.box
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.drawMarker(out, (round(nut.u), round(nut.v)), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.putText(out, f"({nut.u:.0f}, {nut.v:.0f}){'' if nut.dark else ' ?'}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    return out


def shoot(device="/dev/video0", warm=30):
    """웹캠으로 1280x720 한 장. 앞의 warm장은 노출이 자리잡도록 버린다."""
    c = cv2.VideoCapture(device, cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    try:
        for _ in range(warm):
            c.read()
        ok, img = c.read()
    finally:
        c.release()
    if not ok:
        raise SystemExit(f"웹캠을 못 열었습니다: {device}. 웹캠을 쓰는 다른 창을 끄세요.")
    return img


def main():
    import argparse
    p = argparse.ArgumentParser(description="웹캠 사진에서 볼트 받침 찾기 (로봇 안 움직임)")
    p.add_argument("image", nargs="?", help="사진 파일. 없으면 웹캠(/dev/video0)으로 지금 한 장 찍는다")
    p.add_argument("--device", default="/dev/video0", help="웹캠 장치. video2~7은 RealSense라 쓰지 않는다")
    p.add_argument("--out", help="표시한 그림을 저장할 곳")
    p.add_argument("--top", type=float, help="판 윗면에서 볼트 머리 윗면까지 높이(mm). 주면 로봇 좌표도 낸다")
    p.add_argument("--webcam", help="웹캠 맞춤 값 파일. 없으면 ~/gadgetool_data/webcam.json")
    a = p.parse_args()
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"사진을 못 읽음: {a.image}")
    else:
        img = shoot(a.device)
        import os, time
        d = os.path.expanduser("~/gadgetool_data/nut_test")
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, time.strftime("nut_%m%d_%H%M%S.png"))
        cv2.imwrite(f, img)
        print("찍은 사진:", f)
    nut = find(img)
    print(nut)
    if nut is not None and a.top is not None:
        from gt_vision.coordinate_transform import Webcam
        webcam = Webcam.load(a.webcam)
        flat = webcam.to_world([[nut.u, nut.v]], None, img.shape[1::-1])[0]
        got = where(nut, webcam, a.top, img.shape[1::-1])
        print(f"판 높이로 본 자리(참고): x={flat[0]:.1f} y={flat[1]:.1f} mm")
        print("볼트 머리: 못 바꿈" if got is None else f"볼트 머리: x={got[0]:.1f} y={got[1]:.1f} z={got[2]:.1f} mm")
    if a.out:
        cv2.imwrite(a.out, draw(img, nut))


if __name__ == "__main__":
    main()
