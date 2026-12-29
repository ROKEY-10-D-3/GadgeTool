"""물방울 구멍이 있는 몽키(PLAY TOOL)를 YOLO 윤곽으로 찾아, 막대가 지나갈 점과 잡을 곳을 정한다(docs/tool_hole.md).

물방울은 둥근 끝이 손잡이 끝 쪽이다. 걸면 둥근 끝이 막대에 얹힌다. 막대가 지나갈 때 여유가 가장 큰 점은
구멍의 가운데가 아니라 둥근 끝에서 6mm 안쪽이다. 이 점에서는 지름 12mm인 둥근 구멍과 여유가 같다(hooks.json의 hole)."""
import cv2
import numpy as np
from gt_vision.grasp import CannotGrasp, plan, to_plane

from gt_control.robot import Stop
from gt_control.tool_hole import NoHole, find_hole
from gt_control.tool_pick import finish, ground

SHORT = 1.0             # 사진에서는 둥근 끝이 실제보다 이만큼(mm) 안쪽으로 보인다. 자와 찍은 사진과 비교했다
WIDTH_MISS = 5.0        # 잡을 곳의 폭이 등록한 값과 이만큼(mm) 넘게 다르면 다른 공구이거나 가려진 것이다


def find_drop(regions, bgr, dep, K, T, table, roi, tool):
    """regions(YOLO가 몽키라고 본 윤곽들, 화면 픽셀)에서 구멍을 잴 수 있는 하나를 찾는다. 하나가 아니면 Stop"""
    P, seen, flat, height = ground(dep, K, T, table, roi)
    good, why = [], []
    for outline in regions:
        try:
            good.append(measure(np.asarray(outline, float), bgr, K, T, P, seen, roi, tool))
        except (Stop, NoHole, CannotGrasp) as e:
            why.append(str(e))
    if len(good) != 1:
        raise Stop(f"몽키가 {len(good)}개로 보입니다. 하나만 남겨 주세요." if good else f"몽키의 구멍을 찾지 못했습니다({' / '.join(why)}).")
    g, flat_outline, outline, me, spot = good[0]
    return finish(g, flat_outline, outline, me & seen, me, P, seen, flat, height, spot, tool["thick"])


def measure(outline, bgr, K, T, P, seen, roi, tool):
    x0, y0, w, h = roi
    if len(outline) < 20:
        raise Stop("윤곽이 너무 작습니다")
    low, high = outline.min(0), outline.max(0)
    if low[0] < x0 + 3 or low[1] < y0 + 3 or high[0] > x0 + w - 4 or high[1] > y0 + h - 4:
        raise Stop("공구가 상자 밖으로 나갔습니다")
    me = np.zeros((h, w), np.uint8)
    cv2.fillPoly(me, [np.rint(outline - [x0, y0]).astype(np.int32)], 1)
    around = seen & (cv2.dilate(me, np.ones((61, 61))) > 0) & (cv2.dilate(me, np.ones((15, 15))) == 0)
    if around.sum() < 500:
        raise Stop("공구 둘레의 바닥이 보이지 않습니다")
    floor = float(np.median(P[around][:, 2]))
    hole = find_hole(bgr, outline, K, T, floor, tool["thick"])
    flat_outline = to_plane(outline, K, T, floor + tool["thick"])    # 윤곽은 공구 윗면에 있다
    g = plan(flat_outline, hole=(hole.x, hole.y), grip=tool["grip"])
    way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])      # 구멍 쪽
    side = np.array([-way[1], way[0]])
    along, across = hole.outline @ way, hole.outline @ side
    spot = way * (along.max() + SHORT - tool["hole"] / 2) + side * (across.min() + across.max()) / 2
    g = plan(flat_outline, hole=tuple(spot), grip=tool["grip"])
    if abs(g.width - tool["width"]) > WIDTH_MISS:
        raise Stop(f"잡을 곳의 폭이 {g.width:.0f}mm라 등록한 {tool['width']:.0f}mm와 다릅니다")
    return g, flat_outline, outline, me.astype(bool), (float(spot[0]), float(spot[1]), float(hole.width))
