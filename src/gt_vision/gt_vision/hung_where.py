"""걸이판 한 장에서 찾은 공구를 위에서부터 왼쪽 순으로 센 후크 번호에 맞춘다."""
import cv2
import numpy as np

from gt_vision.rack_scan import DIRTY, HALF, SURE, holding, on_board, patch


def find(tools, view, image, depth, K, board):
    """tools.json의 원본 좌표 윤곽과 views.json의 한 자리로 (공구별 번호, 최고 점수)를 구한다."""
    rack, T = board.rack, np.asarray(view["camera"])
    axes, origin = np.stack([rack.r, rack.u, rack.n]), rack.hooks[0][1]
    hooks = {n: axes @ (board.hooks[i]["shape"][1] - origin) for n, i in enumerate(board.order, 1)}
    holes = (np.asarray(board.holes).reshape(-1, 3) - origin) @ axes.T
    centers = {n: (h @ axes + origin - T[:3, 3]) @ T[:3, :3] for n, h in hooks.items()}
    found, scores, used = {}, {}, {}
    weak = []
    for d in tools[view["name"]]:
        mask = np.zeros(depth.shape, np.uint8)
        cv2.fillPoly(mask, [np.int32(d["outline"])], 1)
        held = holding(on_board(depth, mask, K, T, origin, axes), hooks)
        name, score = d["name"].removesuffix("(바로)"), d["conf"]
        if held and not score >= SURE:
            weak.extend((name, n) for n in held)
            continue
        if not held:
            # 아래로 늘어지지 않아도 윤곽이 막대 자리를 덮으면 가림이다.
            for n, c in centers.items():
                uv = (K @ c)[:2] / c[2]
                if cv2.pointPolygonTest(np.int32(d["outline"]), tuple(uv), False) >= 0:
                    raise ValueError(f"{n}번 후크가 가려졌습니다.")
            continue
        if name in found and held != found[name]:
            raise ValueError(f"{name}가 두 곳에 보입니다: {found[name]}, {held}")
        if name not in found and used.keys() & set(held):
            raise ValueError(f"{held} 후크에 공구가 겹쳐 보입니다.")
        if name not in scores or score > scores[name]:
            found[name], scores[name] = held, score
            used.update(dict.fromkeys(held, mask))
    for name, n in weak:
        if n not in found.get(name, ()):
            raise ValueError(f"{n}번 후크가 가려졌습니다.")
    for n, h in hooks.items():
        if n in used:
            # 비스듬히 본 후크는 판에서 앞으로 나올수록 사진 속 자리가 달라진다.
            c = centers[n]
            r = round(HALF * K[0, 0] / c[2])
            for mm in (0, 40, 80):
                p = c + mm * (axes[2] @ T[:3, :3])
                u, v = np.rint((K @ p)[:2] / p[2]).astype(int)
                area = np.s_[max(0, v-r):v+r+1, max(0, u-r):u+r+1]
                z = depth[area]
                front = (used[n][area] == 0) & (z > 0) & (z < c[2] - 25)
                if front.sum() >= DIRTY * (2*r + 1)**2:
                    raise ValueError(f"{n}번 후크 앞이 가려졌습니다.")
            continue
        # patch는 20~105mm 아래만 본다. 검사 창을 올려 막대 주위도 본다.
        if not all(patch(image, depth, K, T, origin, axes, h + [0, up, 0], holes)[0] for up in (0, 40)):
            raise ValueError(f"{n}번 후크가 가려졌거나 비었는지 알 수 없습니다.")
    return found, scores
