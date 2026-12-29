"""YOLO가 찾은 공구 조각들을 공구 하나의 윤곽으로 합친다. merge는 무슨 공구인지 보지 않고, merge_named는 조각들의 이름을 모아 함께 돌려준다.

같은 공구도 이미지 크기에 따라 손잡이나 머리의 일부가 빠진다. 여러 크기로 찾아 겹치는 것을 합치면 빠진 곳이 메워진다.
"""
import cv2
import numpy as np

SAME = 0.3                    # 작은 쪽 넓이의 이 배수보다 많이 겹치면 같은 공구로 본다
GAP = 15                      # 한 공구의 조각 사이를 메우는 폭(픽셀)


def merge(masks, confs):
    """[(확신도, 윤곽 Nx2)]. masks는 같은 크기의 0/1 영상들, confs는 그 확신도. 확신도가 높은 것부터."""
    return [(conf, line) for conf, line, _ in merge_named(masks, confs)]


def merge_named(masks, confs, names=None):
    """[(확신도, 윤곽 Nx2, {이름: 그 이름으로 답한 조각의 가장 높은 확신도})]. names는 조각마다의 이름(없으면 빈 사전).
    합친 공구 하나를 여러 이름으로 답할 수 있다(몽키를 커터칼로도 답하는 것처럼). 어느 이름을 믿을지는 받는 쪽이 정한다."""
    names = [None] * len(masks) if names is None else list(names)
    groups = []
    for conf, mask, name in sorted(zip(confs, masks, names), key=lambda m: -m[0]):
        mask = np.asarray(mask) > 0
        if not mask.any():
            continue
        votes = {} if name is None else {name: float(conf)}
        same = [g for g in groups if (g[1] & mask).sum() > SAME * min(g[1].sum(), mask.sum())]
        for g in same:
            mask, conf = mask | g[1], max(conf, g[0])
            for n, c in g[2].items():
                votes[n] = max(c, votes.get(n, 0.0))
            groups = [h for h in groups if h is not g]
        groups.append((conf, mask, votes))
    out = []
    for conf, mask, votes in sorted(groups, key=lambda g: -g[0]):
        whole = cv2.morphologyEx(np.pad(mask, GAP).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((GAP, GAP)))
        line = max(cv2.findContours(whole, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0] - GAP
        if len(line) > 10:
            out.append((float(conf), line, dict(sorted(votes.items(), key=lambda v: -v[1]))))
    return out
