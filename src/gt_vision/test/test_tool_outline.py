import numpy as np

from gt_vision.tool_outline import merge, merge_named


def mask(*rects):
    m = np.zeros((200, 400), np.uint8)
    for x0, y0, x1, y1 in rects:
        m[y0:y1, x0:x1] = 1
    return m


def test_크기마다_다르게_빠진_공구를_하나로_합침():
    (conf, line), = merge([mask((50, 80, 200, 110)), mask((150, 80, 300, 110))], [0.6, 0.9])
    assert conf == 0.9 and line.min(0).tolist() == [50, 80] and line.max(0).tolist() == [299, 109]


def test_떨어진_공구는_따로_남고_확신도_순서로_나옴():
    out = merge([mask((10, 10, 100, 40)), mask((200, 100, 380, 140))], [0.5, 0.8])
    assert [c for c, _ in out] == [0.8, 0.5] and out[0][1].min(0).tolist() == [200, 100]


def test_둘을_잇는_조각이_나오면_한_공구로_합침():
    assert len(merge([mask((10, 50, 100, 80)), mask((120, 50, 220, 80)), mask((60, 50, 180, 80))], [0.9, 0.8, 0.7])) == 1


def test_조금_벌어진_틈과_영상_가장자리():
    (_, line), = merge([mask((0, 50, 100, 80), (108, 50, 200, 80))], [0.9])
    assert line.min(0).tolist() == [0, 50] and line.max(0).tolist() == [199, 79]


def test_빈_것은_버림():
    assert merge([mask()], [0.9]) == [] and merge([], []) == []


def test_이름을_모아_확신도_높은_순으로_돌려줌():
    (conf, line, votes), = merge_named([mask((50, 80, 200, 110)), mask((150, 80, 300, 110)), mask((60, 80, 210, 110))],
                                       [0.6, 0.9, 0.4], ["cutter", "monkey_wrench", "cutter"])
    assert conf == 0.9 and list(votes) == ["monkey_wrench", "cutter"] and votes["cutter"] == 0.6


def test_이름이_없으면_빈_사전이고_merge는_예전과_같음():
    a, b = [mask((10, 10, 100, 40)), mask((200, 100, 380, 140))], [0.5, 0.8]
    assert [v for *_, v in merge_named(a, b)] == [{}, {}]
    assert [(c, l.tolist()) for c, l in merge(a, b)] == [(c, l.tolist()) for c, l, _ in merge_named(a, b, ["x", "y"])]
