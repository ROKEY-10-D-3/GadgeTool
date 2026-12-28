import numpy as np

from gt_bringup import cloud_share as cs


def test_찍힌_시각의_관절각을_앞뒤에서_구함():
    history = [(1.0, np.zeros(6)), (1.1, np.full(6, 10.0)), (1.2, np.full(6, 30.0))]
    assert np.allclose(cs.joints_at(history, 1.05), 5)
    assert np.allclose(cs.joints_at(history, 1.15), 20)
    assert np.allclose(cs.joints_at(history, 1.2), 30)
    assert cs.joints_at(history, 0.9) is None and cs.joints_at(history, 1.3) is None


def test_지도는_칸마다_하나이고_한도를_넘지_않음(monkeypatch):
    monkeypatch.setattr(cs, "MOST", 3)
    m = cs.Map()
    m.add(np.array([[1.0, 1, 1], [2, 2, 2], [50, 0, 0]]), np.zeros((3, 3), np.uint8))
    assert len(m.arrays()[0]) == 2
    m.add(np.array([[1.0, 1, 1], [100, 0, 0], [200, 0, 0]]), np.full((3, 3), 9, np.uint8))
    points, colors = m.arrays()
    assert len(points) == 3 and (colors[0] == 9).all()
