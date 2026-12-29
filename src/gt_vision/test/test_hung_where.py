from types import SimpleNamespace

import numpy as np
import pytest

from gt_vision.hung_where import find


def test_뒤집힌_사진의_망치와_렌치():
    # 사진에서 오른쪽이 판의 왼쪽, 아래가 위다. 한 픽셀이 1mm다.
    rack = SimpleNamespace(r=[-1, 0, 0], u=[0, 1, 0], n=[0, 0, -1],
                           hooks=[(i, np.array([x, 160, 600])) for i, x in enumerate([260, 210, 110, 50])])
    board = SimpleNamespace(rack=rack, order=range(4), holes=[], hooks={h[0]: dict(shape=h) for h in rack.hooks})
    image = np.full((200, 320, 3), 200, np.uint8)
    depth = np.full(image.shape[:2], 600, np.uint16)
    head = dict(name="hammer", conf=.7, outline=[[200, 170], [270, 170], [270, 150], [245, 150],
                                                [245, 35], [225, 35], [225, 150], [200, 150]])
    wrench = dict(name="wrench", conf=.8, outline=[[100, 170], [120, 170], [120, 40], [100, 40]])
    weak = dict(head, conf=.3)
    partial = dict(weak, outline=[[250, 170], [270, 170], [270, 40], [250, 40]])
    rows = [weak, partial, head, dict(head, name="hammer(바로)", conf=.9), wrench]
    args = dict(name="01", camera=np.eye(4)), image, depth, np.diag([600, 600, 1]), board
    assert find({"01": rows}, *args) == ({"hammer": [1, 2], "wrench": [3]}, {"hammer": .9, "wrench": .8})
    with pytest.raises(ValueError, match="1번"):
        find({"01": rows + [dict(head, name="unknown", conf=.3)]}, *args)
    with pytest.raises(ValueError, match="1번"):
        find({"01": [weak]}, *args)
    depth[140:150, 100:120] = 550
    assert find({"01": rows}, *args)[0]["wrench"] == [3]
    depth[140:165, 121:132] = 550
    with pytest.raises(ValueError, match="3번"):
        find({"01": rows}, *args)
    depth[140:165, 121:132] = 250
    with pytest.raises(ValueError, match="3번"):
        find({"01": rows}, *args)
    depth[:] = 600
    # 판 앞 80mm에 있는 물체는 3번 막대의 시작점보다 오른쪽에 찍힌다.
    depth[150:170, 148:168] = 520
    K = np.array([[600, 0, -200], [0, 600, 160], [0, 0, 1]])
    view = dict(name="01", camera=np.eye(4))
    view["camera"][:2, 3] = [-200, 160]
    with pytest.raises(ValueError, match="3번 후크 앞"):
        find({"01": rows}, view, image, depth, K, board)
    depth[:] = 600
    depth[150:170, 40:60] = 550
    with pytest.raises(ValueError, match="4번"):
        find({"01": rows}, *args)
    depth[:] = 600
    depth[60:140, 40:60] = 550
    with pytest.raises(ValueError, match="4번"):
        find({"01": rows}, *args)
    with pytest.raises(ValueError, match="두 곳"):
        find({"01": rows + [dict(wrench, outline=np.array(wrench["outline"]) - [60, 0])]}, *args)
