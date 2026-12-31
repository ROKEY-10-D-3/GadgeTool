import json
import sys
from types import SimpleNamespace as Data
from unittest.mock import Mock

import numpy as np
import pytest

from gt_bringup import tools_pub
from gt_bringup.tools_pub import Frames, TOOLS, calibration, camera, message
from gt_ui.seen import clean


def found(*names):
    n = len(names)
    points = np.array([[2, 2], [6, 2], [6, 6], [2, 6]])
    boxes = Data(cls=range(n), conf=[0.89] * n, xyxy=np.tile([2, 2, 6, 6], (n, 1)))
    return Data(orig_shape=(10, 12), boxes=boxes, names=names, masks=Data(xy=[points] * n) if n else None)


def image(ns=500_000_000, depth=False):
    pixels = np.zeros((10, 12, 3), np.uint8)
    if depth:
        pixels = np.full((10, 12), 900, np.uint16)
        pixels[2:7, 2:7] = 500
        pixels[4, 4] = 65000
    return Data(header=Data(stamp=Data(sec=8, nanosec=ns)), height=10, width=12, is_bigendian=False,
                encoding="16UC1" if depth else "rgb8", step=pixels.strides[0], data=pixels.tobytes())


def test_seen():
    r = found(*TOOLS)
    t = np.linspace(0, 2 * np.pi, 181)
    r.masks.xy[0] = 4 + 2 * np.c_[np.cos(t), np.sin(t)]
    seen, bad = clean(message(8.5, r, pytest.fail))
    assert bad == 0 and seen["size"] == [12, 10]
    assert {item["name"] for item in seen["tools"]} == TOOLS
    for item in seen["tools"]:
        assert item["conf"] == 0.89 and item["box"] == [2, 2, 6, 6]
        assert 3 <= len(item["outline"]) <= 60
    assert len(json.loads(message(8.5, r, pytest.fail))["tools"][0]["outline"]) <= 60


def test_empty_and_unknown():
    frames = Frames(Mock())
    for r in (found(), found("pen", "pen"), found("pen")):
        seen, bad = clean(message(8.5, r, frames.warn))
        assert bad == 0 and seen["tools"] == []
    frames.log.warning.assert_called_once()


def test_newest():
    frames, model = Frames(Mock()), Mock()
    model.predict.return_value = [found()]
    frames.color = image()
    assert frames.read(model, None, 0) is None
    assert frames.read(model, None, 1) is None
    frames.color = image(100)
    frames.color = image()
    assert json.loads(frames.read(model, None, 1)) == dict(stamp=8.5, size=[12, 10], tools=[])
    assert frames.read(model, None, 1) is None
    frames.color = image()
    assert frames.read(model, None, 1) is None
    model.predict.assert_called_once()


def test_position(monkeypatch):
    # 플랜지는 관절 1의 각도만큼 x로 이동하고, TCP에서 본 카메라는 y로 20mm 떨어져 있다
    X = np.eye(4)
    X[1, 3] = 20

    def flange(q):
        T = np.eye(4)
        T[0, 3] = q[0]
        return T

    settings = Data(load=lambda: {"calibration": "fake"}, path=str)
    monkeypatch.setitem(sys.modules, "gt_control.common", Data(settings=settings))
    monkeypatch.setattr(tools_pub, "flange", flange)
    monkeypatch.setattr(tools_pub, "TCP_LENGTH", 200)
    monkeypatch.setattr(np, "load", lambda path: X)
    pose = calibration(pytest.fail)
    frames = Frames(Mock())
    for ns, angle in [(400_000_000, 10), (600_000_000, 30)]:
        frames.joints(Data(header=image(ns).header, name=[f"joint_{i}" for i in range(6, 0, -1)],
                           position=[0] * 5 + [np.radians(angle)]))
    info = Data(width=12, height=10, k=[100, 0, 2, 0, 200, 2, 0, 0, 1])
    depths = [image(depth=True)]
    r = found("hammer")
    view = camera(image(), depths, info, frames.history, pose)
    seen, bad = clean(message(8.5, r, pytest.fail, view))
    assert bad == 0
    assert seen["tools"][0]["xyz"] == pytest.approx([30, 25, 700])
    assert pose([(7, np.zeros(6)), (9, np.zeros(6))], 8.5) is None
    for view in (camera(image(), [], info, frames.history, pose),
                 camera(image(), depths, info, [], pose),
                 camera(image(), depths, None, frames.history, pose),
                 camera(image(), depths, info, frames.history, None),
                 camera(image(), [image(100, True)], info, frames.history, pose)):
        assert "xyz" not in json.loads(message(8.5, r, pytest.fail, view))["tools"][0]
    monkeypatch.setattr(np, "load", Mock(side_effect=FileNotFoundError("fake")))
    log = Mock()
    assert calibration(log) is None
    log.warning.assert_called_once()


def test_same_as_control():
    """scipy 없이 따로 적은 계산이 로봇 쪽 계산과 같은지"""
    from gt_control.common import auto_calib
    assert tools_pub.TCP_LENGTH == auto_calib.TCP_LENGTH
    for q in ([0, 0, 90, 0, 90, 0], [31, -22, 104, 15, 63, -140], [-80, 40, -70, 200, -95, 10]):
        assert np.allclose(tools_pub.flange(q), auto_calib.forward(q)[-1])


def test_no_valid_depth():
    view = np.zeros((10, 12), np.uint16), np.eye(3), np.eye(4)
    r = found("ruler")
    assert "xyz" not in json.loads(message(8.5, r, pytest.fail, view))["tools"][0]
    r.masks = None
    seen, bad = clean(message(8.5, r, pytest.fail, view))
    assert bad == 0 and seen["tools"][0]["outline"] is None and seen["tools"][0]["xyz"] is None
