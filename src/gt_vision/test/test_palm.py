"""손목이 아래, 손끝이 위인 합성 영상 좌표로 확인한다."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import mock_open

import numpy as np
import pytest

from gt_vision.coordinate_transform import Webcam
from gt_vision.palm import Stability, analyze, detect, load_camera, palm_axes


def points(x=0):
    p = np.array([(100, 200), (130, 180), (150, 160), (165, 145), (180, 130)]
                 + [(u, v) for u in (130, 110, 90, 70) for v in (120, 90, 70, 50)])
    return p + [x, 0]


def test_편_손(monkeypatch):
    hand = analyze(points(), "Right")
    assert hand.opened and hand.facing
    np.testing.assert_allclose(hand.center, [100, 160])
    np.testing.assert_allclose(hand.direction, [0, -1])
    assert hand.width == 60
    cam = Webcam(dict(size=(400, 400), H=np.eye(3), plane_z=60, K=np.eye(3), dist=np.zeros(5), pose=np.eye(4)))
    monkeypatch.setattr(Webcam, "load", lambda: cam)
    assert load_camera(SimpleNamespace(warning=pytest.fail)) is cam
    np.testing.assert_allclose(hand.xy(cam, 60, (200, 200)), [200, 320])
    assert hand.xy(None, 60, (200, 200)) is None
    assert hand.xy(cam, None, (200, 200)) is None


@pytest.mark.parametrize("side", ["Left", "Right"])
@pytest.mark.parametrize("mirror", [True, False])
def test_손바닥과_손등(side, mirror):
    p = points()
    if (side == "Left") != mirror:
        p[:, 0] = 200 - p[:, 0]
    assert analyze(p, side, mirrored=mirror).facing
    p[:, 0] = 200 - p[:, 0]
    back = analyze(p, side, mirrored=mirror)
    assert back.opened and not back.facing
    assert Stability().update([back], 0) == (False, "back")


@pytest.mark.parametrize("side, mirror, label", [
    ("Right", False, "Right"), ("Left", False, "Left"),
    ("Right", True, "Left"), ("Left", True, "Right"),
])
@pytest.mark.parametrize("back", [False, True])
def test_웹캠_좌우(monkeypatch, side, mirror, label, back):
    mp = SimpleNamespace(Image=SimpleNamespace, ImageFormat=SimpleNamespace(SRGB=1))
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    p = points()
    if (side == "Left") != back:
        p[:, 0] = 200 - p[:, 0]
    if mirror:
        p[:, 0] = 256 - p[:, 0]
    result = SimpleNamespace(
        hand_landmarks=[[SimpleNamespace(x=x, y=y) for x, y in p / 256]],
        handedness=[[SimpleNamespace(category_name=label)]], hand_world_landmarks=[])
    detector = SimpleNamespace(detect=lambda image: result)
    hands = detect(detector, np.zeros((256, 256, 3), np.uint8), mirrored=mirror)
    assert hands[0].side == side
    assert hands[0].facing == (not back)
    stable = Stability()
    stable.update(hands, 0)
    assert stable.update(hands, 0.7) == ((False, "back") if back else (True, "ready"))


def test_마디마다_굽은_각의_합():
    p = points().astype(float)
    angles = np.radians([-50, 0, 50])
    p[6:9] = p[5] + np.cumsum(20 * np.c_[np.sin(angles), -np.cos(angles)], axis=0)
    assert not analyze(p, "Right").opened
    assert analyze(p, "Right", limit=100).opened
    p[6:9] = p[5] + [[20, 0], [40, 0], [60, 0]]
    assert analyze(p, "Right").opened


def test_가운뎃손가락_직각_굽힘():
    p = points()
    xyz = np.c_[p, np.zeros(21)]
    xyz[12] = xyz[11] + [0, 0, 20]
    assert not analyze(p, "Right", xyz).opened


def test_주먹과_한_손가락_접힘():
    p = points()
    xyz = np.c_[p, np.zeros(21)]
    xyz[8, 2] = 60
    assert not analyze(p, "Right", xyz).opened
    p[8::4, 1] = 145
    fist = analyze(p, "Right")
    assert not fist.opened
    check_reset([fist], "folded")


def check_reset(hands, reason):
    stable = Stability()
    one = [analyze(points(), "Right")]
    assert stable.update(one, 0) == (False, "waiting")
    assert stable.update(one, 0.69) == (False, "waiting")
    assert stable.update(one, 0.7) == (True, "ready")
    assert stable.update(hands, 0.8) == (False, reason)
    assert stable.update(one, 0.9) == (False, "waiting")


def test_사라짐과_두_손():
    check_reset([], "no hand")
    check_reset([analyze(points(x), "Right") for x in (0, 200)], "multiple hands")


def test_조금씩_움직이는_손():
    stable = Stability()
    for now, x, reason in [(0, 0, "waiting"), (0.4, 5, "waiting"), (0.7, 9, "ready"),
                           (0.8, 10, "ready"), (0.9, 15, "moving"), (1, 15, "waiting"),
                           (1.8, 15, "waiting"), (2.2, 15, "waiting"), (2.6, 15, "ready")]:
        assert stable.update([analyze(points(x), "Right")], now) == (reason == "ready", reason)


def test_안정_시간_경계():
    stable = Stability()
    for now, x, reason in [(0.1, 0, "waiting"), (0.5, 5, "waiting"), (0.8, 10, "moving"),
                           (2.7, 10, "waiting"), (3.4, 10, "ready")]:
        assert stable.update([analyze(points(x), "Right")], now) == (reason == "ready", reason)


@pytest.mark.parametrize("data", [
    "{", "{}", '{"size":[400,400],"H":[[1,0,0],[0,1,0],[0,0,1]],"plane_z":60}',
    json.dumps(dict(size=[400, 400], H=np.eye(3).tolist(), plane_z=0, K=np.eye(3).tolist(),
                    dist=[0] * 5, pose=np.zeros((4, 4)).tolist())),
])
def test_웹캠_보정_실패(monkeypatch, data):
    monkeypatch.setattr("builtins.open", mock_open(read_data=data))
    warnings = []
    camera = load_camera(SimpleNamespace(warning=warnings.append))
    assert camera is None and len(warnings) == 1
    assert analyze(points(), "Right").xy(camera, 60, (400, 400)) is None


@pytest.mark.parametrize("right", [True, False])
def test_손_좌표축은_손바닥에서_나온다(right):
    # 손끝이 위, 손바닥이 카메라를 본다. 오른손이면 새끼가 화면 왼쪽이다.
    p = np.zeros((21, 3))
    side = 1 if right else -1
    for i, x in zip([5, 9, 13, 17], [30, 10, -10, -30]):
        p[i] = side * x, -80, 0
    axes = palm_axes(p, right)
    np.testing.assert_allclose(axes, np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]).T, atol=1e-9)
    assert np.isclose(np.linalg.det(axes), 1)
