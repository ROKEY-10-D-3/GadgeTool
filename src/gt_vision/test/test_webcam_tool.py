"""가상의 웹캠으로 본 막대의 좌표와 기울기를 되찾는다. 웹캠 자리는 2026-12-28에 실제로 맞춘 것과 비슷하다."""
import cv2
import numpy as np
import pytest

from gt_vision.coordinate_transform import Webcam, plane
from gt_vision.tool_outline import lying, tilt, turn_to_side

EYE, K = np.array([1434.0, -10, 485]), np.array([[1450.0, 0, 642], [0, 1446, 352], [0, 0, 1]])


@pytest.fixture(scope="module")
def cam():
    z = np.array([420.0, 0, 0]) - EYE
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([x, np.cross(z, x), z])
    pose[:3, 3] = -pose[:3, :3] @ EYE
    return Webcam(dict(size=[1280, 720], H=plane(K, pose, 12.0).tolist(), plane_z=12.0, K=K.tolist(), dist=[0.0] * 4, pose=pose.tolist(),
                       board=[[764, -313], [100, -313], [100, 294], [764, 294]]))


def outline(cam, at, heading, up=0.0, size=(200, 24, 12)):
    """가운데가 at이고 heading 쪽 끝이 up도 올라간 막대의 윤곽"""
    a, b = np.radians([heading, up])
    x = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    y = np.array([-np.sin(a), np.cos(a), 0])
    P = np.array([[i, j, k] for i in (-.5, .5) for j in (-.5, .5) for k in (-.5, .5)]) * size @ np.stack([x, y, np.cross(x, y)]) + at
    hull = cv2.convexHull(cv2.projectPoints(P, cv2.Rodrigues(cam.pose[:3, :3])[0], cam.pose[:3, 3], K, None)[0].astype(np.float32))
    img = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(img, [np.int32(np.round(hull))], 1)
    return cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0][:, 0]


@pytest.mark.parametrize("x, y, heading", [(300, 100, 0), (400, -150, 90), (600, 150, 45), (650, -200, 130)])
def test_누운_공구의_자리와_방향(cam, x, y, heading):
    p = lying(outline(cam, (x, y, 18), heading), cam, 12)
    assert np.hypot(p.x - x, p.y - y) < 12 and abs((p.heading - heading + 90) % 180 - 90) < 5 and -15 < p.length - 200 < 12 / np.tan(np.radians(20)) + 5     # 두께만큼 길어 보인다


@pytest.mark.parametrize("y", [-150, 0, 150])
@pytest.mark.parametrize("up", [-25, -5, 0, 5, 25])
def test_든_공구의_기울기(cam, y, up):
    t = tilt(outline(cam, (400, y, 80), 90, up), cam, 400, y, 90)
    assert abs(t.degrees - up) < 1.5 and abs(t.length - 200) < 15


def test_비스듬히_들어도_실제_기울기가_나옴(cam):
    for heading in (60, 120):
        assert abs(tilt(outline(cam, (400, 0, 80), heading, 10), cam, 400, 0, heading).degrees - 10) < 4


def test_앞뒤로_든_공구는_재지_않음(cam):
    assert tilt(outline(cam, (400, 0, 80), 0, 10), cam, 400, 0, 0) is None


def test_옆모습이_보이게_돌릴_각(cam):
    assert abs(turn_to_side(90, 400, 0, cam)) < 2            # 이미 가로면 돌리지 않는다
    assert abs(abs(turn_to_side(0, 400, 0, cam)) - 90) < 2
    assert abs(turn_to_side(60, 400, 0, cam) - 30) < 2 and abs(turn_to_side(120, 400, 0, cam) + 30) < 2
