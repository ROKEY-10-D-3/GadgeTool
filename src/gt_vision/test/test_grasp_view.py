import cv2
import numpy as np
import pytest

from gt_vision.grasp_view import FARTHEST, NEAREST, Tool

K = np.array([[900, 0, 640], [0, 900, 360], [0, 0, 1.0]])
# 길이 190, 손잡이 폭 22, 머리 30 x 75인 망치
HAMMER = np.array([[-95, -11], [65, -11], [65, -37], [95, -37], [95, 38], [65, 38], [65, 11], [-95, 11]], float)


def scene(tilt=0.0, block=None, cut=None):
    """600mm 앞에 놓인 망치. tilt는 카메라가 기운 각도, block은 옆에 둔 물건, cut보다 오른쪽은 가린다."""
    a = np.radians(tilt)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    def px(shape, high):
        P = np.c_[shape, np.full(len(shape), -high)] @ R.T + [0, 0, 600]
        uv = P @ K.T
        return np.round(uv[:, :2] / uv[:, 2:]).astype(np.int32)
    v, u = np.mgrid[:720, :1280]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(u.shape)], -1)
    table = 600 * R[2, 2] / (rays @ R[:, 2])
    mask = np.zeros((720, 1280), np.uint8)
    cv2.fillPoly(mask, [px(HAMMER, 9)], 1)
    if cut is not None:
        mask[:, cut:] = 0
    depth = np.where(mask > 0, table - 18, table)
    others = mask.copy()
    if block is not None:
        spot = np.zeros_like(mask)
        cv2.fillPoly(spot, [px(np.array(block, float), 0)], 1)
        depth = np.where((spot > 0) & (mask == 0), table - 30, depth)
    return mask, others, depth.astype(np.uint16)


def tool(ratio=None, **kw):
    mask, others, depth = scene(**kw)
    return Tool("hammer", 0.9, mask, others, depth, K, ratio)


@pytest.mark.parametrize('tilt', [0, 10, -20])
def test_카메라가_기울어도_실제_길이가_나옴(tilt):
    t = tool(tilt=tilt)
    assert t.why == "" and t.grasp.head
    assert abs(t.grasp.length - 190) < 5 and abs(t.grasp.width - 22) < 2 and abs(t.table.height - 18) < 3


def test_화면에_그리는_점이_잡을_곳과_같음():
    t = tool(ratio=0.5)
    assert np.abs(t.table.to_pixels(t.grasp.point)[0] - [640, 360]).max() <= 4


def test_손가락_자리에_물건이_있으면_잡지_않음():
    assert "자리" in tool(ratio=0.5, block=[[-15, 20], [15, 20], [15, 45], [-15, 45]]).why
    assert tool(ratio=0.5, block=[[-90, 60], [-60, 60], [-60, 90], [-90, 90]]).why == ""


def test_가려져서_짧게_보이면_잡지_않음():
    assert "가려" in tool(cut=720).why


def test_화면_밖으로_나가면_잡지_않음():
    mask, others, depth = scene()
    move = lambda a, fill: np.hstack([a[:, 520:], np.full((720, 520), fill, a.dtype)])
    t = Tool("hammer", 0.9, move(mask, 0), move(others, 0), move(depth, 600), K, None)
    assert "화면 밖" in t.why


def test_머리만_가려져도_잡지_않음():
    mask, others, depth = scene()
    mask[:, 725:] = 0
    mask[380:, :] = 0
    assert Tool("hammer", 0.9, mask, others, depth, K, 0.5).grasp is None


@pytest.mark.parametrize('away', [NEAREST - 60, FARTHEST + 100])
def test_깊이를_믿을_수_없는_거리는_거절(away):
    mask, others, depth = scene()
    far = (depth.astype(int) + away - 600).astype(np.uint16)
    assert "믿을 수 없는 거리" in Tool("hammer", 0.9, mask, others, far, K, None).why


def test_깊이_없이도_책상_거리를_알면_같은_결과():
    mask, others, depth = scene()
    a = Tool("hammer", 0.9, mask, others, depth, K, None)
    b = Tool("hammer", 0.9, mask, others, None, K, None, flat=600)
    assert b.why == "" and abs(a.grasp.length - b.grasp.length) < 3 and abs(a.grasp.width - b.grasp.width) < 1
    assert np.abs(a.table.to_pixels(a.grasp.point) - b.table.to_pixels(b.grasp.point)).max() <= 3
