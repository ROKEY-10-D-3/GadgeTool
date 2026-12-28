"""미리보기 계산·그리기·저장 시험. 합성 깊이를 쓰고, 실제 카메라와 YOLO는 쓰지 않는다."""
import numpy as np
import pytest
from test_tabletop import CAMERA, HAMMER, render, SCREWDRIVER, WRENCH

from gt_vision.grasp_preview import analyze, Detection, draw, load_capture, save_capture


def color_of(depth):
    return np.dstack([np.where(depth < 0.495, 60, 200).astype(np.uint8)] * 3)


def test_hammer_preview():
    depth, truths = render([(HAMMER, 30, (0, 0))], noise=0.001)
    preview = analyze(depth, **CAMERA)
    assert preview.ok
    assert (preview.target.mask & truths[0]).sum() / truths[0].sum() > 0.9
    assert np.degrees(preview.view_tilt) < 1

    image = draw(color_of(depth), preview, **CAMERA)
    assert image.shape == (480, 640, 3)
    assert (image != color_of(depth)).any()
    u = int(round(CAMERA['fx'] * preview.grasp.position[0] / preview.grasp.position[2]
                  + CAMERA['cx']))
    v = int(round(CAMERA['fy'] * preview.grasp.position[1] / preview.grasp.position[2]
                  + CAMERA['cy']))
    assert tuple(image[v, u]) == (0, 0, 255)  # 파지점은 빨간 점


def test_detection_picks_the_named_tool():
    """YOLO 상자가 있으면 가장 넓은 물체 대신 그 이름의 물체를 고른다."""
    tools = [(HAMMER, 0, (0, -0.09)), (WRENCH, 10, (0, 0.03)), (SCREWDRIVER, -5, (0, 0.11))]
    depth, truths = render(tools, noise=0.001)
    assert analyze(depth, **CAMERA).target.mask[truths[0]].mean() > 0.9  # 기본은 망치(가장 넓음)

    v, u = np.nonzero(truths[2])
    box = Detection('screwdriver', 0.9, (u.min(), v.min(), u.max(), v.max()))
    other = Detection('hammer', 0.95, (0, 0, 10, 10))
    preview = analyze(depth, **CAMERA, detections=[box, other], label='screwdriver')
    assert preview.detection == box
    assert preview.target.mask[truths[2]].mean() > 0.9


def test_reports_when_tool_is_cut():
    depth, _ = render([(HAMMER, 0, (0.2, 0))])
    preview = analyze(depth, **CAMERA)
    assert not preview.ok
    assert '잘린' in preview.error
    draw(color_of(depth), preview, **CAMERA)  # 그리기는 실패하지 않는다


def test_reports_tilted_view():
    depth, _ = render([(HAMMER, 0, (0, 0))], tilt=20, distance=0.45)
    preview = analyze(depth, **CAMERA)
    assert np.degrees(preview.view_tilt) == pytest.approx(20, abs=1)


def test_capture_round_trip(tmp_path):
    depth, _ = render([(HAMMER, 0, (0, 0))], noise=0.001)
    depth_mm = np.round(depth * 1000).astype(np.uint16)
    save_capture(tmp_path / 'one', color_of(depth), depth_mm, **CAMERA)
    color, loaded, camera = load_capture(tmp_path / 'one')
    assert camera == CAMERA
    assert loaded == pytest.approx(depth_mm / 1000.0)
    assert analyze(loaded, **camera).ok


class FakeSegmenter:
    """상자를 받으면 미리 정한 윤곽을 돌려주는 가짜 SAM."""

    def __init__(self, mask):
        self.mask = mask
        self.boxes = []

    def __call__(self, color, boxes):
        self.boxes.extend(boxes)
        return [self.mask for _ in boxes]


def test_sam_outline_replaces_depth_outline():
    depth, truths = render([(HAMMER, 30, (0, 0))], noise=0.001)
    sam = FakeSegmenter(truths[0])
    preview = analyze(depth, **CAMERA, color=color_of(depth), segmenter=sam)
    assert preview.ok and preview.outline == 'sam'
    assert preview.agreement > 0.9
    assert preview.target.mask is truths[0]
    (u0, v0, u1, v1), = sam.boxes  # 깊이 덩어리보다 조금 넓은 상자 하나를 줬다
    v, u = np.nonzero(truths[0])
    assert u0 < u.min() and v0 < v.min() and u1 > u.max() and v1 > v.max()


def test_keeps_depth_outline_when_sam_disagrees():
    depth, _ = render([(HAMMER, 30, (0, 0))], noise=0.001)
    wrong = np.zeros((480, 640), bool)
    wrong[10:40, 10:40] = True
    preview = analyze(depth, **CAMERA, color=color_of(depth), segmenter=FakeSegmenter(wrong))
    assert preview.ok and preview.outline == 'depth-sam-disagreed'
    assert preview.agreement < 0.1
    assert not preview.target.mask[10:40, 10:40].any()
    draw(color_of(depth), preview, **CAMERA)


def test_thin_tool_from_detection_box():
    """깊이로 안 보이는 3 mm 공구는 YOLO 상자 + SAM 윤곽으로만 찾는다."""
    flat = [(-0.10, 0.10, -0.01, 0.01, 0.003)]
    depth, truths = render([(flat, 20, (0, 0))], noise=0.001)
    assert not analyze(depth, **CAMERA).ok
    v, u = np.nonzero(truths[0])
    box = Detection('wrench', 0.8, (u.min(), v.min(), u.max(), v.max()))
    preview = analyze(depth, **CAMERA, detections=[box], label='wrench',
                      color=color_of(depth), segmenter=FakeSegmenter(truths[0]))
    assert preview.ok and preview.outline == 'sam-yolo-box'
    assert preview.grasp.length == pytest.approx(0.2, abs=0.005)
    assert preview.target.height < 0.006
