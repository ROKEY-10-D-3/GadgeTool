"""컬러·깊이 한 장으로 파지점을 정하고 그림 위에 그린다. ROS 없이 동작한다.

물체를 잡지 않고 '어디를 잡을지'만 보여 주는 미리보기용이다.
길이는 m, 좌표는 카메라 기준(x 오른쪽, y 아래, z 앞)이다.
"""
import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from gt_vision.grasp_point import GraspError, find_grasp
from gt_vision.tabletop import TableError, TableObject, segment_tabletop

MAX_VIEW_TILT = np.radians(10)  # find_grasp는 수직 시점을 가정한다. 이보다 기울면 경고
# 실기 전 임시값
MIN_AGREEMENT = 0.6  # SAM 윤곽과 깊이 덩어리의 겹침(IoU)이 이보다 낮으면 깊이 윤곽을 쓴다
BOX_MARGIN = 10  # SAM에 줄 상자를 깊이 덩어리보다 넓히는 픽셀

GREEN, GRAY, RED, BLUE, YELLOW, WHITE = (
    (0, 200, 0), (160, 160, 160), (0, 0, 255), (255, 120, 0), (0, 220, 255), (255, 255, 255))


@dataclass(frozen=True)
class Detection:
    """다른 인식기(YOLO 등)가 준 상자. 물체를 고르는 데만 쓴다."""

    label: str
    score: float
    box: tuple  # 픽셀 (u0, v0, u1, v1)


@dataclass(frozen=True)
class Preview:
    scene: object = None  # TableScene
    target: object = None  # 고른 TableObject
    grasp: object = None  # GraspPoint
    detection: Detection = None
    view_tilt: float = None  # 광축과 작업대 법선 사이 각도, rad
    error: str = ''
    outline: str = 'depth'  # 윤곽을 얻은 방법: depth, sam, sam-yolo-box, depth-sam-disagreed
    agreement: float = None  # SAM 윤곽과 깊이 덩어리의 겹침(IoU)

    @property
    def ok(self):
        return self.grasp is not None


def analyze(depth, fx, fy, cx, cy, detections=(), label=None, color=None, segmenter=None):
    """작업대 위 물체 하나를 골라 첫 파지점을 구한다.

    label이 주어지고 그 이름의 상자가 있으면 상자와 가장 많이 겹치는 물체를,
    아니면 화면에 잘리지 않은 물체 중 가장 넓은 것을 고른다.
    segmenter(color, boxes) -> [mask]가 있으면 깊이 덩어리의 상자로 윤곽을 다시 얻는다.
    깊이로 보이는 물체가 없으면 label 상자로만 윤곽을 얻는다(얇은 공구).
    """
    try:
        scene = segment_tabletop(depth, fx, fy, cx, cy)
    except TableError as e:
        return Preview(error=str(e))
    view_tilt = float(np.arccos(min(1.0, abs(scene.normal[2]))))
    candidates = [o for o in scene.objects if not o.touches_border]
    boxes = sorted((d for d in detections if d.label == label), key=lambda d: -d.score)
    chosen = boxes[0] if label and boxes else None
    use_sam = segmenter is not None and color is not None

    if not candidates:
        if chosen is not None and use_sam:
            mask = segmenter(color, [chosen.box])[0]
            if mask.any():
                target = _object_from_mask(mask, scene, depth, fx, fy, cx, cy)
                return _with_grasp(Preview(scene, target, None, chosen, view_tilt,
                                           outline='sam-yolo-box'), depth, fx, fy, cx, cy)
        reason = '화면에 잘린 물체만 있음' if scene.objects else '작업대 위에 물체가 없음'
        return Preview(scene=scene, view_tilt=view_tilt, error=reason)

    target = candidates[0]
    if chosen is not None:
        u0, v0, u1, v1 = (int(round(c)) for c in chosen.box)
        overlap = [o.mask[max(v0, 0):v1, max(u0, 0):u1].sum() for o in candidates]
        if max(overlap) > 0:
            target = candidates[int(np.argmax(overlap))]
        else:
            chosen = None

    outline, agreement = 'depth', None
    if use_sam:
        u0, v0, u1, v1 = target.bbox
        h, w = depth.shape
        box = (max(u0 - BOX_MARGIN, 0), max(v0 - BOX_MARGIN, 0),
               min(u1 + BOX_MARGIN, w - 1), min(v1 + BOX_MARGIN, h - 1))
        mask = segmenter(color, [box])[0]
        agreement = _iou(mask, target.mask)
        if agreement >= MIN_AGREEMENT:
            target, outline = replace(target, mask=mask), 'sam'
        else:
            outline = 'depth-sam-disagreed'
    return _with_grasp(Preview(scene, target, None, chosen, view_tilt, outline=outline,
                               agreement=agreement), depth, fx, fy, cx, cy)


def _with_grasp(preview, depth, fx, fy, cx, cy):
    try:
        grasp = find_grasp(preview.target.mask, depth, fx, fy, cx, cy)
    except GraspError as e:
        return replace(preview, error=str(e))
    return replace(preview, grasp=grasp)


def _iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def _object_from_mask(mask, scene, depth, fx, fy, cx, cy):
    """깊이로는 안 보였지만 다른 방법으로 윤곽을 얻은 물체."""
    v, u = np.nonzero(mask)
    z = depth[v, u]
    seen = np.isfinite(z) & (z > 0)
    heights = scene.height[v, u][seen]
    points = np.column_stack(((u - cx) / fx * z, (v - cy) / fy * z, z))[seen]
    h, w = mask.shape
    return TableObject(
        mask=mask,
        area=float((z[seen] ** 2).sum() / (fx * fy) * len(z) / max(seen.sum(), 1)),
        height=float(np.percentile(heights, 95)) if len(heights) else 0.0,
        center=points.mean(axis=0) if len(points) else np.full(3, np.nan),
        bbox=(int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1),
        touches_border=bool(u.min() == 0 or v.min() == 0 or u.max() == w - 1 or v.max() == h - 1),
    )


def draw(color, preview, fx, fy, cx, cy):
    """color(BGR) 위에 물체 윤곽, 파지점, 손가락 위치를 그린 새 그림을 돌려준다."""
    image = color.copy()
    lines = []
    scene = preview.scene
    if scene is not None:
        for obj in scene.objects:
            _outline(image, obj.mask, GRAY)
    if preview.target is not None:
        _outline(image, preview.target.mask, GREEN)
        agree = '' if preview.agreement is None else f' (agreement {preview.agreement:.2f})'
        lines.append(f'outline: {preview.outline}{agree}')
    if preview.detection is not None:
        d = preview.detection
        u0, v0, u1, v1 = (int(round(c)) for c in d.box)
        cv2.rectangle(image, (u0, v0), (u1, v1), YELLOW, 1)
        lines.append(f'{d.label} {d.score:.2f}')

    g = preview.grasp
    if g is not None:
        def pixel(point):
            return (int(round(fx * point[0] / point[2] + cx)),
                    int(round(fy * point[1] / point[2] + cy)))

        side = np.array([-g.axis[1], g.axis[0], 0.0])
        start = g.position - g.axis * g.first_grasp  # 두꺼운 쪽 끝
        cv2.arrowedLine(image, pixel(start), pixel(start + g.axis * g.length), BLUE, 2,
                        tipLength=0.05)
        for sign in (1, -1):  # 손가락이 내려올 자리
            finger = g.position + side * sign * g.opening / 2
            cv2.line(image, pixel(finger - g.axis * 0.01), pixel(finger + g.axis * 0.01),
                     YELLOW, 3)
        cv2.circle(image, pixel(g.position), 5, RED, -1)
        x, y, z = g.position * 1000
        lines += [
            f'grasp {g.first_grasp * 1000:.0f} mm from thick end (range {g.s_min * 1000:.0f}'
            f'-{g.s_max * 1000:.0f}) / length {g.length * 1000:.0f} mm',
            f'opening {g.opening * 1000:.0f} mm, height {preview.target.height * 1000:.0f} mm',
            f'camera xyz [{x:.0f}, {y:.0f}, {z:.0f}] mm',
        ]
        if not g.ends_clear:
            lines.append('WARNING: ends look alike, thick end may flip')
    if preview.view_tilt is not None:
        tilt = np.degrees(preview.view_tilt)
        lines.append(f'view tilt {tilt:.1f} deg' + (' (WARNING: not top-down)'
                                                    if preview.view_tilt > MAX_VIEW_TILT else ''))
    if preview.error:
        lines.append(f'NO GRASP: {_ascii(preview.error)}')

    for i, text in enumerate(lines):
        org = (10, 22 + 22 * i)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)
    return image


def save_capture(folder, color, depth_mm, fx, fy, cx, cy):
    """촬영값을 폴더에 저장한다. 깊이는 원본 그대로 mm 단위 uint16로 둔다."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / 'color.png'), color)
    np.save(folder / 'depth_mm.npy', np.asarray(depth_mm, dtype=np.uint16))
    (folder / 'camera.json').write_text(json.dumps(dict(fx=fx, fy=fy, cx=cx, cy=cy)))


def load_capture(folder):
    """save_capture로 저장한 것을 (color, depth(m), camera dict)로 읽는다."""
    folder = Path(folder)
    color = cv2.imread(str(folder / 'color.png'))
    if color is None:
        raise FileNotFoundError(folder / 'color.png')
    depth = np.load(folder / 'depth_mm.npy').astype(float) / 1000.0
    camera = json.loads((folder / 'camera.json').read_text())
    return color, depth, camera


_MESSAGES = {
    '깊이값이 부족함': 'not enough depth',
    '작업대 평면을 찾지 못함': 'no table plane',
    '화면에 잘린 물체만 있음': 'object cut by image border',
    '작업대 위에 물체가 없음': 'no object on table',
    '공구가 화면 밖으로 잘림': 'tool cut by image border',
    '긴 방향을 구분할 수 없음': 'not elongated',
    '그리퍼로 잡을 수 있는 곳이 없음': 'too wide for gripper',
}


def _ascii(message):
    """OpenCV 글꼴은 한글을 못 그리므로 영어로 바꾼다."""
    for korean, english in _MESSAGES.items():
        if message.startswith(korean):
            return english
    return message.encode('ascii', 'replace').decode()


def _outline(image, mask, color):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, 2)


def load_yolo(path):
    """YOLO 상자 인식기를 불러 color → [Detection] 함수로 돌려준다. ultralytics가 필요하다.

    가중치 파일은 공개 저장소에 두지 않고 저장소 밖 경로에서 읽는다.
    """
    from ultralytics import YOLO

    model = YOLO(str(path))

    def detect(color, min_score=0.5):
        result = model(color, verbose=False)[0]
        return [
            Detection(model.names[int(c)], float(s), tuple(b))
            for b, s, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                               result.boxes.cls.tolist())
            if s >= min_score
        ]
    return detect


def load_sam(path):
    """SAM 계열 분할기를 불러 (color, boxes) → [mask] 함수로 돌려준다. ultralytics가 필요하다."""
    from ultralytics import SAM

    model = SAM(str(path))

    def segment(color, boxes):
        result = model(color, bboxes=[[float(c) for c in b] for b in boxes], verbose=False)[0]
        if result.masks is None:
            return [np.zeros(color.shape[:2], bool) for _ in boxes]
        return [m.astype(bool) for m in result.masks.data.cpu().numpy()]
    return segment


def offline_main(argv=None):
    """저장한 촬영값 폴더마다 파지점을 그려 preview.png로 저장한다."""
    import argparse

    parser = argparse.ArgumentParser(description='저장한 촬영값으로 파지점 미리보기 그리기')
    parser.add_argument('folders', nargs='+', help='save_capture로 저장한 폴더')
    parser.add_argument('--yolo', default='', help='YOLO 가중치 경로 (없으면 쓰지 않음)')
    parser.add_argument('--label', default='hammer', help='YOLO로 고를 공구 이름')
    parser.add_argument('--sam', default='', help='SAM 가중치 경로 (없으면 깊이 윤곽만 씀)')
    args = parser.parse_args(argv)
    detect = load_yolo(args.yolo) if args.yolo else None
    segment = load_sam(args.sam) if args.sam else None

    for folder in args.folders:
        color, depth, camera = load_capture(folder)
        detections = detect(color) if detect else ()
        preview = analyze(depth, **camera, detections=detections, label=args.label,
                          color=color, segmenter=segment)
        out = Path(folder) / 'preview.png'
        cv2.imwrite(str(out), draw(color, preview, **camera))
        print(f'{folder}: {summary(preview)} -> {out}')


def summary(preview):
    """로그 한 줄."""
    if not preview.ok:
        return f'파지점 없음 ({preview.error})'
    g = preview.grasp
    x, y, z = g.position * 1000
    return (f'[{preview.outline}] 두꺼운 끝에서 {g.first_grasp * 1000:.0f} mm, 벌림 {g.opening * 1000:.0f} mm, '
            f'카메라 기준 [{x:.0f}, {y:.0f}, {z:.0f}] mm, 시점 기울기 '
            f'{np.degrees(preview.view_tilt):.1f}°')
