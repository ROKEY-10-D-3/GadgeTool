"""화면에 인식한 공구를 보낸다. yolo-detection 안에서 실행한다(docs/tool_model.md)."""
import json
import os
import threading
import time
from collections import deque

THREADS = 1
if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(THREADS)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gt_vision import ruler_detect as rd  # noqa: E402
from gt_vision.grasp_view import MODEL, Table  # noqa: E402

TOOLS = {"hammer", "cutter", "ruler", "screwdriver", "monkey_wrench", "wrench", "file", "square", "saw", "pliers"}
CORNERS = 60
# 컨테이너에 scipy가 없어 gt_control.common.auto_calib의 계산을 쓰지 못한다. 값이 같은지는 시험에서 비교한다.
TCP_LENGTH = 208.4
LINKS = [((0, 0, 134.5), (0, 0, 0)), ((0, 6.2, 0), (0, -90, -90)), ((411, 0, 0), (0, 0, 90)),
         ((0, -368, 0), (90, 0, 0)), ((0, 0, 0), (-90, 0, 0)), ((0, -121, 0), (90, 0, 0))]


def turn(axis, degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    out, (i, j) = np.eye(3), ((1, 2), (2, 0), (0, 1))[axis]
    out[i, i] = out[j, j] = c
    out[j, i], out[i, j] = s, -s
    return out


def flange(q):
    """관절각(도)에서 플랜지의 4x4(mm). gt_control.common.auto_calib.forward(q)[-1]과 같다."""
    T = np.eye(4)
    for (xyz, (x, y, z)), a in zip(LINKS, q):
        L = np.eye(4)
        L[:3, :3], L[:3, 3] = turn(2, z) @ turn(1, y) @ turn(0, x) @ turn(2, a), xyz
        T = T @ L
    return T


def seconds(m):
    return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9


def calibration(log):
    try:
        from gt_bringup.cloud_share import joints_at
        from gt_control.common import settings

        X = np.load(settings.path(settings.load()["calibration"]))
        if X.shape != (4, 4) or not np.isfinite(X).all() or not np.allclose(X[3], [0, 0, 0, 1]):
            raise ValueError("카메라 보정 행렬이 잘못됐습니다")
        off = np.eye(4)
        off[2, 3] = TCP_LENGTH
    except Exception as why:
        log.warning(f"공구 위치(xyz)를 빼고 보냅니다: {why}")
        return None

    def pose(history, t):
        q = joints_at([(s, q) for s, q in history if abs(s - t) <= 0.2], t)
        if q is not None and np.isfinite(q).all():
            return flange(q) @ off @ X
    return pose


def camera(color, depths, info, history, pose):
    """컬러를 찍은 때의 깊이(mm), 내부 보정값, 로봇에서 본 카메라 위치"""
    if pose is None or info is None or not depths:
        return None
    t = seconds(color)
    d = min(depths, key=lambda m: abs(seconds(m) - t))
    if abs(seconds(d) - t) > 0.2 or d.encoding not in ("16UC1", "mono16"):
        return None
    if any((m.width, m.height) != (color.width, color.height) for m in (d, info)):
        return None
    K = np.array(info.k).reshape(3, 3)
    T = pose(history, t)
    if T is None or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        return None
    depth = np.ndarray((d.height, d.width), ">u2" if d.is_bigendian else "<u2", d.data, strides=(d.step, 2))
    return depth, K, T


def message(stamp, result, warn, view=None):
    """YOLO 결과 한 장을 tools_seen에 넣을 JSON으로 바꾼다."""
    tools = []
    masks = result.masks.xy if result.masks is not None else None
    boxes = result.boxes
    for i, (cls, conf, box) in enumerate(zip(boxes.cls, boxes.conf, boxes.xyxy)):
        name = result.names[int(cls)]
        if name not in TOOLS:
            warn(name)
            continue
        item = dict(name=name, conf=float(conf), box=box.tolist())
        tools.append(item)
        if masks is None or len(masks[i]) < 3:
            continue
        points = np.rint(masks[i]).astype(np.int32)
        step = (len(points) + CORNERS - 1) // CORNERS
        item["outline"] = points[::step].tolist()
        if view is not None:
            depth, K, T = view
            mask = cv2.fillPoly(np.zeros(depth.shape, np.uint8), [points], 1)
            cloud = Table.points(mask, depth, K)
            if len(cloud) >= 3:
                item["xyz"] = (T[:3, :3] @ np.median(cloud, axis=0) + T[:3, 3]).tolist()
    return json.dumps(dict(stamp=stamp, size=result.orig_shape[::-1], tools=tools), allow_nan=False)


class Frames:
    def __init__(self, log):
        self.log, self.unknown = log, set()
        self.color = self.info = self.used = None
        self.depths, self.history = deque(maxlen=8), deque(maxlen=200)

    def warn(self, name):
        if name not in self.unknown:
            self.unknown.add(name)
            self.log.warning(f"모르는 공구라 보내지 않습니다: {name}")

    def joints(self, m):
        try:
            order = [m.name.index(f"joint_{k}") for k in range(1, 7)]
            q = np.degrees(np.array(m.position)[order])
        except (ValueError, IndexError):
            return
        self.history.append((seconds(m), q))

    def read(self, model, pose, listeners):
        c, self.color = self.color, None
        if c is None or seconds(c) == self.used or not listeners:
            return None
        self.used = seconds(c)
        if c.encoding not in ("rgb8", "bgr8"):
            self.log.warning(f"읽을 수 없는 컬러 영상입니다: {c.encoding}", once=True)
            return None
        image = np.ndarray((c.height, c.width, 3), np.uint8, c.data, strides=(c.step, 3, 1))
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if c.encoding == "rgb8" else image.copy()
        depths = list(self.depths)
        result = model.predict(bgr, imgsz=640, retina_masks=True, verbose=False)[0]
        view = camera(c, depths, self.info, list(self.history), pose)     # 인식하는 동안 찍은 때 뒤의 관절각도 도착한다
        return message(self.used, result, self.warn, view)


def receive(node):
    """인식하는 동안에도 영상과 관절각을 계속 받는다."""
    import rclpy
    from rclpy.executors import ExternalShutdownException
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


def main():
    import rclpy
    import torch
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image, JointState
    from std_msgs.msg import String
    from ultralytics import YOLO

    cv2.setNumThreads(THREADS)
    model = YOLO(os.path.join(rd.MODEL_DIR, MODEL))
    model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, verbose=False)     # 처음 부를 때 스레드 수를 되돌려 놓는다
    torch.set_num_threads(THREADS)
    rclpy.init()
    node = rclpy.create_node("tools_pub")
    frames = Frames(node.get_logger())
    pose = calibration(node.get_logger())
    newest = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE)
    pub = node.create_publisher(String, "tools_seen", newest)
    node.create_subscription(Image, rd.COLOR_TOPIC, lambda m: setattr(frames, "color", m), newest)
    if pose is not None:
        node.create_subscription(Image, rd.DEPTH_TOPIC, lambda m: frames.depths.append(m), newest)
        node.create_subscription(CameraInfo, rd.INFO_TOPIC, lambda m: setattr(frames, "info", m), newest)
        node.create_subscription(JointState, "/dsr01/joint_states", frames.joints, 50)

    def send():
        text = frames.read(model, pose, pub.get_subscription_count())
        if text is not None:
            pub.publish(String(data=text))

    hz = node.declare_parameter("hz", 2.5).value
    if not np.isfinite(hz) or hz <= 0:
        raise ValueError("hz는 0보다 큰 수여야 합니다")
    threading.Thread(target=receive, args=(node,), daemon=True).start()
    try:
        while rclpy.ok():
            begun = time.monotonic()
            send()
            time.sleep(max(0.01, 1 / hz - (time.monotonic() - begun)))
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
