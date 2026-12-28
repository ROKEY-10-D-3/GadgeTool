"""RealSense 컬러·정렬 깊이를 받아 파지점 미리보기를 계속 그려 내보낸다.

로봇과 그리퍼는 움직이지 않는다.

  구독  color_topic, depth_topic(컬러에 맞춘 깊이), info_topic
  발행  ~/image                미리보기 그림 (rqt_image_view로 보기)
  서비스 ~/capture (Trigger)   지금 장면을 save_dir에 저장
  선택  yolo_model(공구 이름 고르기), sam_model(윤곽 다시 얻기) 가중치 경로
"""
from datetime import datetime
from pathlib import Path

import cv2
from cv_bridge import CvBridge
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger

from gt_vision.grasp_preview import (analyze, draw, load_sam, load_yolo, save_capture,
                                     summary)


class GraspPreviewNode(Node):

    def __init__(self):
        super().__init__('grasp_preview')
        p = self.declare_parameter
        color_topic = p('color_topic', '/camera/color/image_raw').value
        depth_topic = p('depth_topic', '/camera/aligned_depth_to_color/image_raw').value
        info_topic = p('info_topic', '/camera/color/camera_info').value
        self.save_dir = Path(p('save_dir', str(Path.home() / 'gadgetool_captures')).value)
        self.label = p('label', 'hammer').value
        yolo_path = p('yolo_model', '').value
        sam_path = p('sam_model', '').value
        rate = p('rate', 2.0).value

        self.bridge = CvBridge()
        self.latest = None  # (color, depth_mm, camera)
        self.last_summary = ''
        self.last_image = None
        self.detect = None
        if yolo_path:
            self.detect = load_yolo(yolo_path)
            self.get_logger().info(f'YOLO 사용: {yolo_path}, 고를 공구: {self.label}')
        self.segment = None
        if sam_path:
            self.segment = load_sam(sam_path)
            self.get_logger().info(f'SAM 윤곽 사용: {sam_path}')

        subs = [message_filters.Subscriber(self, Image, color_topic,
                                           qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, Image, depth_topic,
                                           qos_profile=qos_profile_sensor_data),
                message_filters.Subscriber(self, CameraInfo, info_topic,
                                           qos_profile=qos_profile_sensor_data)]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, 10, 0.05)
        self.sync.registerCallback(self.on_frames)
        self.pub = self.create_publisher(Image, '~/image', 1)
        self.create_service(Trigger, '~/capture', self.on_capture)
        self.create_timer(1.0 / rate, self.on_timer)
        self.create_timer(5.0, self.check_input)
        self.get_logger().info(f'카메라 기다리는 중: {color_topic}, {depth_topic}')

    def on_frames(self, color_msg, depth_msg, info_msg):
        color = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        if depth_msg.encoding == '32FC1':  # m 단위로 오는 경우
            depth = np.nan_to_num(depth * 1000.0).astype(np.uint16)
        if depth.shape[:2] != color.shape[:2]:
            self.get_logger().error('깊이와 컬러 크기가 다름. align_depth.enable:=true 인지 확인',
                                    throttle_duration_sec=5.0)
            return
        k = info_msg.k
        self.latest = (color, depth, dict(fx=k[0], fy=k[4], cx=k[2], cy=k[5]), color_msg.header)

    def on_timer(self):
        if self.latest is None:
            return
        color, depth_mm, camera, header = self.latest
        detections = self.detect(color) if self.detect else ()
        preview = analyze(depth_mm.astype(float) / 1000.0, **camera,
                          detections=detections, label=self.label,
                          color=color, segmenter=self.segment)
        image = draw(color, preview, **camera)
        msg = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        msg.header = header
        self.pub.publish(msg)
        self.last_image = image
        text = summary(preview)
        if text != self.last_summary:  # 바뀔 때만 남긴다
            self.get_logger().info(text)
            self.last_summary = text

    def on_capture(self, request, response):
        if self.latest is None:
            response.success, response.message = False, '아직 카메라 영상이 없음'
            return response
        color, depth_mm, camera, _ = self.latest
        folder = self.save_dir / datetime.now().strftime('%Y%m%d_%H%M%S')
        save_capture(folder, color, depth_mm, **camera)
        if self.last_image is not None:
            cv2.imwrite(str(folder / 'preview.png'), self.last_image)
        response.success, response.message = True, str(folder)
        self.get_logger().info(f'저장: {folder}')
        return response

    def check_input(self):
        if self.latest is None:
            self.get_logger().warn('컬러·깊이·카메라 정보가 함께 들어오지 않음. 토픽 이름을 확인',
                                   throttle_duration_sec=15.0)


def main(args=None):
    rclpy.init(args=args)
    node = GraspPreviewNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
