"""공구를 찾도록 책상과 걸이판을 한 장씩 찍는다. 그리퍼는 움직이지 않는다.

  ros2 run gt_control overview check
  ros2 run gt_control overview run --area rack
"""
import argparse
import os
import select
import signal
import sys
import time

import cv2
import numpy as np
from ament_index_python.packages import get_package_share_path
from rclpy.logging import get_logger

from gt_control.common import settings
from gt_control.rack import hang
from gt_control.rack.hook_find import SCENE
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.scene_scan import Scan
from gt_control.common.space import AROUND, NEAR, between
from gt_control.pick.tool_pick import look_pose
from gt_control.common.tool_shoot import HOME, HOME_WRIST, Web

log = get_logger("overview")
# 2행과 11행의 3~19열과 그 아래 200mm가 다 보이는 관절각. 후크를 그 안에서 옮겨도 바꾸지 않아도 된다. 2026-12-31에 후보에서 다시 골랐다.
# 화면 가장자리까지 100픽셀, 관절 한계까지 32.3도, 걸이판까지 300mm. 전의 자세는 2행 18-19열이 화면에 다 안 들어왔다
RACK = np.array([46.1, 7.1, 94.9, -66.2, 102.7, -66.9])
if HOME_WRIST < 0:            # 새 홈: 손의 자리와 방향은 같고 손목만 뒤집는다. 사진도 같다
    RACK = np.array([*RACK[:3], RACK[3] + 180, -RACK[4], RACK[5] + 180])
AREAS = ("desk", "rack", "all", "home")      # home은 찍지 않고 홈포즈로만 간다


def check_hooks(C, K, shape):
    """후크 자리부터 판을 따라 아래 200mm까지 화면 가장자리에서 25픽셀 안쪽에 있어야 한다. 후크 수는 정해져 있지 않다."""
    scene = SCENE if SCENE.is_dir() else get_package_share_path("gt_control") / "scene"
    rack, _ = hang.load(scene)
    if not rack.hooks:
        raise Stop("걸이판 맵에 후크가 없습니다.")
    h, w = shape[:2]
    for name, p, _ in rack.hooks:
        points = (np.array([p, p - rack.u * 200]) - C[:3, 3]) @ C[:3, :3]
        if not (points[:, 2] > NEAR).all():
            raise Stop(f"{name} 후크나 그 아래가 카메라 깊이 범위를 벗어납니다.")
        uv = (points @ K.T)[:, :2] / points[:, 2:]
        if not ((uv > 25) & (uv < [w - 25, h - 25])).all():
            raise Stop(f"{name} 후크나 그 아래가 화면에 다 들어오지 않습니다.")


def upright(image):
    """공구를 알아볼 때만 걸이판 사진을 바로 세운다."""
    return cv2.rotate(image, cv2.ROTATE_180)


def original_pixel(x, y, shape):
    """바로 세운 사진의 (x, y)를 원본과 깊이 영상의 자리로 돌린다."""
    h, w = shape[:2]
    return w - 1 - x, h - 1 - y


class Overview(Scan):
    plan_text = ""

    def discard(self):
        while select.select([sys.stdin], [], [], 0)[0]:       # 이동 중에 미리 누른 Enter는 버린다
            line = sys.stdin.readline()
            if not line:
                raise Stop("터미널 입력이 끊겼습니다.")
            if self.plan_text and line.strip().lower() in ("q", "ㅂ"):
                raise Stop("터미널에서 정지를 요청했습니다.")

    def watch(self, start, left, limit, note):
        def go():
            if self.plan_text:
                self.discard()   # 깊이 영상을 기다리는 동안 들어온 q
            start()
        return super().watch(go, left, limit, note)

    def ask(self, text, note):
        self.discard()
        log.info(text)
        while True:
            self.show(note)
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line.endswith("\n"):
                    raise Stop("터미널 입력이 끊겼습니다.")
                return line.strip().lower()

    def check(self, area="all"):
        """첫 화면으로 홈포즈에서 각 자리를 거쳐 돌아올 길을 확인한다."""
        if area not in AREAS:
            raise Stop(f"모르는 구역입니다: {area}")
        self.check_empty()
        self.go_home()
        self.max_tilt = 85 if area == "home" else 45      # 걸이판 앞에서 멈췄을 때도 확인한 길로 돌아온다
        back = self.begin([])
        goals = []
        if area in ("desk", "all"):
            goals.append(("책상", look_pose()))
        if area in ("rack", "all"):
            q = RACK
            check_hooks(self.camera(q), self.K, self.shots[0][0].shape)
            goals.append(("걸이판", q))
        steps = []
        if np.abs(back[0] - back[-1]).max() > 0.05:
            steps.append(("홈포즈", back))
        here = HOME
        for name, goal in [*goals, ("홈포즈", HOME)] if goals else []:
            path = between(here, goal)
            if not self.space.clear(path):
                raise Stop(f"{name}까지의 길이 비어 있는지 확인할 수 없습니다.")
            steps.append((name, path))
            here = goal
        log.info("첫 화면으로 확인한 길: " + " → ".join(name for name, _ in steps))
        return steps

    def run(self, area="all"):
        steps = self.check(area)
        self.shots = []                       # 첫 화면은 길을 확인할 때만 쓴다
        log.info(f"로봇 둘레 {AROUND / 10:.0f}cm 안에 사람, 케이블, 물건이 없는지 보세요.")
        plan = self.plan_text or " → ".join(name for name, _ in steps) + " 순서로 쉬지 않고 움직입니다."
        if self.ask(f"  {plan} 시작하려면 Enter (끝내기 q): ", "터미널을 보세요"):
            return
        for i, (name, path) in enumerate(steps):
            if self.shots and not self.space.clear(path):
                raise Stop(f"새로 찍은 화면에서 {name}까지의 길이 막혔습니다.")
            if i == 0:
                self.folder = os.path.join(settings.DATA_DIR, time.strftime("overview_%m%d_%H%M%S"))
                os.makedirs(self.folder)
                self.robot.set_mode(1)
            if self.plan_text:
                self.discard()
            self.travel(path, f"이동: {name}")
            if name == "홈포즈":
                continue
            bgr, dep, q = self.look(f"촬영: {name}")
            C = self.camera(q)
            if name == "걸이판":
                check_hooks(C, self.K, bgr.shape)
            self.space.add(dep, self.K, C, q)
            self.shots.append((bgr, dep, q))
            self.save(self.folder)
            log.info(f"{name} 사진을 저장했습니다: {self.folder}")
        return self.folder


def main():
    parser = argparse.ArgumentParser(prog="overview", description=__doc__)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("--area", choices=AREAS, default="all")
    parser.add_argument("--web", action="store_true")
    a = parser.parse_args()
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    s = Overview(settings.load())
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            s.web = Web(s.ros.node)
        getattr(s, a.what)(a.area)
    finally:
        s.close()


def cli():
    start(main)


if __name__ == "__main__":
    cli()
