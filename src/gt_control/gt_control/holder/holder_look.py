"""걸이판 옆 꽂이의 입구를 가까이서 여러 방향으로 찍는다. 자리는 holders.json에서 읽는다. 길이는 mm.

  python3 -m gt_control.holder.holder_look check     갈 수 있는 자세만 보여 준다. 로봇은 움직이지 않는다
  python3 -m gt_control.holder.holder_look run       찍는다. 로봇이 움직인다
  --holders 파일                               다른 곳의 holders.json을 쓴다

이동, 감시, 저장은 scene_scan과 같다. 거기에 더해 가는 길 내내 손과 팔이 걸이판과 후크에서 RACK_ROOM보다 떨어지는지 본다.
"""
import json
import os
import signal
import sys

import numpy as np
from rclpy.logging import get_logger

from gt_control.common import scene_scan as ss, settings
from gt_control.rack import hang
from gt_control.common.auto_calib import forward
from gt_control.rack.hang_run import scene_dir
from gt_control.ruler.ruler_hover import start
from gt_control.common.tool_shoot import HOME, TCP_LENGTH, Web

log = get_logger("holder_look")

RACK_ROOM = 60.0              # 가는 길 내내 걸이판, 후크와 이만큼 떨어진다
POSE_ROOM = 120.0             # 멈춰서 찍는 자리는 더 떨어진다
WIDE = 100.0                  # 손가락을 다 벌린 폭으로 보고 거리를 잰다
STEPS = (22,)                 # 꽂이 위가 비었는지 먼저 보는 scene_scan 자세. 실제 스캔으로 골랐다. 이 한 장이면 아래 방향이 다 열린다
# 입구에서 카메라까지 거리, 수직에서 기울기, 카메라가 있는 쪽(0 = +x, 90 = 로봇 쪽 +y)(도)
ANGLES = [(400, 15, 90), (400, 15, 45), (400, 25, 45), (400, 35, 45), (400, 35, 90), (400, 25, 135), (400, 35, 135)]
ROLLS = range(-105, 106, 15)


def home_camera(X):
    off = np.eye(4)
    off[2, 3] = TCP_LENGTH
    return forward(HOME)[-1] @ off @ X


def camera(X, target, dist, tilt, side, roll):
    """target을 화면 가운데에 두고 보는 카메라 자세"""
    t, a = np.radians([tilt, side])
    back = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
    x = home_camera(X)[:3, 0]
    x = x - back * (x @ back)
    x /= np.linalg.norm(x)
    y, r = np.cross(-back, x), np.radians(roll)
    C = np.eye(4)
    C[:3, :3] = np.array([x * np.cos(r) + y * np.sin(r), y * np.cos(r) - x * np.sin(r), -back]).T
    C[:3, 3] = target + back * dist
    return C


def rack_room(q, rack, sticks):
    return min(hang.gap(q, rack, sticks), *hang.finger_gap(q, WIDE, rack, sticks))


def poses(X, target, rack, sticks, only=None):
    """[(번호, "rack", 관절각)]. 한 방향에 손목을 돌린 각도만 다른 자세가 여럿이고 번호가 같다. Planner.next가 하나를 찍으면 나머지는 뺀다. only: 이 번호들만"""
    home, out = home_camera(X), []
    for i, (dist, tilt, side) in enumerate(ANGLES, 101):
        if only and i not in only:
            continue
        found = 0
        for roll in ROLLS:
            C, q = camera(X, target, dist, tilt, side, roll), None
            for f in np.linspace(0, 1, 8):
                q = ss.solve(ss.mix(home, C, f), X, HOME if q is None else q)
                if q is None:
                    break
            if q is not None and rack_room(q, rack, sticks) > POSE_ROOM:
                out.append((i, "rack", q))
                found += 1
        if not found:
            log.info(f"{i}번 자세는 닿지 않거나 걸이판에 가까워 뺍니다.")
    return out


class Look(ss.Scan):
    area, only = "rack", STEPS
    holders = ""              # holders.json의 자리. 비우면 맵 폴더의 것

    def begin(self, views=ss.VIEWS):
        folder = scene_dir()
        rack = hang.load(folder)[0]
        sticks = hang.rods(rack)
        with open(self.holders or os.path.join(folder, "holders.json")) as f:
            target = np.array(json.load(f)["holders"][0]["rim"], float)
        back = super().begin(views)
        clear = self.space.clear

        def apart(path, seen_only=False):
            return clear(path, seen_only) and all(rack_room(q, rack, sticks) > RACK_ROOM for q in path)
        self.space.clear = apart
        if not apart(back):
            raise ss.Stop("홈포즈로 가는 길이 걸이판에 가깝습니다. 직접교시로 홈포즈 가까이 옮긴 뒤 다시 실행하세요.")
        self.planner.todo += poses(self.X, target, rack, sticks)
        return back


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("check", "run"):
        sys.exit(__doc__)
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    s = Look(settings.load())
    if "--holders" in sys.argv:
        s.holders = os.path.expanduser(sys.argv[sys.argv.index("--holders") + 1])
    try:
        if "--web" in sys.argv or os.getenv("SSH_CONNECTION"):
            s.web = Web(s.ros.node)
        getattr(s, what)()
    finally:
        s.close()


if __name__ == "__main__":
    start(main)
