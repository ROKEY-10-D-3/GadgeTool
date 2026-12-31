"""걸린 공구를 두세 자리에서 찍고 잰다. check는 계산만, run은 처음 한 번 Enter, 멈춤은 q와 Enter."""
import argparse
import json
import signal
import time
from pathlib import Path

import numpy as np
from rclpy.logging import get_logger

from gt_control.common import grip, posture, settings
from gt_control.rack import hang, hung_look
from gt_control.rack.board_return import step_option
from gt_control.rack.board_take import SPOT, Take, no_window, pose
from gt_control.rack.hang_run import hung_option, read_hung, scene_dir
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.space import NEAR, between
from gt_control.common.tool_shoot import HOME, HOME_WRIST, TCP_LENGTH

log = get_logger("board_look")
K = np.array([[910., 0, 640], [0, 910., 360], [0, 0, 1]])   # 계산만 할 때. run은 카메라에서 읽는다


def correction(m, width, two=False, side=12):
    """two: 후크 두 개에 거는 공구"""
    if not m.ok:
        raise Stop(f"걸린 공구를 재지 못했습니다. {m.why}")
    for name, value, limit, unit in (("오른쪽", m.side, side, "mm"), ("위", m.up, 8, "mm"),
                                     ("기울기", m.roll, 10, "도"), ("등록한 폭과 차이", m.width - width, 3, "mm")):
        if not abs(value) <= limit:
            hint = f" {hung_look.ONE_SIDE}" if two and name == "기울기" else ""
            raise Stop(f"{name} {value:.2f}{unit}, 허용 범위 ±{limit}{unit}를 벗어났습니다.{hint}")
    return m.side, m.up


def turning(stops):
    """차례로 들를 때 도는 각도(도). 이동마다 가장 많이 도는 관절이 시간을 정한다."""
    return float(sum(np.abs(np.subtract(b, a)).max() for a, b in zip(stops, stops[1:])))


class Look(Take):
    pull = False

    def setup(self, name, hooks, scene, hung=(), spot=SPOT, placed=()):
        self.args = name, hooks, scene, hung, spot, placed
        self.grab = None                 # 앞서 고른 자리를 다른 공구나 다시 재기에 쓰지 않는다
        super().setup(*self.args)

    def window(self, T):
        """거는 점부터 잡을 곳 아래 30mm까지, 공구 앞면 양쪽 끝을 본다."""
        r = self.rack
        P = np.array([p + r.r * x + r.n * self.tool["thick"] / 2
                      for p in self.ends for x in (-self.expected / 2, self.expected / 2)])
        camera = (P - T[:3, 3]) @ T[:3, :3]
        uv = camera @ getattr(self, "K", K).T
        uv = uv[:, :2] / uv[:, 2:]
        if not camera[:, 2].min() >= NEAR or not self.inside(uv).all():
            raise Stop(f"화면 밖이거나 너무 가깝습니다(최소 깊이 {camera[:, 2].min():.1f}mm).")
        return np.int32(uv.min(0)), np.int32(uv.max(0))

    def views(self, width):
        r = self.rack
        top = hang.points(self.tool, self.hooks, r)[-1][1]
        self.ends = np.array([top, top - r.u * (self.tool["grip"] + 30)])
        if not hasattr(self, "X"):
            self.X = np.load(settings.path(self.cfg["calibration"]))
            self.length = TCP_LENGTH
        flange = self.X.copy()
        flange[2, 3] += self.length
        best = None                                          # 사진은 어느 쪽으로 서도 잴 수 있으니 가장 덜 도는 자세를 쓴다
        for roll in (0, 180, 90, -90):
            for wrist in (HOME_WRIST, -HOME_WRIST):
                try:
                    qs = []
                    for angle in ((0, -8, 8) if self.tool["way"] == "hole" else (0, -8)):     # 후크에 가린 구멍은 세 방향에서 봐야 다 보인다
                        C = np.eye(4)
                        C[:3, :3] = np.stack([r.r, -r.u, -r.n], 1) @ posture.rot("y", angle) @ posture.rot("z", roll)
                        C[:3, 3] = self.ends.mean(0) - 340 * C[:3, 2]
                        q = pose(C @ np.linalg.inv(flange), wrist)
                        self.window(self.camera(q))
                        self.clear_path([q], [width], self.hung, wrist=wrist)
                        qs.append(q)
                except Stop as e:
                    why = e
                    continue
                for turn, order in self.orders(qs):
                    if best is not None and turn >= best[0]:
                        break
                    stops = [np.array(HOME, float), *order]
                    paths = [between(a, b) for a, b in zip(stops, stops[1:] + stops[:1])]
                    try:
                        for path in paths:
                            self.clear_path(path, [width], self.hung, wrist=0 if path[0, 4] * path[-1, 4] < 0 else wrist)
                    except Stop as e:
                        why = e
                        continue
                    best = turn, stops, paths
                    break
        if best is None:
            raise Stop(f"340mm 앞에서 정면과 비스듬히 볼 길이 없습니다. {why}")
        turn, qs, paths = best
        for i, q in enumerate(qs[1:], 1):
            log.info(f"볼 자리 {i}: 카메라 {self.camera(q)[:3, 3].round(1).tolist()}mm, 관절 {q.round(1).tolist()}도")
        return paths

    def orders(self, qs):
        """볼 자리들을 찍을 순서와 그 길에서 도는 각도의 합. 덜 도는 것부터"""
        return [(turning([HOME, *qs, HOME]), qs)]

    def preview(self):
        self.views(self.wide)
        log.info("홈포즈 → 볼 자리들 → 홈포즈")
        pull = self.pull                 # Take.plan은 같은 이름에 빼는 길을 담는다
        try:
            for move in self.check():
                log.info(f"{move.name}: {move.path[-1].round(1).tolist()}도")
        finally:
            self.pull = pull

    def inspect(self, measure):
        back = self.begin()
        width = self.empty_hand()
        self.clear_path(back, [width], self.hung)
        paths = self.views(width)
        if not self.ready_for("둘레를 비우고 홈포즈로", back[0]):
            return False
        folder = Path(settings.DATA_DIR) / time.strftime("look_%Y%m%d_%H%M%S")
        folder.mkdir()
        self.folder = folder
        self.robot.set_mode(1)
        self.travel(back, "이동: 홈포즈로")
        self.shots = []
        for i, path in enumerate(paths, 1):
            name = f"볼 자리 {i}로" if i < len(paths) else "홈포즈로 복귀"
            if not self.ready_for(name, path[0]):
                return False
            self.travel(path, "이동: " + name)
            if i == len(paths):
                break
            if not self.ready_for(f"{i}번 찍기", path[-1]):
                return False
            self.shots.append(self.look("걸린 공구 찍기"))
            self.save(folder)
            _, depth, q = self.shots[-1]
            (x, y), (a, b) = self.window(self.camera(q))
            if not (depth[y:b, x:a] >= NEAR).any():
                raise Stop(f"{i}번 사진에 공구 자리의 깊이가 없습니다.")
        if not self.ready_for("걸린 공구 재기", HOME):
            return False
        shots = [(bgr, dep, self.K, self.camera(q)) for bgr, dep, q in self.shots]
        m = measure(shots, self.rack, self.hooks, self.tool)
        values = dict(ok=bool(m.ok), why=m.why, seen=m.seen)
        for k in ("side", "up", "roll", "width", "front"):
            v = getattr(m, k)
            values[k] = float(v) if v is not None and np.isfinite(v) else None
        with (folder / "hung.json").open("w") as f:
            json.dump(values, f, ensure_ascii=False, default=lambda v: v.tolist())
        log.info(f"잰 값 {values}")
        if m.ok and m.seen.get("measured", 0) < len(shots):
            raise Stop(f"사진 {len(shots)}장 가운데 {m.seen.get('measured', 0)}장만 쟀습니다. 모두 맞아야 뺍니다.")
        self.shift = correction(m, self.expected, len(self.hooks) == 2, self.shift_limit[0])
        log.info(f"보정: 거는 점 오른쪽 {m.side:.1f}mm, 위 {m.up:.1f}mm")
        self.choose(m)
        return True

    def choose(self, m):
        """무게중심에 가까운 자리부터 길을 계산해 보고, 손이 들어가는 첫 자리로 정한다."""
        tool, why = self.tool, "손끝이 고르게 닿을 곳이 없습니다."
        end = (hang.points(tool, self.hooks, self.rack)[-1][1] - self.hooks[0][1]) @ self.rack.n
        goal, by = hung_look.center(m, tool)
        for grab in hung_look.choices(m, tool, tool.get("seat", end) + m.front):
            self.grab = grab
            try:
                super().setup(*self.args)
                self.check()
            except Stop as e:
                why = e
                log.info(f"거는 점에서 {grab.grip:.0f}mm는 건너뜁니다. {e}")
                continue
            log.info(f"잡을 곳: 거는 점에서 {grab.grip:.0f}mm({by} {goal:.0f}mm), 오른쪽 {grab.side:.1f}mm, "
                     f"폭 {grab.width:.1f}mm, 판에서 {self.depth:.1f}mm(잰 값 {grab.depth:.1f}), 돌아가려는 힘 {grab.twist:.2f}Nm")
            return
        raise Stop(f"잡을 곳을 정하지 못했습니다. {why}")

    def run(self):
        try:
            from gt_control.rack.hung_look import measure
        except ImportError as e:
            raise Stop(f"걸린 공구를 재는 기능을 불러올 수 없습니다. {e}") from e
        self.folder = None
        pull = self.pull is True
        try:
            if not self.inspect(measure):
                return False
            if not pull:
                return True
            return super().run()   # 보정한 자리로 길을 다시 검사한 뒤에만 움직인다
        except grip.GripError as e:
            raise Stop(str(e)) from e
        finally:
            self.pull = pull
            if self.folder:
                log.info(f"사진 폴더: {self.folder}")


def main():
    parser = argparse.ArgumentParser(prog="board_look", description=__doc__, allow_abbrev=False)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("tool")
    parser.add_argument("hooks", nargs="+", type=int)
    hung_option(parser)
    step_option(parser)
    parser.add_argument("--pull", action="store_true", help="잰 뒤 공구를 빼서 책상에 놓기")
    parser.add_argument("--spot", nargs=3, type=float, action="append", metavar=("X", "Y", "YAW"))
    a = parser.parse_args()
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    p = Look(settings.load())
    p.pull = a.pull
    p.go = not a.step
    p.remote = no_window()
    try:
        p.setup(a.tool, a.hooks, scene_dir(), read_hung(parser, a), a.spot or SPOT)
        p.preview() if a.what == "check" else p.run()
    finally:
        p.close()


def cli():
    start(main)
