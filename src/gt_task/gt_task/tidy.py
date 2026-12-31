"""책상의 공구를 알아서 다 건다: 걸이판과 책상을 찍고, 공구마다 빈 후크를 정하고, 하나씩 걸고, 다시 찍어 걸렸는지 본다.
공구 사이에는 홈포즈를 거치지 않는다. 걸고 나면 바로 다음 공구 위로, 마지막에는 바로 걸이판 앞으로 간다.

집고 거는 일은 board_return의 것이다. 여기서는 무엇을 어디에 걸지만 정한다."""
import json
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_control.common import grip, posture, settings
from gt_control.rack import board_take, hang, hang_run, hook_find, overview
from gt_control.common.auto_calib import forward, joints_for
from gt_control.rack.board_give import spot_tools
from gt_control.rack.board_return import TIGHT
from gt_control.common.photo_eyes import NoEyes, ToolEyes
from gt_control.common.robot import Stop
from gt_control.common.space import between
from gt_control.pick.tool_pick import Blocked, look_pose, to_plane
from gt_control.common.tool_shoot import HOME, HOME_WRIST, TCP_LENGTH, Web, tilt_deg
from gt_task import stand
from gt_task.board_cycle import Board, detect
from gt_task import rack_words, stores
from gt_task.laps import Laps, Timed
from gt_task.places import EMPTY, FULL, NAMES, STAND, UNKNOWN, PlaceError, named
from gt_task.no_enter import NoEnter
from gt_task.tool_task import VoiceReturn

log = get_logger("give_task")
SURE = 0.5                    # 이보다 자신 있게 본 것만 공구로 친다. board_return과 같은 값
PAD = 60                      # 찾을 상자는 공구 윤곽보다 사방으로 이만큼(픽셀) 크다
SLACK = 15                    # 잡을 점이 윤곽에서 이만큼(픽셀)까지는 벗어나도 그 공구로 본다
OVERLAP = 0.5                 # 두 윤곽이 이만큼 겹치면 같은 물건을 두 번 본 것이다
EDGE = 3                      # 사진 끝에서 이만큼(픽셀) 안에 닿으면 잘린 것이다
CELL = 2.0                    # 두 사진의 공구가 같은 것인지 볼 때 책상을 나누는 칸(mm)
THICK = 10.0                  # 치수가 없는 공구의 두께로 치는 값(mm)
WHITE = (80, -340), (780, 320)      # 흰 판이 놓인 자리(mm, 로봇 좌표). 12-28 스캔의 밝기로 어림했다. 같은 공구가 둘일 때 판 밖의 것을 빼는 데만 쓴다
# 책상을 곧게 내려다보는 두 자리. 한 장에 다 담을 높이에는 팔이 닿지 않는다. 계산으로 골랐다(12-31, 실기 아직):
# 카메라 높이 59, 60cm. 둘을 합치면 흰 판이 다 보이고 가운데 22cm가 겹친다. 걸이판 쪽을 먼저 찍는다
DESK = np.array([[-25.66, 26.06, 24.51, -0.92, 128.83, -26.24], [-0.25, 18.23, 34.55, -1.13, 126.98, -0.94]])
if HOME_WRIST < 0:            # 새 홈: 사진이 반 바퀴 돌아 있다. 꽂이가 지금 홈만큼 보이게 첫 자리를 꽂이 쪽으로 옮겼다. 가운데는 20cm 겹친다
    DESK = np.array([[-12.84, 5.38, 52.85, 180.98, -122.18, -12.31], [26.49, 12.02, 42.99, 181.11, -124.76, 27.11]])
TRIES = 4                     # 공구 하나에 써 볼 자리 수. 길 계산이 오래 걸린다


SEAT = 8.0                    # 망치는 목이 두 후크의 가운데에서 집게발 쪽으로 이만큼(mm) 가게 건다. 가운데면 머리의 홈이 후크로 미끄러진다(12-30 실기)
CLAW = 6.0                    # 때리는 쪽과 집게발의 굵기 변화가 이만큼(mm)은 달라야 방향을 믿는다
PRESS, EASE, DEEPER = 4.0, 6.0, 20.0    # 후크에 닿은 것으로 보는 힘(N), 내리는 속도(mm/초), 계산한 자리보다 더 내려가 볼 거리(mm). 실기에서 계산보다 6~8mm 넘게 아래에서 닿았다


class Touched(Stop):
    """내리던 공구가 후크에 닿음"""


def claw_side(bgr, K, T, end, way, z):
    """머리 끝에서 볼 때 집게발이 손잡이 방향(way는 손잡이에서 머리로)의 왼쪽이면 1, 오른쪽이면 -1, 모르면 0.
    때리는 쪽은 목이 잘록했다가 끝이 굵고, 집게발은 끝으로 갈수록 가늘다."""
    left, scale = np.array([-way[1], way[0]]), 2                 # 1mm를 2픽셀로 편다
    w, h = 120 * scale, 100 * scale                              # 옆으로 ±60mm, 머리 끝 바깥 30mm부터 안쪽 70mm까지
    corner = np.array([*end, z]) + [*(30 * way - 60 * left), 0]
    H = K @ T[:3, :3].T @ np.stack([[*left / scale, 0], [*-way / scale, 0], corner - T[:3, 3]], 1)
    gray = cv2.warpPerspective(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), H, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    level = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[0]
    for part in (1.0, 0.8, 0.65):                                # 책상 밖 나무나 그늘이 머리에 붙어 보이면 더 어두운 것만 본다
        side = head_side((gray <= level * part).astype(np.uint8), scale)
        if side:
            return side
    return 0


def head_side(dark, scale):
    """어두운 곳만 1인 그림에서 집게발 쪽. claw_side와 같은 값"""
    h, w = dark.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    if n < 2:
        return 0
    near = labels[int(30 * scale):int(80 * scale), int(50 * scale):int(70 * scale)]      # 머리와 손잡이는 늘 가운데에 있다
    ids = np.bincount(near.ravel(), minlength=n)[1:]
    if not ids.any():
        return 0
    head = labels == 1 + ids.argmax()                            # 옆의 다른 공구는 뺀다
    wide = head.sum(1) / scale
    if not (wide > 50).any():                                    # 머리 폭이 80mm쯤이다. 안 보이면 모른다
        return 0
    low = np.flatnonzero(wide > 50)[-1] + 12 * scale             # 머리 아래의 손잡이
    grip = np.flatnonzero(head[min(low, h - 1)])
    if low >= h or not len(grip) or not 8 < len(grip) / scale < 35:
        return 0
    middle, thick = grip.mean(), head[:low].sum(0) / scale

    def swell(side):
        """끝 쪽이 목보다 굵은 만큼(mm)"""
        near, far = (np.median([thick[int(np.clip(middle + side * d * scale, 0, w - 1))] for d in span]) for span in (range(15, 21), range(27, 35)))
        return float(far - near)
    turn = swell(-1) - swell(1)                                  # 오른쪽이 가늘어지면 집게발은 오른쪽
    log.info(f"망치 머리: 왼쪽 {swell(1):+.1f}, 오른쪽 {swell(-1):+.1f}mm")
    return 0 if abs(turn) < CLAW else 1 if turn > 0 else -1


class Look(Timed, NoEnter, overview.Overview):
    """책상과 걸이판 사진. 처음 한 번만 묻는다."""
    begun, home_first = False, True
    watch_path = False                                      # 길은 늘 비워 둔다(12-30 사용자 결정)

    def ask(self, text, note):
        if self.begun and "시작하려면" in text:
            return ""
        return super().ask(text, note)

    def at_rack(self):
        return bool(np.abs(self.robot.posj() - overview.RACK).max() <= 0.5)

    def check(self, area="all"):
        """all은 홈포즈 → 걸이판 → 책상 두 자리로 가고, 거기서 바로 공구로 가도록 홈포즈로 돌아오지 않는다."""
        if area == "rack" and self.at_rack():                    # 마지막 공구를 걸고 바로 왔다
            self.check_empty()
            self.max_tilt = 85
            back = self.begin([])
            overview.check_hooks(self.camera(self.shots[0][2]), self.K, self.shots[0][0].shape)
            return [("홈포즈", back)]
        if area != "all":
            return super().check(area)
        steps, here = super().check("rack")[:-1], overview.RACK      # 끝의 홈포즈는 뺀다
        for k, q in enumerate(DESK, 1):
            path = between(here, q)
            if not self.space.clear(path):
                raise Stop(f"책상 {k}까지의 길이 비어 있는지 확인할 수 없습니다.")
            steps.append((f"책상 {k}", path))
            here = q
        return steps

    def run(self, area="all"):
        if area == "rack" and self.at_rack():
            (_, back), = self.check(area)                        # 길을 보려고 찍은 첫 장이 곧 걸이판 사진이다
            self.folder = str(Path(settings.DATA_DIR) / time.strftime("overview_%m%d_%H%M%S"))
            Path(self.folder).mkdir()
            self.save(self.folder)
            self.robot.set_mode(1)
            self.travel(back, "이동: 홈포즈")
            return self.folder
        folder = super().run(area)
        if folder and area == "all":                             # 사진을 읽는 쪽은 마지막이 걸이판인 것으로 안다
            path = Path(folder) / "views.json"
            data = json.loads(path.read_text())
            data["views"] = data["views"][1:] + data["views"][:1]
            path.write_text(json.dumps(data, indent=1))
        return folder


class Tidy(Timed, NoEnter, VoiceReturn):
    """책상의 여러 공구 가운데 outline의 것을 집어, places에서 길이 나오는 첫 자리에 건다."""
    outline, places, args, things, numbers = None, (), (), (), None      # outline은 화면 픽셀. 찍은 자리마다 place가 다시 구한다
    spot, coming = None, None                                     # 책상 사진에서 본 이 공구의 윤곽(mm)과 다음 공구의 (이름, 윤곽). coming이 None이면 걸이판 앞으로 간다
    home_first = True

    def steady(self, name):
        """구멍이 작은데 가까이서 다시 보지 않는 공구(검은 몽키). 맞춰 둔 nudge가 look_pose에서 본 값이라, 보는 자리와 방향을 바꾸면 카메라 보정 오차만큼 어긋난다."""
        tool = hang.load(self.args[0])[1].get(name, {})
        return tool.get("shape") in TIGHT and not tool.get("nudge_close")

    def overs(self, spot, steady=False):
        """spot 바로 위에서 look_pose와 같은 높이로 곧게 내려다보는 관절각들. 화면이 90도씩 돌아간 것도 넣어, 손목이 덜 도는 것을 고르게 한다.
        팔이 안 닿으면 윤곽이 다 보이는 데까지만 옮긴다. steady면 화면을 돌리지 않고, 다 보이기만 하면 늘 보던 look_pose에서 본다."""
        look = self.camera(look_pose())
        if steady and self.inside(self.project(look, spot)).all():
            return [look_pose()]
        hand, at, middle = np.eye(4), self.look_at(look)[:2], (np.min(spot[:, :2], 0) + np.max(spot[:, :2], 0)) / 2
        hand[2, 3] = TCP_LENGTH
        for part in np.linspace(1, 0, 11):
            T = look.copy()
            T[:2, 3] += (middle - at) * part
            if not self.inside(self.project(T, spot)).all():
                break
            out = []
            for roll in (0,) if steady else (0, 90, -90, 180):
                C = T.copy()
                C[:3, :3] = T[:3, :3] @ posture.rot("z", roll)
                if not self.inside(self.project(C, spot)).all():
                    continue
                q = joints_for(C @ np.linalg.inv(self.X) @ np.linalg.inv(hand), np.array(HOME, float))
                if q is None or posture.problem(hang.wrap(q), self.table):
                    continue
                out += [p for p in (q + [0, 0, 0, 0, 0, k] for k in (0, 360, -360)) if (np.abs(p) <= hang.RANGE - hang.ROOM).all()]
            if out:
                return out
        out = [q.copy() for q in DESK if self.inside(self.project(self.camera(q), spot)).all()]
        if out:                                                  # 흰 판 끝은 책상을 찍은 자리에서 본다
            return out
        raise Stop("공구를 위에서 볼 자리가 없습니다. 공구를 책상 가운데 쪽으로 옮겨 주세요.")

    def place(self, q):
        """책상 사진에서 본 자리를 지금 화면의 픽셀로 바꾼다."""
        self.outline = self.project(self.camera(q), self.spot)
        self.roi = box(self.outline)

    def next_stops(self):
        """걸고 나서 갈 자리들. 바로 가는 길이 막히면 홈포즈로 간다."""
        try:
            return [*([overview.RACK] if self.coming is None else self.overs(self.coming[1], self.steady(self.coming[0]))), HOME]
        except Stop:
            return [HOME]

    def way_back(self, q, wide, hung, rests=None):
        """덜 도는 자리부터 본다. 홈포즈는 늘 마지막이다."""
        if rests is None:
            rests = [*sorted(self.rests[:-1], key=lambda p: np.abs(p - q).max()), HOME]
        return super().way_back(q, wide, hung, rests)

    def close(self):
        self.eyes = None                                         # 모델은 Tidying이 켜고 끈다
        super().close()

    def run(self):
        """홈포즈를 거치지 않고 지금 자리에서 바로 공구 위로 가서 한 장 찍고 집는다. 걸고 나면 next_stops로 간다."""
        self.connect_gripper()
        width, pose = self.empty_hand(), self.robot.posx()
        if tilt_deg(pose) > self.max_tilt or self.height(pose) < 100:
            self.go_home(width)
        with self.laps("길 계산"):
            views, self.rests = self.overs(self.spot, self.steady(self.name)), self.next_stops()
        back = self.begin()
        views.sort(key=lambda p: np.abs(p - back[0]).max())
        if not self.ready_for("공구 위로", back[0]):
            return False
        self.robot.set_mode(1)
        if np.abs(self.robot.posj() - views[0]).max() <= 0.5:    # 앞 공구를 걸고 바로 왔다. 방금 찍은 첫 장을 쓴다
            _, dep, q = self.shots[0]
        else:
            view = next((p for p in views if self.open_way(between(back[0], p))), None)
            if view is None:
                self.travel(back, "이동: 홈포즈로")
                view = min(views, key=lambda p: np.abs(p - HOME).max())
            self.back_to(view, "이동: 공구 위로")
            _, dep, q = self.look("공구 찾는 중")
        self.place(q)
        if not self.search(dep, q):
            return False
        self.pick_up()
        self.hang_up()
        return True

    def search(self, dep, q):
        """책상 사진에서 이미 찾은 공구라, 바로 위에서 찍은 한 장이 그 자리와 맞으면(mine) 집는다.
        가까이서 다시 봐야 하는 공구와 사람이 확인하는 때는 원래대로 두 번 본다."""
        if self.tool.get("nudge_close") or not self.go or self.hole and self.eyes is None:
            return super().search(dep, q)
        self.aim(dep, q)
        if self.hole and self.eyes is None:                      # 찾는 사이 YOLO가 꺼졌다
            return super().search(dep, q)
        return True

    def settle(self, held, down):
        """망치를 사람이 걸어 둔 것처럼 집게발 쪽으로 치우쳐 건다. 때리는 쪽의 넓은 데가 후크 위에 온다."""
        if self.tool["way"] != "head":
            return held
        g = self.found.grasp
        way = np.array([np.cos(np.radians(g.handle_deg)), np.sin(np.radians(g.handle_deg))])
        claw = claw_side(self.bgr, self.K, self.seen_from, np.array(g.point) + way * g.ratio * g.length, way,
                         self.found.floor + self.tool["thick"] / 2)
        if not claw:                                              # 좌우로 ±7.8mm까지 걸리므로 가운데로 걸면 된다
            log.info("집게발이 어느 쪽인지 몰라 가운데로 겁니다.")
            return held
        right = hang.held(down, held, self.camera_up)[:2, 0]      # 걸었을 때 오른쪽이 될 방향
        return {**held, "aside": SEAT * float(np.sign(claw * right @ [-way[1], way[0]]))}

    def ease_down(self, q):
        """후크보다 높은 데서 놓으면 떨어지며 기운다. 천천히 내리다가 닿으면 멈춘다."""
        if self.tool["way"] != "head":
            return []
        T, far = forward(q)[-1], self.high + DEEPER
        poses = []
        for d in np.arange(2.0, far + 0.1, 2.0):
            P = T.copy()
            P[:3, 3] -= self.rack.u * d
            poses.append(P)
        path = posture.follow(q, poses)
        if path is None:
            raise Stop("후크까지 내릴 길이 없어 공구를 든 채 멈췄습니다.")
        base, there, seconds = self.robot.push(), self.left(path[-1]), far / EASE + 1

        def left():
            force = float(np.linalg.norm(self.robot.push() - base))
            if force > PRESS:
                log.info(f"후크에 닿았습니다({force:.1f}N).")
                raise Touched("후크에 닿았습니다.")
            return there()
        try:
            self.watch(lambda: self.robot.start_spline(path[1:], seconds), left, seconds * 2 + 8, "이동: 후크에 닿을 때까지 내리기")
        except Touched:
            end = time.monotonic() + 3
            while self.robot.busy():
                if time.monotonic() > end:
                    raise Stop("후크에 닿은 뒤 팔이 멈추지 않습니다.") from None
                time.sleep(0.05)
            now = self.robot.posj()
            log.info(f"{abs((forward(now)[-1][:3, 3] - T[:3, 3]) @ self.rack.u):.0f}mm 내려서 놓습니다.")
            return np.linspace(now, q, 6)
        raise Stop(f"{far:.0f}mm를 내려도 후크에 닿지 않아 놓지 않았습니다. 공구를 든 채입니다.")

    def aim(self, dep, q):
        self.seen_from = self.camera(q)
        why = Stop("걸 자리가 없습니다.")
        for numbers in (self.numbers,) if self.numbers else self.places:
            self.setup(self.name, numbers, *self.args)
            self.others = [*self.others, *self.things]           # 치수 없는 것도 피한다
            self.close_look = bool(self.tool.get("nudge_close"))   # 가까이서 보며 맞춘 자리는 걸 때도 가까이서 본다
            try:
                super().aim(dep, q)
                self.mine(q)
            except Stop as e:
                why = e
                if not self.reached:                             # 공구를 못 찾은 것이라 다른 자리도 같다
                    break
                log.info(f"{numbers}번에는 걸 길이 없습니다. {e}")
                continue
            self.numbers = numbers                               # 다시 찍어 확인할 때도 같은 자리에 건다
            log.info(f"{NAMES.get(self.name, self.name)}를 {', '.join(map(str, numbers))}번에 겁니다.")
            return
        raise why

    def mine(self, q):
        """옆에 있는 다른 공구를 잡으려는 것이면 Stop. 구멍 공구는 board_return이 YOLO 윤곽 안에서만 찾는다."""
        if self.closer:                                            # 윤곽은 처음 자리의 화면이다. 같은 공구인지는 search가 본다
            return
        T, g = self.camera(q), self.found.grasp
        c = ([*g.point, self.found.floor + self.found.top] - T[:3, 3]) @ T[:3, :3]
        at = (self.K @ c)[:2] / c[2]
        if cv2.pointPolygonTest(np.float32(self.outline).reshape(-1, 1, 2), tuple(map(float, at)), True) < -SLACK:
            self.reached = False
            raise Stop("잡을 곳이 다른 물건 위에 있습니다. 공구 사이를 벌려 주세요.")


def desk_tools(folder, sizes=(), rows=None, eyes=None):
    """책상 사진들에서 ({공구: 윤곽}, 두 개 이상 보인 공구들). 윤곽은 공구 윗면에서의 로봇 좌표(mm, 점마다 x, y, z)다.
    rows는 사진마다 찾은 것들. 겹치는 자리의 공구는 두 사진에 다 나오므로 책상 위의 자리로 하나인지 가린다."""
    data, things = json.loads((Path(folder) / "views.json").read_text()), []
    shots = stand.photos(folder)[0]
    for k, view in enumerate(data["views"][:-1]):                # 마지막은 걸이판이다
        image = cv2.imread(str(Path(folder) / f"{view['name']}.png"))
        if image is None:
            raise Stop("책상 사진을 읽지 못했습니다.")
        for d in detect(image, eyes) if rows is None else rows[k]:
            if d["conf"] < SURE or len(d["outline"]) < 3:
                continue
            p, name = np.array(d["outline"], float), d["name"].removesuffix("(바로)")
            if name in stand.PLACE and not stand.lies(p, shots[k], data["table"]):
                log.info(f"{name}는 이미 꽂이에 서 있습니다.")
                continue
            high = data["table"] + (sizes[name]["thick"] if name in sizes else THICK)
            cut = bool((p.min(0) < EDGE).any() or (p.max(0) > np.array(image.shape[1::-1]) - 1 - EDGE).any())
            flat = to_plane(p, np.array(data["K"]), np.array(view["camera"]), high)
            things.append(dict(name=name, conf=d["conf"], cut=cut, photo=k, line=np.c_[flat, np.full(len(flat), high)]))
    if not things:
        return {}, []
    low = np.min([t["line"].min(0)[:2] for t in things], 0)
    size = np.ceil((np.max([t["line"].max(0)[:2] for t in things], 0) - low) / CELL).astype(int) + 2
    kept = []
    for t in sorted(things, key=lambda t: (t["cut"], -t["conf"])):      # 다 보인 것이 먼저, 그다음 확실한 것
        mask = np.zeros(size[::-1], np.uint8)
        cv2.fillPoly(mask, [np.int32(np.rint((t["line"][:, :2] - low) / CELL))], 1)
        t["mask"] = mask.astype(bool)
        if not mask.any():
            continue
        same = next((o for o in kept if (t["mask"] & o["mask"]).sum() > OVERLAP * min(t["mask"].sum(), o["mask"].sum())), None)
        if same is None:
            kept.append(t)
        elif same["cut"] and same["name"] == t["name"] and same["photo"] != t["photo"]:
            both = np.r_[same["line"], t["line"]]                # 두 사진에서 서로 다른 끝이 잘렸으면 이어 붙인다
            same["line"] = both[cv2.convexHull(np.float32(both[:, :2]), returnPoints=False)[:, 0]]
            same["cut"] = False
    found, many = {}, []
    for name in dict.fromkeys(t["name"] for t in kept):
        mine = [t for t in kept if t["name"] == name]
        whole = [t for t in mine if not t["cut"]]
        if len(whole) > 1:                                       # 흰 판 밖에 둔 것은 정리할 공구가 아니다
            whole = [t for t in whole if on_white(t["line"])] or whole
        if len(whole) > 1:
            many.append(name)
        else:
            found[name] = (whole or mine)[0]["line"]
    return found, sorted(many)


def on_white(line):
    middle = (line[:, :2].min(0) + line[:, :2].max(0)) / 2
    return bool((middle > WHITE[0]).all() and (middle < WHITE[1]).all())


def box(outline, shape=(720, 1280)):
    """공구 하나만 들어가는 찾을 상자 (x, y, 너비, 높이)"""
    a = np.clip(np.min(outline, 0) - PAD, 0, None).astype(int)
    b = np.minimum(np.max(outline, 0) + PAD, shape[::-1]).astype(int)
    return (*a.tolist(), *(b - a).tolist())


def places_of(spots):
    return ", ".join(hook_find.name(*s) for s in spots)


def tuned_hook(board, tool):
    """사람이 1mm씩 맞춰 둔 후크의 번호. 없으면 None"""
    name = board.sizes[tool].get("nudge_hook")
    return next((k for k, i in enumerate(board.order, 1) if board.hooks[i]["shape"][0] == name), None)


def no_room(board, tool, quiet, nos=None):
    if not quiet or board.sizes[tool].get("shape") not in TIGHT:
        return "걸 빈 후크가 없어요"
    n = tuned_hook(board, tool)
    return f"{(nos or {}).get(n, n)}번 후크가 비어 있어야 해요" if n else "걸 자리를 아직 한 번도 맞추지 않았어요"


def options(tool, board, scene, free, homes, quiet=False):
    """이 공구를 걸어 볼 빈 자리들. 정한 자리, 전에 사람이 맞춰 둔 후크, 나머지 순서.
    정한 자리는 DB의 HOME이 먼저고 그다음이 stores.json의 자리다."""
    size, n = board.sizes[tool], len(board.order)
    every = [[i, i + 1] for i in range(1, n)] if size["way"] == "head" else [[i] for i in range(1, n + 1)]
    number = {i: k for k, i in enumerate(board.order, 1)}
    home = [sorted(number[i] for i in ids if i in number) for ids in (homes.get(tool, ()), *stores.spots(board, tool))]
    tuned = [tuned_hook(board, tool)] if tuned_hook(board, tool) else []
    if quiet and size.get("shape") in TIGHT:                    # 다른 후크에서는 사람이 1mm씩 맞춰 줘야 한다
        home, every = [], []
    out = []
    for numbers in [*home, tuned, *every]:
        if not numbers or numbers in out or not set(numbers) <= free:
            continue
        try:
            hang_run.choose(tool, numbers, scene)
        except Stop:
            continue
        out.append(numbers)
    return out[:TRIES]


def assign(names, board, scene, free, homes, quiet=False):
    """{공구: 걸어 볼 자리들}과 못 거는 까닭. 앞 공구가 첫 자리를 쓴다고 보고 뒤 공구에게는 남은 자리를 먼저 준다."""
    out, free = {}, set(free)
    ways = {n: options(n, board, scene, free, homes, quiet) for n in names}
    for name in sorted(names, key=lambda n: (len(ways[n]), n)):      # 갈 데가 적은 공구부터 자리를 준다
        left = [w for w in ways[name] if set(w) <= free]
        if left:
            out[name] = left[:1] + [w for w in ways[name] if w != left[0]]      # 앞 공구를 못 걸면 그 자리가 남는다
            free -= set(left[0])
    return out, [n for n in names if n not in out]


class Tidying:
    """GiveTask에서 '정리해'를 맡는다."""

    def __init__(self, task, cfg, scene, places):
        self.task, self.cfg, self.scene, self.places, self.begun = task, cfg, scene, places, False
        self.eyes, self.laps, self.stood = None, Laps(), []

    def connect(self, move):
        move.tell, move.cancel, move.laps = self.task.state.tell, self.task.cancel, self.laps
        move.confirm, move.begun = self.task.confirm, self.begun
        move.quick = self.task.quick
        move.quiet, move.told = self.task.quiet, self.begun      # 알리는 것도 처음 한 번만
        if board_take.no_window():
            move.web = Web(move.ros.node)
        return move

    def open_eyes(self):
        """모델은 한 번만 켜서 끝까지 쓴다. 중간에 꺼졌으면 다시 켠다."""
        if self.eyes is None:
            with self.laps("인식"):
                try:
                    self.eyes = ToolEyes()
                except NoEyes as e:
                    raise Stop(f"공구를 알아보는 모델을 쓸 수 없습니다. {e}") from e
        return self.eyes

    def blind(self, e):
        """사진은 찍었는데 모델이 꺼졌다. 빈손이고 로봇은 멀쩡하니 책상 위에 세워 두지 않고 홈포즈로 보낸다."""
        self.close_eyes()
        try:
            self.go_home()
        except (Stop, grip.GripError) as why:
            log.warning(f"홈포즈로 돌아가지 못했습니다. {why}")
        return Stop(f"공구를 알아보는 모델을 쓸 수 없습니다. {e}")

    def close_eyes(self):
        if self.eyes:
            self.eyes.close()
        self.eyes = None

    def opened(self, kind):
        """로봇과 카메라에 연결한 move"""
        with self.laps("연결"):
            return self.connect(kind(self.cfg))

    def photo(self, area, board, plan="걸이판과 책상을 찍고, 책상의 공구를 하나씩 빈 후크에 겁니다."):
        """(사진 폴더, 걸린 공구 {이름: 번호}, 치수 없는 것들, 모르는 후크)"""
        self.open_eyes()                                         # 팔이 움직이기 전에 모델이 켜지는지부터 본다
        with closing(self.opened(Look)) as look:
            look.plan_text = f"{plan} 로봇이 멈출 때까지 가까이 오지 마세요."
            with self.task.using(look):
                folder = look.run(area)
            if not folder:
                raise Stop("터미널에서 그만뒀습니다.")
        self.begun = True
        self.task.state.tell("확인 중", "사진에서 공구를 찾고 있어요.")
        try:
            with self.laps("인식"):
                _, known, things, unsure = spot_tools(Path(folder), board, None, eyes=self.eyes)
        except NoEyes as e:
            raise self.blind(e) from e
        log.info(f"걸이판: {dict(known)}, 치수 없는 것 {[t[:2] for t in things]}, 모르는 후크 {unsure}")
        return Path(folder), dict(known), things, unsure

    def hooks_seen(self, folder, board):
        """사진에서 확인한 (빠진 후크의 번호들, 등록하지 않은 후크 자리들). 번호는 파일의 순서다."""
        view = json.loads((folder / "views.json").read_text())["views"][-1]
        try:
            with self.laps("인식"):
                rows = detect(cv2.imread(str(folder / f"{view['name']}.png")), self.open_eyes())
        except NoEyes as e:
            raise self.blind(e) from e
        gone, new = hook_find.glance(folder, list(board.hooks.values()), [d["outline"] for d in rows])
        gone = [k for k, i in enumerate(board.order, 1) if (board.hooks[i]["row"], tuple(board.hooks[i]["cols"])) in gone]
        if gone or new:
            log.warning(f"후크가 파일과 다릅니다. 없는 것 {gone}, 등록하지 않은 것 {new}")
        return gone, new

    def go_home(self):
        """걸 것이 없으면 책상 위에 서 있는 팔을 홈포즈로 돌려놓는다."""
        with closing(self.opened(Look)) as look:
            with self.task.using(look):
                look.check_empty()
                look.go_home()

    def hang_one(self, name, spot, places, hung, things, after=None):
        """건 번호들. after는 다음 공구의 (이름, 윤곽)으로, 걸고 나서 그 위로 간다. 쥐거나 걸다가 멈추면 task가 잠긴다."""
        eyes = self.open_eyes()
        with closing(self.opened(Tidy)) as move:
            move.eyes = eyes
            move.name, move.spot, move.coming, move.places, move.things = name, spot, after, places, things
            move.args = self.scene, list(hung.items())
            move.go, move.widen = self.task.go, False
            move.setup(name, places[0], *move.args)
            try:
                with self.task.using(move):
                    if move.run() is not True:
                        raise Stop("터미널에서 그만뒀습니다.")
            finally:
                if move.eyes is None:                            # 쓰다가 꺼졌다. 다음 공구 때 다시 켠다
                    self.eyes = None
                if move.engaged:
                    self.task.note(lambda: self.places.lost(name, []), "옮기다 멈춘 것")
            return move.numbers

    def stand_up(self, names, folder):
        """드라이버와 쇠줄을 꽂이에 꽂는다. (꽂은 것들, {못 꽂은 것: 까닭}). 들거나 꽂다가 멈추면 task가 잠긴다."""
        cells = stand.slots(self.scene)
        todo, failed = stand.order(names, stand.filled(stand.photos(folder)[0], cells))
        done = []
        for name in todo:
            self.task.check_start()
            self.task.state.tell("확인 중", f"{named(name, '을를')} 꽂이에 넣을 준비를 하고 있어요.")
            eyes = self.open_eyes()
            with self.laps.of(NAMES.get(name, name)), closing(self.opened(stand.VoicePut)) as move:
                move.eyes, move.go, move.home_first = eyes, self.task.go, True
                move.setup(self.scene)
                try:
                    with self.task.using(move):
                        if move.run([name]) is not True:
                            raise Stop("터미널에서 그만뒀습니다.")
                    done.append(name)
                    self.task.note(lambda: self.places.lies(name, STAND, "give_task"), "꽂은 것")
                except Stop as why:
                    if self.task.stuck or self.task.cancel.is_set() or "그만뒀" in str(why):
                        raise
                    log.warning(f"{name}는 꽂지 않고 건너뜁니다. {why}")      # 쥐기 전에 멈춘 것이다
                    failed[name] = str(why)
                finally:
                    if move.engaged:
                        self.task.note(lambda: self.places.lost(name, []), "꽂다 멈춘 것")
            if name in failed:
                self.go_home()                                   # 공구를 찾던 자리에 서 있다
                if name == "screwdriver" and "file" in todo:     # 쇠줄을 먼저 꽂으면 드라이버를 꽂을 자리가 없다
                    failed["file"] = "드라이버를 먼저 꽂아야 해요"
                    break
        return done, failed

    def run(self, only="", at=()):
        """(건 공구들, 못 건 공구 {이름: 까닭}, 걸렸는지 못 본 공구들). 꽂이에 꽂은 것은 stood에 남긴다. 끝나면 어디에 몇 초 걸렸는지 남긴다."""
        self.folder = None
        try:
            with self.laps.of("준비"):
                return self.tidy(only, at)
        finally:
            self.close_eyes()
            log.info(self.laps.text())
            if self.folder:
                self.laps.save(self.folder)

    def check(self):
        """걸이판만 찍고 홈포즈로 돌아와 본 것을 말한다. 지금 걸린 곳만 적고, 정한 자리는 바꾸지 않는다."""
        board, state = Board(self.scene), self.places.state()
        if {h["id"] for h in state["hooks"]} != set(board.order):
            raise Stop("DB의 후크가 지금 파일과 달라요. python3 -m gt_task.places sync를 먼저 해 주세요.")
        at = time.time()                                         # 찍는 동안 사람이 고친 기록을 덮지 않게 움직이기 전의 시각을 쓴다
        try:
            folder, hung, things, unsure = self.photo("rack", board, "걸이판을 찍고 돌아옵니다. 공구는 건드리지 않습니다.")
            gone, new = self.hooks_seen(folder, board)
        finally:
            self.close_eyes()
        if self.task.cancel.is_set():                            # 사진에서 찾는 동안 온 멈춤
            raise Stop("정지 요청으로 중단했습니다.")
        gone = [k for k in gone if k not in {n for ks in hung.values() for n in ks}]      # 공구가 걸려 있으면 후크도 있다
        seen, notes = saw(board, hung, things, sorted({*unsure, *gone}))
        lost, kept = {board.order[k - 1] for k in gone}, False
        if self.task.record_db:
            try:
                self.places.record({"at": at, **seen})
                kept = True
                self.places.saw_hooks(at, lost, new, [board.order[k - 1] for k in unsure] + [n for n, ks, *_ in things if not ks])
            except PlaceError as why:
                log.warning(f"본 것을 DB에 적지 못했습니다: {why}")
        now = {**state, "hooks": [{**h, "state": seen["hooks"][h["id"]], "checked_at": at,
                                   "tools": [{"tool": t, "seen_at": at} for t, ids in seen["tools"].items() if h["id"] in ids]} for h in state["hooks"] if h["id"] not in lost]}
        moved = rack_words.misplaced(now)
        if moved and kept:
            moved += " 이대로 쓰려면 화면에서 \"이대로 저장해\"라고 말해 주세요."
        if lost:
            notes.insert(0, f"{rack_words.told(h['no'] for h in state['hooks'] if h['id'] in lost)} 후크는 없어요. 거기에는 걸지 않을게요.")
        if new:
            notes.insert(0, f"등록하지 않은 후크가 {places_of(new)}에 보여요. 등록하기 전에는 정리하지 않을게요. 맞으면 화면에서 \"이대로 저장해\"라고 말해 주세요.")
        return " ".join(filter(None, ["걸이판을 보고 왔어요.", rack_words.everything(now), *notes, moved, "" if kept else "본 것을 기록하지는 않았어요."]))

    def asked(self, board, only, at, nos):
        """말로 정해 준 후크들의 번호. 걸 수 없으면 움직이기 전에 멈춘다."""
        if not set(at) <= set(board.hooks):
            raise Stop("말한 후크가 로봇 PC의 후크 파일에 없어요.")
        numbers = sorted(board.order.index(i) + 1 for i in at)
        hang_run.choose(only, numbers, self.scene)
        if self.task.quiet and board.sizes[only].get("shape") in TIGHT and numbers != [tuned_hook(board, only)]:
            n = tuned_hook(board, only)
            raise Stop(f"{named(only, '은는')} " + (f"아직 {nos[n]}번에만 걸 수 있어요." if n else "걸 자리를 아직 한 번도 맞추지 않았어요."))
        return numbers

    def tidy(self, only, at=()):
        task, board = self.task, Board(self.scene)
        state = self.places.state()
        homes, no = state["homes"], {h["id"]: h["no"] for h in state.get("hooks", ())}
        nos = {k: no.get(i, k) for k, i in enumerate(board.order, 1)}      # 후크를 뺀 뒤에는 파일의 순서와 사람이 부르는 번호가 다르다
        asked = self.asked(board, only, at, nos) if at else []
        folder, hung, things, unsure = self.photo("all", board)
        self.folder = folder
        gone, new = self.hooks_seen(folder, board)
        if new:                                                  # 로봇이 모르는 후크라 피하지 못한다
            self.go_home()
            raise Stop(f"등록하지 않은 후크가 {places_of(new)}에 보여서 걸지 않았어요. 후크 목록을 먼저 고쳐 주세요.")
        try:
            with self.laps("인식"):
                desk, many = desk_tools(folder, board.sizes, eyes=self.eyes)
        except NoEyes as e:
            raise self.blind(e) from e
        log.info(f"책상: {', '.join(desk) or '없음'}" + (f", 두 개 이상 {many}" if many else ""))
        if only:
            if only not in desk:
                self.go_home()
                raise Stop(f"책상에서 {named(only, '을를')} 하나만 찾지 못했어요.")
            desk = {only: desk[only]}
            many = []
        upright = [n for n in desk if stores.stands(self.scene, n)]
        failed = {n: "두 개 이상 보여요" for n in many}
        ready = [n for n in desk if n not in upright and board.sizes.get(n, {"way": "fork"})["way"] != "fork"]
        failed.update({n: "아직 걸지 못하는 공구예요" if stores.how(board, n) == "hook" else f"{stores.HOW[stores.how(board, n)][1]} 공구라 직접 해 주세요" for n in desk if n not in ready and n not in upright})
        used = {k for ks in hung.values() for k in ks} | {k for _, ks, _ in things for k in ks} | set(unsure)
        gone = set(gone) - {k for ks in hung.values() for k in ks}
        used |= gone
        ways, full = assign(ready, board, self.scene, set(range(1, len(board.order) + 1)) - used, homes, task.quiet)
        failed.update({n: no_room(board, n, task.quiet, nos) for n in full})
        if asked:
            if set(asked) & gone:
                self.go_home()
                raise Stop(f"{rack_words.told(nos[k] for k in asked if k in gone)} 후크가 없어서 못 걸어요.")
            if set(asked) & used:
                there = next((n for n, ks in hung.items() if set(ks) & set(asked)), "")
                self.go_home()
                raise Stop(f"{rack_words.told(nos[k] for k in asked)}에 {named(there, '이가') if there else '다른 물건이'} 있어서 못 걸어요.")
            ways, failed = {only: [asked]}, {}
        shapes, done = [g for *_, g in things], {}
        order, again = list(ways), set()
        for turn, name in enumerate(order, 1):                      # 옆 공구에 막힌 것은 뒤에 한 번 더 붙는다
            places = ways[name]
            taken = {k for ks in done.values() for k in ks}
            later = [n for n in ways if n != name and n not in done and n not in failed]
            taken |= {k for n in later for k in ways[n][0]}         # 뒤에 걸 공구의 첫 자리는 남겨 둔다
            places = [w for w in places if not set(w) & taken]
            task.check_start()
            if not places:
                failed[name] = "걸 빈 후크가 없어요"
                continue
            task.state.tell("확인 중", stores.words(name, [nos[k] for k in places[0]]))
            try:
                coming = next(((n, desk[n]) for n in order[turn:] if n not in failed), None)
                with self.laps.of(NAMES.get(name, name)):
                    done[name] = self.hang_one(name, desk[name], places, {**hung, **done}, shapes, coming)
            except Stop as why:
                if task.stuck or task.cancel.is_set() or "그만뒀" in str(why):
                    raise
                missed = "잡지 못했습니다" in str(why)         # 놓고 올라온 뒤라 다시 찍어 한 번 더 집는다
                if name not in again and (missed or isinstance(why, Blocked) and later):
                    log.info(f"{name}는 {'못 집어' if missed else '옆 공구에 막혀 있어'} 다른 것부터 하고 다시 해 봅니다.")
                    again.add(name)
                    order.append(name)
                    continue
                log.warning(f"{name}는 건너뜁니다. {why}")       # 쥐기 전에 멈춘 것이라 다음 공구로 간다
                failed[name] = str(why)
                continue
            ids = [board.order[k - 1] for k in done[name]]
            task.note(lambda: self.places.hung_unseen(name, ids, "give_task"), "건 자리")
        unseen = list(done)
        if not done:
            self.go_home()
        if done:
            task.state.tell("확인 중", "잘 걸렸는지 다시 보고 있어요.")
            task.check_start()
            with self.laps.of("확인"):
                _, now, *_ = self.photo("rack", board)
            unseen = [n for n, ks in done.items() if set(now.get(n, ())) != set(ks)]
            for name, ks in done.items():
                if name not in unseen:
                    ids = [board.order[k - 1] for k in ks]
                    task.note(lambda: self.places.hung(name, ids, "give_task"), "걸린 것")
        if upright:
            self.stood, missed = self.stand_up(upright, folder)
            failed.update(missed)
        for name in self.stood:
            task.moved(name, "책상", "꽂이", True, "잘 꽂혔는지는 못 봄")
        for name, ks in done.items():
            task.moved(name, "책상", [board.order[k - 1] for k in ks], name not in unseen, "걸렸는지 못 봄" if name in unseen else "")
        for name, why in failed.items():
            task.moved(name, "책상", "책상", False, why)
        return done, failed, unseen


def saw(board, hung, things, unsure):
    """사진에서 본 것을 places.record에 줄 (tools와 hooks, 덧붙일 말들)로 바꾼다. 확실하지 않은 후크는 확인 못 함으로 둔다."""
    tools, notes = {n: list(ks) for n, ks in hung.items()}, []
    full, doubt = {k for ks in tools.values() for k in ks}, set(unsure)
    for name, ks, _ in things:
        taken = {k for t in tools.values() for k in t}
        if name in NAMES and name not in tools and ks and not set(ks) & taken and board.sizes.get(name, {"way": "fork"})["way"] == "fork":
            tools[name] = list(ks)                               # 치수는 없어도 무엇이 어디 있는지는 안다
        elif name in NAMES:                                      # 둘로 보이거나, 겹치거나, 걸린 모양이 이상하다
            notes.append(f"{named(name, '은는')} 제대로 걸렸는지 확인하지 못했어요. 봐 주세요.")
            doubt |= set(ks) | set(tools.get(name, ()))          # 같은 공구가 두 곳이면 어느 쪽이 맞는지 모른다
        full |= set(ks)
    tools = {n: ks for n, ks in tools.items() if not set(ks) & doubt}
    number = dict(enumerate(board.order, 1))
    hooks = {i: UNKNOWN if n in doubt else FULL if n in full else EMPTY for n, i in number.items()}
    # 겹쳐 본 후크 하나 때문에 공구를 뺐으면, 그 공구의 다른 후크도 이름 없이 '있음'으로 두지 않는다
    lost = {k for ks in hung.values() if set(ks) & doubt for k in ks}
    hooks.update({number[k]: UNKNOWN for k in lost})
    return {"tools": {n: [number[k] for k in sorted(ks)] for n, ks in tools.items()}, "hooks": hooks}, list(dict.fromkeys(notes))


def report(done, failed, unseen, stood=()):
    """사람에게 할 말"""
    ko = lambda ns: ", ".join(NAMES.get(n, n) for n in ns)
    said = [f"{ko(n for n in done if n not in unseen)} 걸었어요."] if set(done) - set(unseen) else []
    if stood:
        said.append(f"{ko(stood)} 꽂이에 꽂았어요. 잘 꽂혔는지 봐 주세요.")
    if unseen:
        said.append(f"{named(unseen[-1], '은는') if len(unseen) == 1 else ko(unseen) + '는'} 걸렸는지 확인하지 못했어요. 봐 주세요.")
    said += [f"{named(n, '은는')} 못 {'꽂았' if n in stand.PLACE else '걸었'}어요: {why.rstrip('.')}." for n, why in failed.items()]
    return " ".join(said) or "책상에서 걸 공구를 찾지 못했어요."
