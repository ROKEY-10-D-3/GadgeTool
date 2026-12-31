"""걸이판에서 공구를 찾아 빼서 책상에 놓고, 다시 찾아 같은 후크에 건다."""
import argparse
from contextlib import ExitStack, closing, contextmanager, nullcontext
import json
from pathlib import Path
import signal

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_control.common import settings
from gt_control.rack import hang, hang_run, overview
from gt_control.rack.board_look import Look
from gt_control.rack.board_return import GRIP, Return
from gt_control.common.posture import candidates
from gt_control.rack.board_take import SPOT, lying, no_window
from gt_control.common.photo_eyes import NoEyes, ToolEyes
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.common.space import between
from gt_control.pick.tool_pick import ABOVE, look_pose
from gt_control.common.tool_shoot import HOME, TIP, Web
from gt_vision.hung_where import find

log = get_logger("board_cycle")


def version(scene):
    return *((Path(scene) / f).read_bytes() for f in ("hooks.json", "scene.json")), hang.stamp(scene)


class Board:
    """사진 판정에는 DB가 필요 없다."""
    def __init__(self, scene):
        self.scene, self.version = scene, version(scene)
        self.rack, self.sizes = hang.load(scene)
        hooks, layout = map(json.loads, self.version[:2])
        self.holes = [h["xyz"] for h in layout["holes"]["list"]]
        rows = zip(hooks["hooks"], self.rack.hooks, strict=True)
        self.hooks = {}
        for h, shape in sorted(rows, key=lambda pair: (pair[0]["row"], pair[0]["cols"])):
            a, b = h["cols"]
            self.hooks[f"r{h['row']}c{a}-{b}"] = dict(shape=shape, row=h["row"], cols=h["cols"])
        self.order = list(self.hooks)
        self.verify()

    def verify(self):
        if version(self.scene) != self.version:
            raise Stop("촬영 때와 걸이판 지도가 다릅니다.")


def detect(image, eyes=None):
    """eyes를 주면 켜 둔 모델을 쓰고 끄지 않는다."""
    rows = []
    with closing(ToolEyes()) if eyes is None else nullcontext(eyes) as eyes:
        for turned, photo in ((False, image), (True, overview.upright(image))):
            for name, score, p in eyes.see(photo):
                if len(p) < 3:
                    continue
                if turned:
                    p = np.stack(overview.original_pixel(*p.T, image.shape), 1)
                rows.append(dict(name=name, conf=score, outline=p))
    return rows


def locate(folder, board, tools):
    data = json.loads((folder / "views.json").read_text())
    view = data["views"][-1]       # overview all은 책상 다음에 걸이판을 찍는다
    name, K = view["name"], np.array(data["K"])
    image = cv2.imread(str(folder / f"{name}.png"))
    depth = cv2.imread(str(folder / f"{name}_depth.png"), -1)
    if image is None or depth is None or image.shape[:2] != depth.shape:
        raise Stop("걸이판 사진과 깊이 영상을 확인하세요.")
    overview.check_hooks(np.array(view["camera"]), K, depth.shape)
    rows = json.loads(tools.read_text()) if tools else {name: detect(image)}
    found, scores = find(rows, view, image, depth, K, board)
    log.info(f"사진에서 찾은 후크 {found}, 점수 {scores}")
    (folder / "found.json").write_text(json.dumps(dict(tools=found, scores=scores), indent=2))
    return found


def compare(board, found):
    """DB의 번호는 바뀔 수 있어 후크 id로 대조한다. sync는 쓰기라 부르지 않는다."""
    try:
        from gt_task.places import EMPTY, FULL, PlaceError, Places
    except ImportError as e:
        log.warning(f"DB를 읽지 못해 사진만 씁니다. {e}")
        return
    try:
        state = Places(board=board).state()
    except (PlaceError, OSError) as e:
        log.warning(f"DB를 읽지 못해 사진만 씁니다. {e}")
        return
    current = {}
    for hook in state["hooks"]:
        for item in hook["tools"]:
            current.setdefault(item["tool"], []).append(hook["id"])
        if hook["state"] == FULL and not hook["tools"]:
            raise Stop(f"DB 후크 id {hook['id']}에 이름 모를 공구가 있습니다. 사진 번호 {found}")
        if hook["state"] == EMPTY and hook["id"] in board.order:
            n = board.order.index(hook["id"]) + 1
            for name, numbers in found.items():
                if n in numbers:
                    raise Stop(f"DB 후크 id {hook['id']}는 비어 있고 사진 {n}번에는 {name}가 있습니다.")
    for item in state["lying"]:
        if item["tool"] in found:
            raise Stop(f"{item['tool']}: DB {item['place']}, 사진 번호 {found[item['tool']]}")
    for name in found.keys() & set(state.get("lost", [])):
        raise Stop(f"{name}: DB의 자리가 사라졌습니다. 사진 번호 {found[name]}")
    for name in found.keys() | current.keys():
        photo = [board.order[n - 1] for n in found.get(name, [])]
        for label, ids in (("걸린 곳", current.get(name)), ("정한 자리", state["homes"].get(name) if photo else None)):
            if ids and set(ids) != set(photo):
                raise Stop(f"{name}: DB {label} 후크 id {ids}, 사진 번호 {found.get(name, [])} (id {photo})")


class WatchGrip:
    lost = False

    def check_held(self):
        try:
            super().check_held()
        except Exception:
            self.lost = True
            raise


class Pull(WatchGrip, Look):
    place = "걸이"

    def check(self):
        self.board.verify()   # Look은 잰 뒤에 지도를 다시 읽는다
        return super().check()

    def open_hand(self):
        placing = self.held is not None
        if placing:
            self.place = "손 또는 책상"
        super().open_hand()
        if placing:
            self.place = "책상"


class PutBack(WatchGrip, Return):
    place = "책상"

    def setup(self, *args):
        super().setup(*args)
        self.table_grip()

    def hang_up(self):
        self.place = "손 또는 걸이"   # Return은 손가락을 벌리기 직전에 held를 지운다
        super().hang_up()
        self.place = "걸림 미확인"

    def follow(self, path, note, *speed):
        if self.held is None:         # 놓고 빠지는 길
            self.place = "걸림 미확인"
        super().follow(path, note, *speed)

    def close(self):
        with ExitStack() as stack:
            stack.callback(super().close)
            if self.eyes:
                stack.callback(self.eyes.close)
            if hasattr(self, "rg"):
                self.rg.client.close()


@contextmanager
def connected(p, remote=False):
    """Take는 begin에서 직접 화면을 연다."""
    with closing(p):
        if remote:
            p.web = Web(p.ros.node)
        yield p


def preview(p, args):
    path = between(HOME, overview.RACK)
    if any(hang.cramped(q, p.wide, p.rack, p.table, p.sticks, p.hung) for q in path):
        raise Stop("걸이판 촬영 경로에 여유가 없습니다.")
    log.info("홈포즈 → 걸이판 촬영 → 홈포즈")
    p.preview()
    q = look_pose()
    p.clear_path(between(HOME, q), [p.release], [*p.others, lying(p.tool, p.spot, p.table)])
    back = ReturnPlan(p, args)
    back.plan(q, p.spot)


class ReturnPlan(Return):
    """책상 사진 대신 놓은 자리와 등록 치수를 써서 Return.can_hang로 걸고 돌아오는 길을 본다."""
    def __init__(self, p, args):
        self.cfg, self.table = p.cfg, p.table
        self.setup(*args)

    def plan(self, q, spot):
        x, y, yaw = spot
        # hang_run.grab은 100mm만 들고 바닥 여유가 고정이다. Return과 같은 높이로 본다.
        dist = self.hole["grip"] if self.hole else GRIP
        a = np.radians(yaw)
        point = [x, y] - dist * np.array([np.cos(a), np.sin(a)])
        center = [x, y, self.table + self.tool["thick"] / 2]
        got = self.table_grip()
        if got is None:
            raise Stop("책상에서 다시 잡기에는 너무 얇습니다.")
        ways = candidates(*point, yaw + 90, self.table, q, (0,), got[0] - TIP - self.table, ABOVE)
        rods = hang.rods(self.rack)
        for self.lean in hang.leans(self.tool, self.hooks):
            for self.camera_up in (False, True):
                for _, _, above, down, why in ways:
                    if why or not self.can_hang(above, down, center, self.tool):
                        continue
                    if any(hang.cramped(j, self.wide, self.rack, self.table, rods, self.others)
                           for j in between(q, above)):
                        continue
                    hang_run.straight(above, down)
                    log.info(f"책상에서 다시 잡기 {point}mm, 들기 {ABOVE}mm, 높임 {self.high}mm")
                    goals = {"공구 위로": above, "내려가 집기": down, "들기": above}
                    goals.update((s.name, s.q) for s in self.steps)
                    goals["홈포즈로"] = self.back[-1]
                    for name, goal in goals.items():
                        log.info(f"{name}: {np.round(goal, 1).tolist()}도")
                    return
        raise Stop("책상에서 다시 집어 걸 수 있는 길이 없습니다.")


def cycle(name, spot=SPOT, photo=None, tools=None, step=False):
    stage, place, p = "걸이판 촬영", "걸이 여부 미확인", None
    try:
        cfg, scene = settings.load(), hang_run.scene_dir()
        if not Path(scene).is_dir():
            scene = overview.get_package_share_path("gt_control") / "scene"
        board = Board(scene)
        if photo is None:
            with connected(overview.Overview(cfg), no_window()) as scan:
                scan.plan_text = f"걸이판을 찍고, {name} 공구를 찾고, 빼서 책상에 놓고, 같은 자리에 다시 겁니다."
                folder = scan.run("rack")
                if not folder:
                    raise Stop("촬영을 그만뒀습니다.")
                photo_dir = Path(folder)
        else:
            photo_dir = photo
        stage = "후크 찾기"
        found = locate(photo_dir, board, tools)
        if name not in found:
            raise Stop(f"{name}를 찾지 못했습니다.")
        place = f"걸이 {found[name]}"
        for tool, numbers in found.items():
            if tool not in board.sizes:
                raise Stop(f"{tool} 치수가 없습니다.")
            if board.sizes[tool]["way"] == "hole":
                if len(numbers) != 1:
                    raise Stop(f"{tool}는 후크 하나가 필요합니다.")
            else:
                if len(numbers) != 2 or abs(numbers[0] - numbers[1]) != 1:
                    raise Stop(f"{tool}는 이웃한 후크 두 개가 필요합니다.")
                a, b = [board.hooks[board.order[n - 1]]["shape"][1] for n in numbers]
                if abs((a - b) @ board.rack.u) > 5:
                    raise Stop(f"{tool} 후크 높이가 다릅니다.")
        if photo is None:
            compare(board, found)
        else:
            log.info("check는 DB에 연결하지 않고 사진만 씁니다.")
        hung = [(t, ns) for t, ns in found.items() if t != name]
        args = name, found[name], scene, hung
        log.info(f"{name}: 사진 후크 {found[name]} → 책상 {spot} → 같은 후크")
        stage = "재서 빼고 책상에 놓기"
        board.verify()
        with connected(Pull(cfg)) as p:
            p.board = board
            p.pull, p.remote = True, no_window()
            p.setup(*args, spot)
            board.verify()
            if photo is not None:
                return preview(p, args)
            p.go, p.begun = not step, True
            p.check_stop()
            if not p.run():
                raise Stop("빼기를 그만뒀습니다.")
        stage, place, p = "다시 찾아 걸기", "책상", None
        board.verify()
        with connected(PutBack(cfg), no_window()) as p:
            p.setup(*args)
            board.verify()
            if p.hole:
                try:
                    p.eyes = ToolEyes()
                except NoEyes as e:
                    log.warning(f"{e}. 구멍 크기만 보고 고릅니다.")
            p.go, p.begun = not step, True
            p.check_stop()
            if not p.run():
                raise Stop("걸기를 그만뒀습니다.")
            log.warning(f"{name}: 같은 후크에 놓았습니다. 걸렸는지는 확인하지 못했습니다.")
    except (Exception, KeyboardInterrupt) as e:
        if p is not None:
            place = "손" if p.held is not None else p.place
            if p.place == "손 또는 책상":
                place = p.place
            if p.lost:
                place = "위치 미확인(놓쳤을 수 있음)"
        raise Stop(f"{stage} 중 멈춤. {name} 마지막 위치: {place}. {e}") from e


def main():
    parser = argparse.ArgumentParser(prog="board_cycle", description=__doc__, allow_abbrev=False)
    parser.add_argument("what", choices=("check", "run"))
    parser.add_argument("tool")
    parser.add_argument("--spot", nargs=3, type=float, default=SPOT, metavar=("X", "Y", "YAW"))
    parser.add_argument("--step", action="store_true", help="단계마다 Enter로 확인")
    parser.add_argument("--photo", type=Path)
    parser.add_argument("--tools", type=Path)
    a = parser.parse_args()
    if a.what == "check" and not a.photo:
        parser.error("check에는 --photo 사진폴더가 필요합니다.")
    if a.what == "run" and (a.photo or a.tools):
        parser.error("저장한 사진과 --tools는 check에서만 씁니다.")
    for k in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(k, signal.default_int_handler)
    cycle(a.tool, a.spot, a.photo, a.tools, a.step)


def cli():
    start(main)
