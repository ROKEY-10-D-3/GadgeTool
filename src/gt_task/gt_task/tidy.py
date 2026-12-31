"""책상의 공구를 알아서 다 건다: 책상과 걸이판을 찍고, 공구마다 빈 후크를 정하고, 하나씩 걸고, 다시 찍어 걸렸는지 본다.

집고 거는 일은 board_return의 것이다. 여기서는 무엇을 어디에 걸지만 정한다."""
import json
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from rclpy.logging import get_logger

from gt_control import board_take, hang, hang_run, overview, posture
from gt_control.auto_calib import forward
from gt_control.board_give import spot_tools
from gt_control.board_return import TIGHT
from gt_control.photo_eyes import NoEyes
from gt_control.robot import Stop
from gt_control.tool_pick import Blocked
from gt_control.tool_shoot import Web
from gt_task.board_cycle import Board, detect
from gt_task.places import NAMES, named
from gt_task.no_enter import NoEnter
from gt_task.tool_task import VoiceReturn

log = get_logger("give_task")
SURE = 0.5                    # 이보다 자신 있게 본 것만 공구로 친다. board_return과 같은 값
PAD = 60                      # 찾을 상자는 공구 윤곽보다 사방으로 이만큼(픽셀) 크다
SLACK = 15                    # 잡을 점이 윤곽에서 이만큼(픽셀)까지는 벗어나도 그 공구로 본다
OVERLAP = 0.5                 # 두 윤곽이 이만큼 겹치면 같은 물건을 두 번 본 것이다
EDGE = 3                      # 사진 끝에서 이만큼(픽셀) 안에 닿으면 잘린 것이다
TRIES = 4                     # 공구 하나에 써 볼 자리 수. 길 계산이 오래 걸린다


# 먼저 걸어 볼 자리. DB의 정한 자리보다 앞선다. 검은 몽키는 사람이 맞춰 둔 후크(8번)에 건다.
# 파란 몽키는 5, 6, 8번에만 팔이 닿고 5, 6번은 서로 붙어 있어 한 곳만 쓴다. 7번에 닿는 것은 렌치뿐이다(계산)
FIRST = {"hammer": [[3, 4]], "wrench": [[7], [8], [5], [6]], "monkey_wrench": [[8], [6]], "monkey_wrench_blue": [[6], [8]]}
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


class Look(NoEnter, overview.Overview):
    """책상과 걸이판 사진. 처음 한 번만 묻는다."""
    begun, home_first = False, True
    watch_path = False                                      # 길은 늘 비워 둔다(12-30 사용자 결정)

    def ask(self, text, note):
        if self.begun and "시작하려면" in text:
            return ""
        return super().ask(text, note)


class Tidy(NoEnter, VoiceReturn):
    """책상의 여러 공구 가운데 outline의 것을 집어, places에서 길이 나오는 첫 자리에 건다."""
    outline, places, args, things, numbers = None, (), (), (), None
    home_first = True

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


def desk_tools(folder, rows=None):
    """책상 사진에서 ({공구: 윤곽}, 두 개 이상 보인 공구들)"""
    view = json.loads((Path(folder) / "views.json").read_text())["views"][0]
    image = cv2.imread(str(Path(folder) / f"{view['name']}.png"))
    if image is None:
        raise Stop("책상 사진을 읽지 못했습니다.")

    def area(p):
        mask = np.zeros(image.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.int32(p)], 1)
        return mask.astype(bool)

    def cut(p):
        """사진 가장자리에 잘린 것. 책상 밖에 놓인 물건이라 집을 수 없다"""
        return bool((np.min(p, 0) < EDGE).any() or (np.max(p, 0) > np.array(image.shape[1::-1]) - 1 - EDGE).any())
    seen, found, many = [], {}, set()
    for d in sorted(detect(image) if rows is None else rows, key=lambda d: -d["conf"]):
        if d["conf"] < SURE:
            continue
        mask, name = area(d["outline"]), d["name"].removesuffix("(바로)")
        if not mask.any() or any((mask & m).sum() > OVERLAP * min(mask.sum(), m.sum()) for m in seen):
            continue                                             # 바로 본 사진과 돌려 본 사진에서 두 번 나온다
        seen.append(mask)
        if name in found and cut(d["outline"]):
            continue
        if name in found and not cut(found[name]):
            many.add(name)
            continue
        found[name] = d["outline"]
    return {n: p for n, p in found.items() if n not in many}, sorted(many)


def box(outline, shape=(720, 1280)):
    """공구 하나만 들어가는 찾을 상자 (x, y, 너비, 높이)"""
    a = np.clip(np.min(outline, 0) - PAD, 0, None).astype(int)
    b = np.minimum(np.max(outline, 0) + PAD, shape[::-1]).astype(int)
    return (*a.tolist(), *(b - a).tolist())


def tuned_hook(board, tool):
    """사람이 1mm씩 맞춰 둔 후크의 번호. 없으면 None"""
    name = board.sizes[tool].get("nudge_hook")
    return next((k for k, i in enumerate(board.order, 1) if board.hooks[i]["shape"][0] == name), None)


def no_room(board, tool, quiet):
    if not quiet or board.sizes[tool].get("shape") not in TIGHT:
        return "걸 빈 후크가 없어요"
    n = tuned_hook(board, tool)
    return f"{n}번 후크가 비어 있어야 해요" if n else "걸 자리를 아직 한 번도 맞추지 않았어요"


def options(tool, board, scene, free, homes, quiet=False):
    """이 공구를 걸어 볼 빈 자리들. 정한 자리, 전에 사람이 맞춰 둔 후크, 나머지 순서"""
    size, n = board.sizes[tool], len(board.order)
    every = [[i, i + 1] for i in range(1, n)] if size["way"] == "head" else [[i] for i in range(1, n + 1)]
    number = {i: k for k, i in enumerate(board.order, 1)}
    home = FIRST.get(tool) or [sorted(number[i] for i in homes.get(tool, ()) if i in number)]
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

    def connect(self, move):
        move.tell, move.cancel = self.task.state.tell, self.task.cancel
        move.confirm, move.begun = self.task.confirm, self.begun
        move.quick = self.task.quick
        move.quiet, move.told = self.task.quiet, self.begun      # 알리는 것도 처음 한 번만
        if board_take.no_window():
            move.web = Web(move.ros.node)
        return move

    def photo(self, area, board):
        """(사진 폴더, 걸린 공구 {이름: 번호}, 치수 없는 것들, 모르는 후크)"""
        with closing(Look(self.cfg)) as look:
            self.connect(look)
            look.plan_text = "책상과 걸이판을 찍고, 책상의 공구를 하나씩 빈 후크에 겁니다. 로봇이 멈출 때까지 가까이 오지 마세요."
            with self.task.using(look):
                folder = look.run(area)
            if not folder:
                raise Stop("터미널에서 그만뒀습니다.")
        self.begun = True
        self.task.state.tell("확인 중", "사진에서 공구를 찾고 있어요.")
        try:
            _, known, things, unsure = spot_tools(Path(folder), board, None)
        except NoEyes as e:
            raise Stop(f"공구를 알아보는 모델을 쓸 수 없습니다. {e}") from e
        log.info(f"걸이판: {dict(known)}, 치수 없는 것 {[t[:2] for t in things]}, 모르는 후크 {unsure}")
        return Path(folder), dict(known), things, unsure

    def hang_one(self, name, outline, places, hung, things):
        """걸고 돌아온 번호들. 쥐거나 걸다가 멈추면 task가 잠긴다."""
        with closing(Tidy(self.cfg)) as move:
            self.connect(move)
            move.name, move.outline, move.places, move.things = name, outline, places, things
            move.args = self.scene, list(hung.items())
            move.go, move.roi, move.widen = self.task.go, box(outline), False
            move.setup(name, places[0], *move.args)
            try:
                with self.task.using(move):
                    if move.run() is not True:
                        raise Stop("터미널에서 그만뒀습니다.")
            finally:
                if move.engaged:
                    self.task.note(lambda: self.places.lost(name, []), "옮기다 멈춘 것")
            return move.numbers

    def run(self, only=""):
        """(건 공구들, 못 건 공구 {이름: 까닭}, 걸렸는지 못 본 공구들)"""
        task, board = self.task, Board(self.scene)
        homes = self.places.state()["homes"]
        folder, hung, things, unsure = self.photo("all", board)
        try:
            desk, many = desk_tools(folder)
        except NoEyes as e:
            raise Stop(f"공구를 알아보는 모델을 쓸 수 없습니다. {e}") from e
        log.info(f"책상: {', '.join(desk) or '없음'}" + (f", 두 개 이상 {many}" if many else ""))
        if only:
            if only not in desk:
                raise Stop(f"책상에서 {named(only, '을를')} 하나만 찾지 못했어요.")
            desk = {only: desk[only]}
            many = []
        failed = {n: "두 개 이상 보여요" for n in many}
        ready = [n for n in desk if board.sizes.get(n, {"way": "fork"})["way"] != "fork"]
        failed.update({n: "아직 걸지 못하는 공구예요" for n in desk if n not in ready})
        used = {k for ks in hung.values() for k in ks} | {k for _, ks, _ in things for k in ks} | set(unsure)
        ways, full = assign(ready, board, self.scene, set(range(1, len(board.order) + 1)) - used, homes, task.quiet)
        failed.update({n: no_room(board, n, task.quiet) for n in full})
        shapes, done = [g for *_, g in things], {}
        order, again = list(ways), set()
        for name in order:                                          # 옆 공구에 막힌 것은 뒤에 한 번 더 붙는다
            places = ways[name]
            taken = {k for ks in done.values() for k in ks}
            later = [n for n in ways if n != name and n not in done and n not in failed]
            taken |= {k for n in later for k in ways[n][0]}         # 뒤에 걸 공구의 첫 자리는 남겨 둔다
            places = [w for w in places if not set(w) & taken]
            task.check_start()
            if not places:
                failed[name] = "걸 빈 후크가 없어요"
                continue
            task.state.tell("확인 중", f"{named(name, '을를')} 걸 준비를 하고 있어요.")
            try:
                done[name] = self.hang_one(name, desk[name], places, {**hung, **done}, shapes)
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
        if done:
            task.state.tell("확인 중", "잘 걸렸는지 다시 보고 있어요.")
            task.check_start()
            _, now, *_ = self.photo("rack", board)
            unseen = [n for n, ks in done.items() if set(now.get(n, ())) != set(ks)]
            for name, ks in done.items():
                if name not in unseen:
                    ids = [board.order[k - 1] for k in ks]
                    task.note(lambda: self.places.hung(name, ids, "give_task"), "걸린 것")
        for name, ks in done.items():
            task.moved(name, "책상", [board.order[k - 1] for k in ks], name not in unseen, "걸렸는지 못 봄" if name in unseen else "")
        for name, why in failed.items():
            task.moved(name, "책상", "책상", False, why)
        return done, failed, unseen


def report(done, failed, unseen):
    """사람에게 할 말"""
    ko = lambda ns: ", ".join(NAMES.get(n, n) for n in ns)
    said = [f"{ko(n for n in done if n not in unseen)} 걸었어요."] if set(done) - set(unseen) else []
    if unseen:
        said.append(f"{named(unseen[-1], '은는') if len(unseen) == 1 else ko(unseen) + '는'} 걸렸는지 확인하지 못했어요. 봐 주세요.")
    said += [f"{named(n, '은는')} 못 걸었어요: {why.rstrip('.')}." for n, why in failed.items()]
    return " ".join(said) or "책상에서 걸 공구를 찾지 못했어요."
