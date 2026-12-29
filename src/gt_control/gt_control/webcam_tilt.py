#!/usr/bin/env python3
"""
tool_tilt처럼 공구를 들되, 옆모습이 웹캠에 보이게 손목을 돌려 토크와 함께 웹캠으로도 기울기를 잰다. 로봇이 움직인다.

  python3 -m gt_control.webcam_tilt check                              잡을 곳과 돌릴 각만 본다. 로봇은 움직이지 않는다
  robot-run python3 -m gt_control.webcam_tilt run 1 --tool hammer      한 번 들어 본다. 옵션은 tool_tilt와 같다(--click은 빼고)

순서: 잡기 -> 3mm만 띄워 옆모습이 보이게 돌리기 -> 40mm 들기 -> 재기 -> 공중에서 180도 돌려 또 재기 -> 되돌려 내려놓기
-> 빈손으로 같은 자세에서 재기. 들고 있는 채로 옆모습 쪽으로 돌리지 않는다. 공구는 돌린 방향 그대로 놓인다.
들고 나서 놓치거나 멈추면 그때까지의 웹캠 사진과 잰 값을 docs/devlog/files/날짜-시각-tilt-이름-failed/ 에 남긴다.
토크의 판단은 tool_tilt와 같고, 웹캠의 판단은 옆에 적어 견준다. 웹캠은 webcam_calibration으로 맞춰 두어야 한다.
먼저 docker start yolo-detection을 하고, 웹캠을 쓰는 다른 창(webcam_look, ffplay)은 끈다. 저장소 맨 위 폴더에서 실행한다.
"""
import csv
import json
import os
import signal
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from gt_vision.coordinate_transform import BadCalibration, Webcam
from gt_vision.webcam_tool import tilt, turn_to_side
from rclpy.logging import get_logger

from gt_control import grip, settings, torque_log
from gt_control.posture import LIMIT, problem
from gt_control.robot import Stop
from gt_control.ruler_hover import start
from gt_control.tool_balance import Balance
from gt_control.tool_pick import LOWEST, WHOLE
from gt_control.tool_shoot import TIP, Web
from gt_control.tool_tilt import PHASES, SIDES, TURNED, UNSEEN, Points, Tilt, parse, turn_way
from gt_control.webcam_calibration import Cam
from gt_control.webcam_look import Yolo, around

log = get_logger("webcam_tilt")

SHOTS, ENOUGH = 7, 4          # 찍는 장수와, 그 가운데 공구를 찾아야 하는 장수
FLOOR_SPIN = 15.0             # 바닥 가까이에서 손목을 돌리는 속도(도/초). 끝이 바닥에 스쳐도 손끝에서 돌지 않게 공중(30)보다 느리게. 임시값
HOVER = 3.0                   # 옆모습 쪽으로 돌리기 전에 띄우는 높이(mm). 2026-12-29 바닥에 댄 채 돌리다 손끝에서 돌아가 놓쳤다
NEAR = 60.0                   # 잡은 곳에서 이보다 먼(픽셀) 것은 다른 공구로 본다
CLOSE_UP = 180                # 기록으로 남기는 사진의 절반 크기(픽셀). 공개 저장소에 올리므로 사람이 있는 둘레는 자른다
TILTED, AGREE = 3.0, 8.0      # 기울기가 이보다 작으면(도) 수평으로 보고, 두 번 잰 것이 이보다 다르면 믿지 않는다


def side_turns(q, turn):
    """옆모습이 보이게 turn도(위에서 보아 반시계가 +) 돌린 뒤 다시 180도 돌리는 J6의 두 이동량과, J6이 +로 돌 때의 방향.
    관절 범위 안에서 가장 적게 도는 것부터. 반대쪽 옆모습도 같으므로 180도 다른 것도 고른다."""
    way = turn_way(q) * (-1 if q[5] > 0 else 1)
    first = turn * way
    out = [(a, b) for a in (first, first - 180 if first > 0 else first + 180) for b in (180.0, -180.0)
           if max(abs(q[5] + a), abs(q[5] + a + b)) <= LIMIT[5] + 1e-6]
    return sorted(out, key=lambda t: (np.ptp([0, t[0], sum(t)]), abs(t[0]))), way


def see_side(looks):
    """돌리기 전과 뒤에 웹캠으로 본 기울기(화살표 쪽이 올라가면 +)로 무거운 쪽을 정한다. (1 화살표 쪽, -1 반대쪽, 0 모름, 평균, 까닭)
    180도 돌리면 화면에서의 일정한 오차는 부호가 바뀌므로 평균에서 빠진다."""
    a, b = (looks.get(k, (None, "재지 않음")) for k in ("held", "held" + TURNED))
    if a[0] is None or b[0] is None:
        return 0, None, a[1] or b[1]
    mean = (a[0] + b[0]) / 2
    if abs(a[0] - b[0]) > AGREE:
        return 0, mean, "두 번 잰 기울기가 서로 다름"
    if abs(mean) < TILTED:
        return 0, mean, "거의 수평"
    return (-1 if mean > 0 else 1), mean, ""


class LiveCam:
    """웹캠을 뒤에서 계속 읽어 최신 영상을 들고 있는다. 화면에 늘 보여 주면서 재기에도 쓴다.
    read()는 앞서 준 것보다 새 영상을, fresh()는 부른 뒤에 찍힌 영상을 준다."""

    def __init__(self):
        self.cam, self.img, self.n, self.error, self.done = Cam(), None, 0, None, False
        self.new = threading.Condition()
        self.given = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.done:
            try:
                img = self.cam.read()
            except Stop as e:
                with self.new:
                    self.error = e
                    self.new.notify_all()
                time.sleep(0.5)
                continue
            with self.new:
                self.img, self.n, self.error = img, self.n + 1, None
                self.new.notify_all()

    def _after(self, n):
        with self.new:
            if not self.new.wait_for(lambda: self.n > n or self.error, timeout=3.0) or self.n <= n:
                raise self.error or Stop("웹캠 영상이 오지 않습니다.")
            self.given = self.n
            return self.img.copy()

    def read(self):
        return self._after(self.given)

    def fresh(self):
        return self._after(self.n + 1)                       # 부르는 사이에 찍히던 영상은 버린다

    def latest(self):
        with self.new:
            return None if self.img is None else self.img.copy()

    def close(self):
        self.done = True
        self.thread.join(timeout=2.0)                        # 읽는 도중에 닫지 않는다
        self.cam.close()


class SideEye:
    def __init__(self):
        """팔이 움직이기 전에 웹캠과 YOLO를 켜고 한 번 돌려 둔다."""
        self.cam = self.yolo = None
        try:
            self.webcam = Webcam.load()
            around(self.webcam, 400.0)                       # 맞춘 값이 모자라면 여기서 멈춘다
            self.cam, self.yolo = LiveCam(), Yolo()
            self.yolo.find(self.cam.fresh(), wait=60.0)
        except BaseException as e:
            self.close()
            if isinstance(e, BadCalibration):
                raise Stop(str(e)) from None
            raise

    def turn(self, heading, x, y):
        """옆모습이 보이려면 위에서 보아 반시계로 돌릴 각"""
        return turn_to_side(heading, x, y, self.webcam)

    def look(self, x, y, z, heading):
        """(기운 각 또는 None, 사진 또는 None, 까닭). (x, y, z)를 잡아 heading을 향한 공구. +면 heading 쪽 끝이 올라간 것이다.
        공구를 들고 있을 때 부르므로, 웹캠이 말썽이어도 멈추지 않고 못 쟀다고만 한다."""
        try:
            grip = self.webcam.to_pixel([[x, y]], z)[0]
            box, found, picture = around(self.webcam, x), [], None
            self.cam.fresh()
            for _ in range(SHOTS):
                img = self.cam.read()
                tools = [(abs(min(0.0, cv2.pointPolygonTest(t["outline"].astype(np.float32), tuple(map(float, grip)), True))), i, t)
                         for i, t in enumerate(self.yolo.find(img, box, wait=3.0))]
                far, _, tool = min(tools, default=(np.inf, 0, None))
                got = tilt(tool["outline"], self.webcam, x, y, heading) if far < NEAR else None
                if got:
                    found.append(got.degrees)
                    cv2.polylines(img, [tool["outline"].astype(np.int32)], True, (0, 210, 0), 1)
                if got or picture is None:
                    picture = img
            u, v = (int(np.clip(c, CLOSE_UP, n - CLOSE_UP)) for c, n in zip(grip, self.webcam.size))
            picture = picture[v - CLOSE_UP:v + CLOSE_UP, u - CLOSE_UP:u + CLOSE_UP]
            if len(found) < ENOUGH:
                return None, picture, f"웹캠에서 공구를 {SHOTS}장 가운데 {len(found)}장에서만 찾음"
            return float(np.median(found)), picture, ""
        except (Stop, BadCalibration, cv2.error) as e:
            log.warning(f"웹캠으로 재지 못했습니다: {e}")
            return None, None, str(e)

    def close(self):
        for part in (self.yolo, self.cam):
            if part:
                part.close()


class Side:
    """Tilt나 Points 앞에 끼워 쓴다. 바꾸는 것은 재는 자세와 기록뿐이고, 이동과 감시와 정지는 그대로다."""
    side_eye = None
    turns = None              # J6을 돌릴 두 이동량. 앞의 것은 잡은 채 바닥에서, 뒤의 것(180도)은 들고 공중에서 돈다
    floor_turned = 0.0        # 이번에 공구를 바닥에서 돌린 각(도, 위에서 보아 반시계가 +). 공구는 그 방향 그대로 놓인다

    def connect_gripper(self):
        super().connect_gripper()
        log.info("웹캠과 YOLO를 켭니다.")
        self.side_eye = SideEye()

    def close(self):
        if self.side_eye:
            self.side_eye.close()
        super().close()

    def show(self, text, marks=(), draw=None):
        """손목 카메라 화면 오른쪽에 웹캠 화면을 붙여 보인다. 화면에만 보이고 기록 사진에는 넣지 않는다."""
        self.live = True
        try:
            return super().show(text, marks, draw)
        finally:
            self.live = False

    def paint(self, img):
        img = super().paint(img)
        cam = getattr(self.side_eye, "cam", None)
        side = cam.latest() if getattr(self, "live", False) and hasattr(cam, "latest") else None
        if side is None:
            return img
        h = img.shape[0]
        side = cv2.resize(side, (round(side.shape[1] * h / side.shape[0]), h))
        cv2.putText(side, "webcam", (12, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        return np.hstack([img, side])

    def once(self):
        self.looks, self.pictures, self.rows, self.saved, self.floor_turned = {}, {}, {}, None, 0.0
        when, why = datetime.now().strftime("%Y-%m-%d %H:%M:%S"), ""
        try:
            ok, why = super().once()
            self.turned_reference()
            return ok, why
        except BaseException as e:
            why = str(e) or type(e).__name__
            raise
        finally:
            if self.saved is None and (self.pictures or self.rows):
                try:
                    self.keep(when, why)
                except Exception as e:                       # 기록을 못 해도 멈춘 까닭을 가리지 않는다
                    log.warning(f"실패한 기록을 남기지 못했습니다: {e}")

    def fits(self, above, down):
        """옆모습이 보이게 돌리고 또 180도 돌릴 수 있으면 그 이동량을 정해 둔다."""
        g = self.found.grasp
        plans, way = side_turns(down, self.side_eye.turn(g.handle_deg, *g.point))
        for first, second in plans:
            low, high = min(0, first, first + second), max(0, first, first + second)
            if any(problem(q + [0, 0, 0, 0, 0, d], self.table) for q in (above, down) for d in np.linspace(low, high, 10)):
                continue
            floor = self.sweep_blocked(way, (min(0, first), max(0, first)), LOWEST)    # 조금만 띄워 돌므로 낮은 물건에도 닿는다
            if floor and floor != UNSEEN:
                floor = floor.replace("들고 돌릴 때", "바닥 가까이에서 돌릴 때")
            self.no_turn = floor or self.sweep_blocked(way, (low, high))
            if self.checking and self.no_turn == UNSEEN:     # check는 run보다 낮은 데서 볼 때가 많다
                self.no_turn = ""
                log.info("공구가 돌 자리가 이 화면에는 다 보이지 않습니다. run은 더 위에서 다시 확인합니다.")
            if not self.no_turn:
                self.turns, self.yawed = (first, second), first * way
                log.info(f"잡고 {HOVER:.0f}mm만 띄워 손목을 {self.yawed:+.0f}도 돌려 웹캠에 옆모습을 보이고, 든 뒤 180도 더 돌립니다.")
                return True
        return False

    def turn_on_floor(self):
        """들기 전에 HOVER만 띄워 옆모습이 웹캠에 보이게 돌린다. 바닥에 댄 채 돌리면 마찰로 공구가 손끝에서 돌아간다.
        내려놓은 뒤 되돌리지는 않는다."""
        first = self.turns[0]
        if abs(first) > 0.5:
            self.line(self.z + HOVER, f"이동: {HOVER:.0f}mm 띄우기")
            self.spin(self.robot.posj() + [0, 0, 0, 0, 0, first], "이동: 띄운 채 옆모습이 보이게 돌리기", FLOOR_SPIN)
            self.floor_turned = self.yawed

    def turned_reference(self):
        """공구를 돌린 채 놓았으니, 다음에 잡을 때 '공구가 옮겨졌는지' 견줄 기준(axis, middle)도 그만큼 돌려 둔다.
        잡은 곳을 가운데로 돌았으므로 공구의 가운데도 잡은 곳 둘레로 돈다."""
        if not self.floor_turned or getattr(self, "axis", None) is None:
            return
        a, grip_at = np.radians(self.floor_turned), np.array(self.found.grasp.point)
        self.axis = (self.axis + self.floor_turned) % 360
        self.middle = tuple(grip_at + np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) @ (np.array(self.middle) - grip_at))

    def both(self, rows, key):
        """옆모습이 웹캠에 보이는 방향에서 재고, 거기서 180도 돌려 또 재고, 처음으로 되돌아온다.
        공구는 들기 전에 바닥에서 돌려 두었고, 그 방향 그대로 놓았으므로 빈손도 같은 자세에서 잰다."""
        self.rows = rows                                     # 도중에 놓쳐도 그때까지 잰 것을 남긴다
        here, second = self.robot.posj(), self.turns[1]
        for turned, by in (("", 0.0), (TURNED, second)):
            if turned:
                self.spin(here + [0, 0, 0, 0, 0, by], "이동: 손목 180도 돌리기")
            rows[key + turned] = self.measure(f"재는 중: {PHASES[key]}{', 돌림' if turned else ''}")
            if key == "held":
                self.see(turned)
        self.spin(here, "이동: 손목 되돌리기")

    def webcam_angles(self):
        """돌리기 전과 180도 돌린 뒤 웹캠으로 본 기울기(도, 화살표 쪽이 올라가면 +). 못 쟀으면 None"""
        return tuple(getattr(self, "looks", {}).get(k, (None, ""))[0] for k in ("held", "held" + TURNED))

    def see(self, turned):
        self.check_held()
        x, y, z = self.robot.posx()[:3]
        heading = self.found.grasp.handle_deg + self.yawed + (180 if turned else 0)
        deg, self.pictures["webcam" + turned], why = self.side_eye.look(x, y, z - TIP, heading)
        self.looks["held" + turned] = deg, why
        self.check_held()
        log.info("웹캠으로 본 기울기: " + (f"{deg:+.1f}도 (화살표 쪽이 올라가면 +)" if deg is not None else f"못 잼, {why}"))

    def conclude(self, when, rows, width):
        answer = super().conclude(when, rows, width)
        self.record()
        return answer

    def record(self):
        """tool_tilt가 저장한 기록에 웹캠의 결과를 더한다."""
        file, text = self.saved / "meta.json", self.saved / "result.md"
        meta = json.loads(file.read_text(encoding="utf-8"))
        meta["webcam"], lines = self.webcam_result(meta["head"], meta["side"])
        file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        old = text.read_text(encoding="utf-8").replace("관절 토크만 썼고 카메라로 기울기를 보지 않았다.", "관절 토크로 판단하고, 웹캠으로 본 기울기와 견주었다.")
        text.write_text(old + "\n".join(["", *lines]), encoding="utf-8")
        self.save_pictures()

    def webcam_result(self, head, torque_side=None):
        """(meta.json에 넣을 것, result.md에 넣을 줄들)"""
        seen, mean, why = see_side(self.looks)
        side = None if not seen else (("head", "handle") if head else ("arrow", "back"))[seen < 0]
        before, after = (self.looks.get(k, (None, "재지 않음")) for k in ("held", "held" + TURNED))
        said = [f"{d:+.1f}도" if d is not None else f"못 잼({w})" for d, w in (before, after)]
        same = "" if not (side and torque_side) else " → 토크와 같음" if side == torque_side else " → **토크와 다름**"
        log.info(f"웹캠의 판단: {SIDES[side]}{' - ' + why if why else ''}{same}")
        return dict(side=side, degrees=mean, why=why, before=before, after=after, turned=self.yawed), [
            "## 웹캠으로 본 기울기", "", f"- **무거운 쪽: {SIDES[side]}**" + (f" ({why})" if why else "") + same,
            f"- 돌리기 전 {said[0]}, 180도 돌린 뒤 {said[1]} (화살표 쪽이 올라가면 +)",
            f"- 옆모습이 보이게 먼저 돌린 각: {self.yawed:+.0f}도(위에서 보아 반시계가 +)", ""]

    def save_pictures(self):
        for name, picture in self.pictures.items():
            if picture is not None:
                cv2.imwrite(str(self.saved / f"{name}.png"), picture)

    def keep(self, when, why):
        """끝까지 못 했을 때, 그때까지의 웹캠 사진과 잰 토크를 따로 남긴다. 토크로 무거운 쪽을 판단하지는 않는다."""
        g, o = self.found.grasp, self.options
        meta = dict(name=f"tilt-{o.tool or 'tool'}-failed", time=when, commit=torque_log.commit(), tool=o.tool, weight_g=o.weight_g,
                    note=o.note, force=self.force, clear=self.clear, axis_deg=g.handle_deg, head=g.head, grip_offset=self.offset(),
                    failed=why, measured=list(self.rows))
        meta["webcam"], lines = self.webcam_result(g.head)
        self.saved = torque_log.OUT / f"{when.replace(':', '').replace(' ', '-')}-{meta['name']}"
        self.saved.mkdir()
        self.save_pictures()
        with open(self.saved / "data.csv", "w", newline="", encoding="utf-8") as f:      # tool_tilt의 기록과 같은 꼴
            w = csv.writer(f)
            w.writerow(["phase", "time"] + [f"{n}{i}" for n in ("q", "jts") for i in range(1, 7)])
            for k, v in self.rows.items():
                w.writerows([k, f"{r[0]:.3f}", *(f"{x:.5g}" for x in r[1:])] for r in v)
        (self.saved / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (self.saved / "result.md").write_text("\n".join([
            f"# {o.tool or '공구'} 기울기 재기: 끝까지 못 함", "", f"- 시각: {when}", f"- **까닭: {why}**",
            f"- 잡은 곳: 가운데에서 {self.offset():+.0f}mm(화살표 쪽이 +), 쥐는 힘 {self.force}N, 바닥 여유 {self.clear}mm",
            f"- 토크를 잰 횟수: 4번 가운데 {len(self.rows)}번(data.csv). 빈손과 견주지 못하면 무거운 쪽을 판단할 수 없다", "", *lines]), encoding="utf-8")
        log.info(f"끝까지 못 했지만 그때까지의 기록을 남겼습니다: {self.saved}")


class SideTilt(Side, Tilt):
    pass


class SidePoints(Side, Points):
    pass


class SideBalance(Side, Balance):
    """옮겨 잡으며 무게중심을 찾되, 잡을 때마다 웹캠으로 처진 쪽을 보고 그쪽으로 토크만큼 옮긴다. tool_balance run --webcam"""


def main():
    a = parse()
    if a.click:
        raise Stop("--click은 tool_tilt에서만 쓸 수 있습니다.")
    if not torque_log.OUT.is_dir():
        raise Stop(f"{torque_log.OUT} 폴더가 없습니다. 저장소 맨 위 폴더에서 실행하세요.")
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    t = (SidePoints if a.points else SideTilt)(settings.load())
    t.options, t.roi, t.force, t.clear, t.yolo = a, WHOLE, a.force, a.clear, not a.no_yolo
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            t.web = Web()
        t.check() if a.what == "check" else t.run(a.times)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        t.close()


def cli():
    start(main)


if __name__ == "__main__":
    cli()
