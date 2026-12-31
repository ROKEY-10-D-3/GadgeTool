"""가상 작업장에서 공구를 들고 옆모습을 웹캠에 보인다. 진짜 로봇, 그리퍼, 카메라는 쓰지 않는다."""
import json

import cv2
import numpy as np
import pytest
from test_scene_scan import BENCH, TABLE, box
from test_tool_pick import Slips
from test_tool_tilt import G, PointsSim, TiltSim, middle, quick, result, summary  # noqa: F401

from gt_control.pick import tool_pick as tp
from gt_control.measure import tool_tilt as tt
from gt_control.measure import webcam_tilt as wt
from gt_control.common.robot import Stop


class SideSim(wt.Side, TiltSim):
    connect_gripper = TiltSim.connect_gripper                # 진짜 웹캠을 켜지 않는다


class SideSlips(Slips, SideSim):
    def measure(self, text):
        if self.held is not None and (self.when == "재기" or self.when == "다시 재기" and "돌림" in text):
            self.lose()
        return super().measure(text)

    def start_line(self, pose, vel):
        here = np.array(self.posx()[:3], float)
        super().start_line(pose, vel)
        side = np.hypot(*np.subtract(pose[:2], here[:2])) > 0.3
        if self.held is not None and side:
            self.slid = True
        if self.held is not None and (self.when == "옮기기" and side or
                                      self.when == "올리기" and getattr(self, "slid", False) and not side and pose[2] > here[2] + 1):
            self.lose()

    def start_joint(self, goal, vel):
        super().start_joint(goal, vel)
        if self.held is not None and self.when == "되돌리기" and len(self.frames) == 2:
            self.lose()
        if self.held is not None and self.when == "돌리기":
            self.lose()


class SidePointsSim(wt.Side, PointsSim):
    connect_gripper = PointsSim.connect_gripper


class FakeSide:
    """웹캠 대신, 가상 로봇이 들고 있는 공구의 실제 방향과 기울기를 본다."""

    def __init__(self, sim, up, bias=0.0, lost=False):
        self.sim, self.up, self.bias, self.lost, self.seen = sim, up, bias, lost, []

    def turn(self, heading, x, y):
        return float((90 - heading + 90) % 180 - 90)         # 웹캠은 로봇을 마주 보므로 Y축 방향이 옆모습이다

    def grab(self, x, y, z, heading):
        """찍는 순간의 실제 방향을 기억해 둔다. 빈손일 때도 불린다."""
        true = self.sim.heading()
        if self.sim.held is not None:
            self.seen.append(((true + 180) % 360 - 180, (heading - true + 180) % 360 - 180))
        return dict(true=true, at=(x, y, z, heading))

    def measure(self, held, empty):
        picture = np.zeros((9, 9, 3), np.uint8)
        if self.lost:
            return dict(deg=None, why="못 찾음", how="", full=picture, crop=picture, outline=None)
        deg = self.up + self.bias * np.sign(np.sin(np.radians(held["true"])))
        return dict(deg=deg, why="", how="가짜", full=picture, crop=picture, outline=None)


@pytest.mark.parametrize("deg", [0, 45, 90, 135, 180, 200, 270, 330])
@pytest.mark.parametrize("off, up", [(0.04, -10.0), (-0.04, 10.0)])
def test_웹캠에_옆모습을_보이고_두_번_잼(tmp_path, deg, off, up):
    f = SideSim(deg, off)
    f.side_eye = FakeSide(f, up, bias=2.0)
    f.run(1)
    meta, text = result(tmp_path)
    side = "head" if off > 0 else "handle"
    assert meta["side"] == side and abs(meta["verdict"]["moment"] / G / 0.29 - off) < 0.01     # 먼저 돌려도 토크의 판단은 같다
    assert meta["webcam"]["side"] == side and abs(meta["webcam"]["degrees"] - up) < 0.01 and "토크와 같음" in text
    (first, off1), (second, off2) = f.side_eye.seen
    assert max(abs(off1), abs(off2)) < 6                     # 웹캠에 알려 준 방향이 실제 공구의 방향과 같다
    assert min(abs(abs(first) - 90), abs(abs(second) - 90)) < 6 and abs(abs(first - second) - 180) < 0.1
    assert abs(meta["webcam"]["turned"]) <= 180 and np.abs(f.q - tp.HOME).max() < 0.1
    for k in (0, 1):
        assert np.abs(f.measured[k][2] - f.measured[k + 2][2]).max() < 0.01
    folder, = tmp_path.glob("*-tilt-hammer")
    assert (folder / "webcam.png").exists() and (folder / "webcam_turned.png").exists()


def test_웹캠이_못_찾아도_토크로_끝까지_함(tmp_path):
    f = SideSim(30, 0.04)
    f.side_eye = FakeSide(f, 0.0, lost=True)
    f.run(1)
    meta, text = result(tmp_path)
    assert meta["side"] == "head" and meta["webcam"]["side"] is None and "못 잼(못 찾음)" in text


@pytest.mark.parametrize("a, b, side", [(10, 9, -1), (-10, -9, 1), (1, 2, 0), (12, 1, 0), (5, -5, 0)])
def test_웹캠_기울기로_무거운_쪽(a, b, side):
    assert wt.see_side({"held": (a, ""), "held" + tt.TURNED: (b, "")})[0] == side


@pytest.mark.parametrize("j6", [-175.0, -90.0, 0.0, 60.0, 179.0])
@pytest.mark.parametrize("turn", [-90.0, -30.0, 0.0, 89.0])
def test_옆모습으로_돌_때도_관절_범위_안(j6, turn):
    plans, _ = wt.side_turns(np.array([0, 0, 90, 0, 90, j6]), turn)
    assert plans and all(abs(j6 + a) <= wt.LIMIT[5] + 1e-6 and abs(j6 + a + b) <= wt.LIMIT[5] + 1e-6 and abs(b) == 180 for a, b in plans)


@pytest.mark.parametrize("when", ["재기", "돌리기"])
def test_웹캠을_쓸_때도_놓치면_올라감(tmp_path, when):
    f = SideSlips(30, 0.04)
    f.when, f.stuck = when, False
    f.side_eye = FakeSide(f, 0.0)
    f.run(1)
    assert f.log[0] == -150 and f.log[1] > 0                  # 잡고 그 자리에서 보는 높이로 똑바로 올린다
    assert sum(f.log[1:]) >= tp.ABOVE - 1                     # 옮기다(돌리기) 또는 보는 자리에서(재기) 놓치면 잡았던 자리 위로 돌아와 그보다 위에 있다
    assert f.away is None and np.abs(f.q - tp.HOME).max() < 0.1
    assert not list(tmp_path.glob("*-tilt-*"))                                # 아직 잰 것이 없다


@pytest.mark.parametrize("when", ["옮기기", "올리기"])
def test_웹캠_앞으로_옮기거나_올리다_놓쳐도_잡았던_자리_위로_돌아옴(tmp_path, when):
    f = SideSlips(30, 0.04)
    f.when, f.stuck = when, False
    f.side_eye = FakeSide(f, 0.0)
    f.run(1)                                                    # 2026-12-29 실기에서는 '돌아가는 길에 여유가 부족'으로 멈췄다
    assert f.slid and f.away is None and np.abs(f.q - tp.HOME).max() < 0.1
    assert not list(tmp_path.glob("*-tilt-*"))


@pytest.mark.parametrize("when, looks, rows", [("다시 재기", 1, 1), ("되돌리기", 2, 2)])
def test_놓쳐도_그때까지의_웹캠_사진과_잰_값이_남음(tmp_path, when, looks, rows):
    f = SideSlips(30, 0.04)
    f.when, f.stuck = when, False
    f.side_eye = FakeSide(f, -10.0)
    f.run(1)
    folder, = tmp_path.glob("*-tilt-*")
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    text = (folder / "result.md").read_text(encoding="utf-8")
    assert folder.name.endswith("-failed") and "놓쳤습니다" in meta["failed"] and "놓쳤습니다" in text and "-10.0도" in text
    assert len(list(folder.glob("webcam*.png"))) == looks and len(meta["measured"]) == rows
    assert {line.split(",")[0] for line in (folder / "data.csv").read_text().splitlines()[1:]} == set(meta["measured"])


@pytest.mark.parametrize("broken", [False, True])
def test_웹캠을_본_뒤_멈춰도_기록하고_멈춘_까닭은_그대로_알림(tmp_path, monkeypatch, broken):
    f = SideSim(30, 0.04)
    f.side_eye = FakeSide(f, -10.0)
    spin = f.spin

    def stop(goal, text, speed=tt.SPIN):
        if len(f.frames) == 2:
            raise Stop("로봇이 멈췄습니다")
        spin(goal, text, speed)
    f.spin = stop
    if broken:
        monkeypatch.setattr(wt.torque_log, "OUT", tmp_path / "없는폴더")
    with pytest.raises(Stop, match="로봇이 멈췄습니다"):
        f.run(1)
    assert len(list(tmp_path.glob("*-failed/webcam*.png"))) == (0 if broken else 2)


def test_웹캠을_쓸_때는_보는_자리에서_도는_원도_비어_있어야_함(tmp_path):
    f = SideSim(0, 0.04, answers=("", "", "q"))
    f.side_eye = FakeSide(f, 0.0)
    f.world += [box((300, -80, TABLE + 70), (30, 30, 140)), box((300, 200, TABLE + 70), (30, 30, 140))]   # 보는 자리 후보들(홈 자리와 그 옆) 곁의 높은 물건
    f.run(1)
    assert f.log == [] and "물건" in f.no_turn


def test_두_곳을_잡을_때도_점마다_웹캠_기록이_남음(tmp_path):
    f = SidePointsSim(0, 0.02)                               # 앞뒤로 놓는다. 비스듬하거나 가로면 끝을 잡고 돌 자리가 화면을 벗어나 거절할 수 있다
    f.side_eye = FakeSide(f, -5.0)
    f.side_eye.turn = lambda *a: 0.0                         # 가상 작업장은 놓은 공구를 돌려 두지 못해, 돌리지 않아도 되는 것으로 한다
    f.run()
    meta, _ = summary(tmp_path)
    assert len(meta["points"]) == 2 and abs(meta["center_mm"] - (20 - middle(f))) < 8 and len(list(tmp_path.glob("*-tilt-hammer/webcam_turned.png"))) == 2


def test_실제로_지나가는_각만_비면_됨():
    """끝을 잡은 공구가 -90도에서 90도까지 돌 때, 긴 쪽이 가지 않는 뒤쪽의 물건은 막지 않는다."""
    import argparse
    for behind, blocked in ((True, False), (False, True)):
        f = SideSim(0, 0.04)
        f.q = tp.look_pose()
        grip, z = np.array([330.0, 60.0]), TABLE + 24        # 긴 쪽은 x가 커지는 쪽으로 140mm
        f.world = [BENCH, box((375, 60, TABLE + 12), (190, 24, 24)), box((330 + (-170 if behind else 170), 60, TABLE + 25), (20, 30, 50))]
        _, dep, _ = f.look("")
        line = f.project(f.camera(f.q), [[*(grip + d), z] for d in ((-50, -12), (140, -12), (140, 12), (-50, 12))])
        f.found = argparse.Namespace(outline=np.array(line), floor=TABLE, top=24.0, grasp=argparse.Namespace(point=tuple(grip)))
        f.scene = f.heights(dep, f.q), dep.shape, f.q
        assert ("다른 물건" in f.sweep_blocked(1, (-90, 90))) == blocked


def test_보는_자리에서_들고_돌리고_빈손도_같은_자리에서_돌림(tmp_path):
    f = SideSim(30, 0.04)
    f.side_eye = FakeSide(f, -10.0)
    spins, spin = [], f.spin

    def record(goal, text, speed=tt.SPIN):
        spins.append((text, f.posx()[2], speed, f.held is not None))
        spin(goal, text, speed)
    f.spin = record
    f.run(1)
    turns = [(t.split(":")[1].split("(")[0].strip(), held) for t, *_, held in spins]
    want = ["웹캠 앞에서 손목 돌리기", "손목 180도 돌리기", "손목 되돌리기", "손목 되돌리기 전 자세로"]
    assert turns == [(t, True) for t in want] + [(t, False) for t in want]
    assert all(abs(z - f.view[3][2]) < 1 for _, z, *_ in spins)            # 바닥에서 돌리지 않고 모두 보는 자리에서
    assert abs(f.view[3][2] - f.z - wt.VIEW_LIFT) < 1                       # 보는 자리에서도 잡은 높이 + 40mm만 들어 잰다
    assert all(speed == wt.FLOOR_SPIN for *_, speed, _ in spins)            # 낮게 들었으니 천천히 돈다
    assert not any("옆모습" in t or "원래 방향" in t for t, *_ in spins)
    assert np.abs(f.q - tp.HOME).max() < 0.1


def test_바닥_길이_막히면_높이_옮긴_뒤_40mm로_내려와_잼(tmp_path, monkeypatch):
    """2026-12-29 14:21 실기처럼 바닥 길에 물건이 있으면, 옮기는 높이로 올라가 보는 자리 위로 옮긴 뒤 잡은 높이 + 40mm로 내려와 잰다."""
    monkeypatch.setattr(SideSim, "slide_blocked", lambda self, down, where: "바닥 가까이 옮길 길에 다른 물건이 있음")
    f = SideSim(30, 0.04)
    f.side_eye = FakeSide(f, -10.0)
    lines, line = [], f.line

    def record(z, text):
        lines.append((text, round(float(z)), f.held is not None))
        line(z, text)
    f.line = record
    f.run(1)
    at, carry_z = round(f.view[3][2]), round(f.view[7])
    held = [(t.split(":")[1].split("(")[0].strip(), z) for t, z, h in lines if h]
    assert held[0] == ("들기", round(f.z + wt.HOVER))                       # 먼저 3mm만 띄운다
    assert held[1:4] == [("옮기는 높이로 똑바로 올리기", carry_z), (f"잡은 높이 + {wt.VIEW_LIFT:.0f}mm로 내려가기", at), ("옮기는 높이로 올라가기", carry_z)]
    assert carry_z - at > 100 and abs(at - f.z - wt.VIEW_LIFT) < 1
    assert len(f.frames) == 2 and np.abs(f.q - tp.HOME).max() < 0.1


def test_바닥에서_돌릴_때는_낮은_물건도_막음():
    """들고 돌 때는 15mm보다 낮은 물건 위를 지나가도 되지만, 바닥에서 돌리면 공구가 그 물건에 부딪힌다."""
    import argparse
    f = SideSim(0, 0.04)
    f.q = tp.look_pose()
    grip, z = np.array([330.0, 60.0]), TABLE + 24
    f.world = [BENCH, box((375, 60, TABLE + 12), (190, 24, 24)), box((330 + 100, 60 + 100, TABLE + 5), (30, 30, 10))]
    _, dep, _ = f.look("")
    line = f.project(f.camera(f.q), [[*(grip + d), z] for d in ((-50, -12), (140, -12), (140, 12), (-50, 12))])
    f.found = argparse.Namespace(outline=np.array(line), floor=TABLE, top=24.0, grasp=argparse.Namespace(point=tuple(grip)))
    f.scene = f.heights(dep, f.q), dep.shape, f.q
    assert f.sweep_blocked(1, (0, 90)) == ""
    assert "다른 물건" in f.sweep_blocked(1, (0, 90), tp.LOWEST)


def test_웹캠을_뒤에서_읽어도_재기에는_새_영상을_줌(monkeypatch):
    import time

    class Fake:
        n = 0

        def read(self):
            time.sleep(0.005)
            Fake.n += 1
            return np.full((4, 4, 3), Fake.n % 250, np.uint8)

        def close(self):
            pass
    monkeypatch.setattr(wt, "Cam", Fake)
    cam = wt.LiveCam()
    try:
        a = cam.fresh()
        b, c = cam.read(), cam.read()
        assert b[0, 0, 0] != a[0, 0, 0] and c[0, 0, 0] != b[0, 0, 0] and cam.latest() is not None
    finally:
        cam.close()
    assert not cam.thread.is_alive()


def test_빈손_사진과의_차이로_들린_공구의_윤곽을_찾음():
    """그리퍼(세로 막대)는 두 사진에 다 있어 빠지고, 기운 공구(가로 막대)만 남는다. 빈손일 때 손가락이 벌어진 것도 뺀다."""
    empty = np.full((720, 1280, 3), 200, np.uint8)
    cv2.rectangle(empty, (620, 0), (660, 400), (60, 60, 60), -1)         # 그리퍼
    cv2.rectangle(empty, (600, 380), (680, 410), (60, 60, 60), -1)       # 벌린 손가락
    held = empty.copy()
    cv2.rectangle(held, (620, 380), (660, 405), (200, 200, 200), -1)     # 오므린 손가락은 모양이 다르다
    a = np.radians(8)
    line = np.array([[640 - 300 * np.cos(a), 400 + 300 * np.sin(a)], [640 + 300 * np.cos(a), 400 - 300 * np.sin(a)]])
    cv2.line(held, tuple(map(int, line[0])), tuple(map(int, line[1])), (40, 90, 160), 22)
    outline, why = wt.held_outline(held, empty, (640, 400), 2.0)
    assert why == "" and np.ptp(outline[:, 0]) > 500
    vx, vy = cv2.fitLine(outline.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01)[:2, 0]
    assert abs(np.degrees(np.arctan2(-vy, vx)) % 180 - 8) < 3
    assert wt.held_outline(empty, empty, (640, 400), 2.0)[0] is None
    bright = np.clip(held.astype(int) + 90, 0, 255).astype(np.uint8)    # 조명이 크게 바뀌면 믿지 않는다
    assert "너무 많이" in wt.held_outline(bright, empty, (640, 400), 2.0)[1]


def test_학습_자료는_원본과_YOLO_분할_라벨로_남음(tmp_path):
    img = np.full((720, 1280, 3), 200, np.uint8)
    outline = np.array([[340.0, 380], [940, 360], [940, 400], [340, 420]])
    stem = wt.save_sample(str(tmp_path), img, outline, "spanner", dict(degrees=-4.2))
    wt.save_sample(str(tmp_path), img, outline, "hammer", dict(degrees=1.0))
    label = (tmp_path / "labels" / f"{stem}.txt").read_text().split()
    assert label[0] == "0" and len(label) == 9 and float(label[1]) == pytest.approx(340 / 1280, abs=1e-4)
    assert (tmp_path / "images" / f"{stem}.jpg").exists()
    assert (tmp_path / "classes.txt").read_text().split() == ["spanner", "hammer"]
    assert len((tmp_path / "samples.csv").read_text().splitlines()) == 3


def test_03_흐름은_가는_길을_지켜보다_멈추지_않음():
    """2026-12-29 사용자 결정: '손이 지나갈 자리에 무언가 들어온 것 같습니다' 멈춤이 너무 예민해 03 흐름에서는 끈다. 다른 흐름은 그대로다."""
    from gt_control.common import scene_scan as ss
    assert ss.Scan.watch_path and not wt.SideBalance.watch_path and not wt.SideTilt.watch_path
    f = SideSim(30, 0.04)
    f.side_eye = FakeSide(f, -10.0)
    seen = []
    reach = f.reach
    f.reach = lambda goal, note: (seen.append(len(f.ahead)), reach(goal, note))
    f.run(1)
    assert seen and not any(seen)


def test_지도에서_보지_못한_곳은_본_물건만_볼_때_비었다고_봄():
    from gt_control.common.space import Space
    s = Space(TABLE, tp.HOME)
    q = tp.look_pose()
    assert s.room(q, seen_only=True)[0] > s.room(q)[0]                     # 처음에는 둘레만 비었다고 알아, 모르는 곳이 많다
    s.solid[...] = True                                                     # 본 물건으로 가득 차면 seen_only라도 막힌다
    s.refresh()
    assert not s.clear([q], seen_only=True)
