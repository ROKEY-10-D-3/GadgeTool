#!/usr/bin/env python3
"""
자를 여러 각도와 거리에서 보며 인식이 되는지 시험한다. 자는 책상에 놓아 두고 로봇(카메라)이 움직인다.

  ros2 run gt_control ruler_views check    자를 찾아 어떤 자세로 볼지 계산만 한다. 로봇을 움직이지 않는다.
  ros2 run gt_control ruler_views run      천천히 움직이며 시험한다. 비상정지 버튼을 잡고 사람이 실행한다.

영상 창에서 Esc 또는 터미널에서 Ctrl+C = 정지. 그리퍼와 TCP는 바꾸지 않는다.
사진과 결과는 기록 폴더의 views_날짜_시간/ 에 저장한다.
"""
import csv
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from gt_control import ruler_hover as rh
from gt_control.ruler_hover import ac, follow_line, log, pose_to_mat, Stop

HERE = rh.HERE
DISTANCES = (350.0, 420.0, 490.0)     # 카메라에서 자까지(mm)
ROLLS = (-50, -25, 0, 25, 50)         # 바로 위에서 보며 화면을 돌리는 각도
TILT = 15.0                           # 비스듬히 볼 때의 기울기
LOW_TIP = 100.0                       # 손끝이 책상에서 이보다 낮아지는 자세는 쓰지 않는다(mm)
MAX_SHIFT, MAX_JOINT = 280.0, 60.0
SHOTS = 5                             # 자세마다 인식 결과를 몇 번 볼지
HALF = 164.0                          # 자 길이의 절반


def views():
    """(거리, 기울기, 기울이는 방향, 화면 회전)"""
    out = []
    for i, d in enumerate(DISTANCES):
        out += [(d, 0.0, 0, r) for r in (ROLLS if i % 2 == 0 else ROLLS[::-1])]
        out += [(d, TILT, a, 0) for a in (0, 90, 180, 270)]
    return out


class Views(rh.Hover):
    def ends(self):
        a = np.radians(self.angle)
        e = HALF * np.array([np.cos(a), np.sin(a), 0])
        return self.target - e, self.target + e

    def pose_for(self, d, tilt, az, roll):
        cam0 = pose_to_mat(self.start) @ self.X
        t, a = np.radians([tilt, az])
        up = np.array([np.sin(t) * np.cos(a), np.sin(t) * np.sin(a), np.cos(t)])
        x = cam0[:3, 0] - np.dot(cam0[:3, 0], up) * up
        x /= np.linalg.norm(x)
        C = np.eye(4)
        C[:3, :3] = np.stack([x, np.cross(-up, x), -up], 1) @ Rotation.from_euler("z", roll, degrees=True).as_matrix()
        C[:3, 3] = self.target + up * d
        return C, ac.mat_to_pose(C @ np.linalg.inv(self.X), self.start)

    def in_view(self, C):
        """자의 양 끝이 화면 안에 다 들어오는 자세인지 (아래쪽은 그리퍼가 가린다)"""
        for p in self.ends():
            q = self.K @ (C[:3, :3].T @ (p - C[:3, 3]))
            u, v = q[:2] / q[2]
            if not (30 < u < 1250 and 30 < v < 660):
                return False
        return True

    def make_plan(self):
        self.load()
        log.info("자를 찾는 중입니다. 처음에는 10초쯤 걸립니다. 자에서 손을 떼 주세요.")
        self.target, self.angle, conf = self.steady()
        x, y, z = self.target
        table = self.table_z - rh.TIP
        log.info(f"자 중앙: x {x:.0f}, y {y:.0f}, z {z:.0f}mm / 방향 {self.angle:.0f}도 / 점수 {conf:.2f}")
        if abs(z - table) > rh.TABLE_TOLERANCE:
            raise Stop(f"카메라로 본 높이({z:.0f})와 저장된 책상 높이({table:.0f}mm)가 다릅니다.")
        self.plan, here, q, why = [], self.start, self.q0, []
        for view in views():
            name = "거리 {:.0f}cm 기울기 {:.0f}도 방향 {}도 회전 {}도".format(view[0] / 10, *view[1:])
            C, p = self.pose_for(*view)
            tip = (pose_to_mat(p) @ [0, 0, rh.TIP, 1])[2] - table
            if not self.in_view(C):
                why.append(name + ": 자가 화면을 벗어남")
                continue
            if tip < LOW_TIP or not ac.REACH[0] < np.hypot(p[0], p[1]) < ac.REACH[1] or \
                    np.linalg.norm(np.subtract(p[:3], self.start[:3])) > MAX_SHIFT:
                why.append(name + ": 너무 낮거나 멂")
                continue
            path = follow_line(here, p, q)
            if path is None or np.abs(path - self.q0).max() > MAX_JOINT or \
                    np.abs(np.sin(np.radians(path[:, 4]))).min() < 0.3 or \
                    not 25 < np.abs(path[:, 2]).min() <= np.abs(path[:, 2]).max() < 140:
                why.append(name + ": 팔이 닿지 않거나 많이 돌아야 함")
                continue
            self.plan.append((view, name, p, tip))
            here, q = p, path[-1]
        home = follow_line(here, self.start, q)
        if home is None or np.abs(home - self.q0).max() > MAX_JOINT:
            raise Stop("시작 위치로 돌아오는 길을 계산할 수 없습니다.")
        log.info(f"쓸 수 있는 자세 {len(self.plan)}개 / {len(views())}개")
        for w in why:
            log.info(" ".join(map(str, ("  제외", w))))
        if len(self.plan) < 6:
            raise Stop("쓸 수 있는 자세가 너무 적습니다. 자를 로봇 앞 가운데로 옮겨 주세요.")
        P = np.array([p[2] for p in self.plan])[:, :3] - self.start[:3]
        for k, n in enumerate(("앞뒤(x)", "좌우(y)", "위아래(z)")):
            log.info(f"  {n}: 지금 위치에서 {min(P[:, k].min(), 0):+.0f} ~ {max(P[:, k].max(), 0):+.0f}mm")
        log.info(f"  손끝이 가장 낮을 때 책상에서 {min(p[3] for p in self.plan) / 10:.0f}cm, 속도 초당 {ac.SPEED / 10:.0f}cm")

    def look(self, name):
        """팔이 멈춘 자리에서 인식 결과를 SHOTS번 모은다."""
        t0, end = time.time(), time.time() + 1.0
        while time.time() < end:
            self.show("WAIT")
        t0 = time.time()
        self.eyes.every = 0.1
        while len(self.eyes.since(t0)) < SHOTS:
            self.show("LOOKING")
            if time.time() - t0 > 8:
                raise Stop("인식 결과가 오지 않습니다. /tmp/ruler_pub.log를 확인하세요.")
        got = self.eyes.since(t0)[:SHOTS]
        bgr, dep = self.fresh()
        pose, row = self.robot.posx(), dict(자세=name)
        for k, s in (("전체", "full"), ("일부", "part"), ("못찾음", "none")):
            row[k] = sum(r["state"] == s for r in got)
        best = [(r, self.locate(r, dep, pose)) for r in got if r["state"] != "none"]
        best = [(r, x) for r, x in best if x is not None]
        if best:
            e = np.linalg.norm([x[0] - self.target for _, x in best], axis=1)
            a = [abs((x[1] - self.angle + 90) % 180 - 90) for _, x in best]
            row.update(점수=round(float(np.median([r["conf"] for r, _ in best])), 2),
                       길이mm=round(float(np.median([r["mm"][0] for r, _ in best]))),
                       중앙차이mm=round(float(np.median(e)), 1), 각도차이=round(float(np.median(a)), 1))
        row["손"] = int(self.hand(dep, pose, self.target) or self.on_ruler(dep, pose, self.target, self.angle, rh.ON_RULER))
        return row, bgr, dep, got[-1]

    def run(self):
        now = self.robot.posx()
        if np.abs(np.subtract(now[:3], self.start[:3])).max() > 1:
            raise Stop("계획을 세운 뒤 팔이 움직였습니다. 다시 실행하세요.")
        out, rows = os.path.join(HERE, time.strftime("views_%m%d_%H%M%S")), []
        os.makedirs(out)
        self.robot.set_mode(1)
        try:
            for i, (_, name, p, _) in enumerate(self.plan, 1):
                self.move(p, f"MOVING {i}/{len(self.plan)}")
                row, bgr, dep, r = self.look(name)
                rows.append(row)
                cv2.imwrite(f"{out}/{i:02d}.png", bgr)
                cv2.imwrite(f"{out}/{i:02d}_depth.png", dep)
                if r["state"] != "none":
                    cv2.polylines(bgr, [np.intp(r["box"])], True, (0, 220, 0) if r["state"] == "full" else (0, 165, 255), 2)
                    cv2.circle(bgr, tuple(int(v) for v in r["center"]), 8, (0, 0, 255), -1)
                cv2.imwrite(f"{out}/{i:02d}_view.jpg", bgr)
                log.info(f"{i:2d}/{len(self.plan)} {name} | 전체 {row['전체']} 일부 {row['일부']} 못찾음 {row['못찾음']}"
                      + (f" | 중앙 차이 {row['중앙차이mm']}mm" if "중앙차이mm" in row else ""))
            self.move(self.start, "MOVING BACK")
        finally:
            if rows:
                keys = ["자세", "전체", "일부", "못찾음", "점수", "길이mm", "중앙차이mm", "각도차이", "손"]
                with open(f"{out}/results.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, keys)
                    w.writeheader()
                    w.writerows(rows)
                ok = [r for r in rows if r["전체"] == SHOTS]
                log.info(f"자세 {len(rows)}개 중 {len(ok)}개에서 {SHOTS}번 모두 자 전체를 찾음")
                if ok:
                    e = [r["중앙차이mm"] for r in ok if "중앙차이mm" in r]
                    log.info(f"그때 자 중앙이 처음 잰 곳과 다른 정도: 보통 {np.median(e):.1f}mm, 최대 {max(e):.1f}mm")
                log.info(" ".join(map(str, ("저장 폴더:", out))))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("check", "run"):
        return print(__doc__)
    v = Views()
    try:
        cv2.namedWindow(rh.WINDOW)
        v.make_plan()
        if cmd == "check":
            return log.info("계산만 했습니다. 로봇은 움직이지 않았습니다.")
        log.info("이제 로봇이 움직입니다. 자는 그대로 두고, 팔 둘레에서 손을 치우고 비상정지 버튼을 잡으세요.")
        if input("시작하려면 y를 누르고 Enter: ").strip().lower() != "y":
            return log.info("움직이지 않고 끝냅니다.")
        v.run()
    finally:
        v.close()


def cli():
    rh.start(main)


if __name__ == "__main__":
    cli()
