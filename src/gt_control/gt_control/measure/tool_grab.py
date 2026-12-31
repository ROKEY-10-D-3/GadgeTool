#!/usr/bin/env python3
"""
처음 보는 공구를 위에서 본 중심 근처에서 한 번에 잡는다. 무게중심을 옮겨 잡으며 찾던 tool_balance 대신 쓴다(2026-12-29 사용자 결정).

  python3 -m gt_control.measure.tool_grab check --tool spanner          중심과 잡을 곳만 화면에 그린다. 로봇과 그리퍼는 움직이지 않는다
  robot-run python3 -m gt_control.measure.tool_grab run --tool spanner  잡아서 40mm 들고 3초 버틴 뒤 그 자리에 내려놓는다. 집기 전에 Enter를 묻는다
  run 3                    세 번 잡아 본다(기본 1번)
  --center area            깊이로 구한 부피 중심 대신, 위에서 본 면적 중심 근처를 잡는다
  --clear 0.5              놓쳐 다 오므라들었을 때 손끝과 바닥 사이(mm). 기본 -1로 tool_pick(0.5)보다 1.5mm 깊게 문다. 놓치면 손끝이 책상을 1mm쯤 누른다. -1~10을 받는다. 책상 높이(table_z)가 맞아야 한다
  --no-holes               잡기 전에 공구 양 끝을 가까이 찍어 구멍을 찾는 것을 건너뛴다
  --no-webcam              홈 자세 높이로 들어 웹캠으로 기울기를 보는 것을 건너뛰고, 그 자리에서 LIFT만 들어 HOLD초 버틴다

윤곽은 tool_balance처럼 손목 카메라로 3번 찍어 합친다. 잡을 곳은 grip_spot이 중심 근처에서 두 옆면이 곧고 구멍과 먼 곳으로 정한다. 사람용 안내는 docs/tool_grab.md.
부피 중심은 윤곽 안 픽셀마다 깊이로 잰 높이(와 그 픽셀이 덮는 넓이)로 무게를 준다. 망치처럼 머리가 두꺼운 공구는 면적 중심보다 머리 쪽으로 간다.
반짝이는 쇠는 깊이가 빠지기 쉬워, 빠진 픽셀은 공구 높이의 중앙값으로 메운다. 깊이가 있는 픽셀이 너무 적으면 면적 중심을 쓴다.
쇠와 고무처럼 재질이 달라 생기는 무게 차이는 모른다.
잡을 때는 목표 폭 0mm, 40N으로 끝까지 오므린다(2026-12-29 손으로 gripclose를 해 보니 어디를 잡든 단단히 잡혔다).
놓쳤을 때 0mm까지 오므라들어도 손끝이 바닥에 닿지 않게 높이를 정하지만, RG2는 16mm에서 0mm로 더 오므려도 손끝이 0.6mm쯤만 더 내려가 깊이 손해는 거의 없다.
잡은 공구를 처음 들 때(이동: 들기)는 힘 검사(tool_shoot.PUSH_LIMIT 20N)를 끈다. 끝까지 세게 오므리면 손끝이 공구를 책상에 눌러,
들기 시작할 때 그 힘이 풀리며 20N을 넘어 멈췄다(2026-12-30 11:01 실기, 사용자 요청). 내려갈 때와 다른 이동은 그대로 본다.
화면의 보라 점이 잡을 곳을 정한 중심, 회색 점이 면적 중심(부피 중심을 쓸 때), 파란 막대가 잡을 곳, 흰 점이 공구 길이의 가운데, 빨간 화살표가 긴 방향(x)이다.
run은 처음 찾을 때, 잡을 곳을 정하기 전에 tool_balance처럼 손목 카메라를 공구 양 끝 위 32cm까지 내려 가까이 찍어 구멍을 찾는다
(컬러로 찾고 깊이로 확인). 찾은 것 가운데 가장 넓은 하나가 가운데에서 HOLE_FAR(70mm) 넘게 떨어져 있을 때만 구멍으로 보고,
아니면 구멍이 없다고 본다. 잡을 곳은 그 구멍을 피해 구멍과 먼 쪽에서 한 번만 정하고(빨간 화살표가 구멍 반대쪽을 가리키게 돌린다), 손목 카메라가 구멍 쪽 끝을 향하게 잡는다(못 하면 반대로), Enter를 묻는 화면에 구멍(주황 원)과 함께 보인다.
Enter 뒤에는 공구가 움직였는지만 다시 본다. check는 움직이지 않으므로 구멍을 찾지 않는다.
웹캠을 쓰면(기본) 3mm만 띄워 홈 자세 아래(webcam_tilt.VIEWS의 첫 자리, 관절 홈의 TCP x, y)까지 옆으로 옮긴 뒤 홈 자세 높이(VIEW_Z)까지
똑바로 들어, 옆모습이 보이게 손목을 돌린 뒤 한 번, 180도 돌려 한 번 찍는다(2026-12-30 사용자 요청: 웹캠 앞 낮은 곳이 아니라 홈 자세에서 찍는다).
웹캠 보정으로 계산하면 그 높이의 공구는 화면 위쪽(세로 약 100픽셀)에 1mm가 1.35픽셀로 보인다. 그 높이에서 놓치면 공구가 약 17cm 떨어진다.
원래 자리에 내려놓고 빈손으로 같은 자세에서 다시 재어, 토크의 차이로 무게를, 빈손 사진과의 차이로 기울기를 잰다.
두 번 잰 기울기의 평균이 GOOD_TILT(20도) 안이면 잘 잡은 것으로 본다(2026-12-30 사용자 요청). 아니어도 기록만 하고 더 하지 않는다(옮겨 잡지 않는다). 토크·웹캠 기록은 docs/devlog/files/시각-tilt-이름/에 남고, meta.json의 grab에
잡은 곳, 구멍, 무게, 수평 판단을 더 적는다. check가 그린 사진은 ~/gadgetool_data/grab_check_월일_시분초.png,
run의 사진은 ~/gadgetool_data/pick_월일_시분초/, 구멍 사진은 ~/gadgetool_data/grab_holes_월일_시분초/에 남는다.
먼저 docker start yolo-detection을 한다. 저장소 맨 위 폴더에서 실행한다.
"""
import argparse
import json
import os
import re
import signal
import sys
import time

import cv2
import numpy as np
from gt_vision.grasp import to_plane
from rclpy.logging import get_logger

from gt_control.common import grip, settings, torque_log
from gt_control.measure import grip_spot, register_hole
from gt_control.common.robot import Stop
from gt_control.ruler.ruler_hover import start
from gt_control.measure.tool_balance import Balance, webcam_mean
from gt_control.pick.tool_pick import ABOVE, HOLD, LOWEST, TALLEST, WHOLE, Blocked, Dropped, Pick, find, grip_options
from gt_control.common.tool_shoot import PUSH_LIMIT, Web
from gt_control.measure.tool_tilt import LIFT, RELEASE, Tilt
from gt_control.measure.webcam_tilt import Side

log = get_logger("tool_grab")

SHUT = 0.0                    # 오므리라고 명령할 폭(mm). gripclose와 같다
CLEAR = -1.0                  # 놓쳐 다 오므라들었을 때 손끝과 바닥 사이(mm). 2026-12-30 사용자 요청으로 0보다 1mm 더 깊게(tool_pick.DEEP은 0.5).
                              # 놓쳐 0mm까지 오므라들면 손끝이 책상을 1mm쯤 누른다(쥐는 힘 한도 안)
LIFTING = "이동: 들기"         # 힘 검사를 끄는 이동
SAME, SAME_DEG = 5.0, 5.0     # 공구의 가운데가 이만큼(mm), 방향이 이만큼(도) 안이면 앞에서 정한 잡을 곳을 그대로 쓴다. tool_pick.same_tool과 같은 5mm
CUT = 25.0                    # 윤곽의 한쪽 끝이 이만큼(mm)까지 잘리거나 늘어도, 반대쪽 끝이 그대로면 공구는 그대로다. 몽키의 고리가 윤곽에서 빠질 때가 있어
                              # 같은 공구의 길이가 184~206mm로 나왔다(2026-12-28 사진 27장)
GOOD_TILT = 20.0              # 웹캠으로 본 기울기가 이 안(도)이면 잘 잡은 것으로 본다. 2026-12-30 사용자 요청(무게중심 찾기의 수평 3도보다 넓다)
VIEW_Z = 216.0                # 웹캠으로 볼 TCP 높이(mm). 관절 홈(0, 0, 90, 0, 90, 0)의 TCP 높이(webcam_tilt.VIEWS의 설명)
HOLE_FAR = 70.0               # 구멍은 공구 가운데에서 이만큼(mm) 넘게 떨어진 끝 쪽의 가장 넓은 것 하나만 본다. 2026-12-30 사용자 요청
RING_LOW = 0.4                # ring_holes: 원 안이 공구 높이의 이 몫보다 낮아야 뚫린 것으로 본다
LOW = 5.0                     # 잡을 곳만 낮게 재졌으면(반짝이는 쇠 목은 9mm인데 6mm로 나올 때가 있다. 2026-12-28 사진) 바닥에서 이만큼(mm)까지 낮춰 다시 잰다
COVER = 0.3                   # 윤곽 안 픽셀 가운데 깊이가 있는 것이 이 비율보다 적으면 부피 중심을 믿지 않는다


def ring_holes(bgr, dep, line, K, T, floor, top):
    """가까이 찍은 사진에서 어두운 안쪽 벽이 두른 동그란 구멍 [register_hole.Hole]. line은 공구 윤곽(픽셀), floor와 top은 책상과 공구 윗면(로봇 좌표 mm).
    은색 고리가 흰 책상과 색이 비슷하면(색차 4~24) 색으로는 구멍을 가리지 못한다(2026-12-30 15:23 실기). 원을 찾고, 그 안이 깊이로
    책상 가까이 내려가는 것만 받는다. 같은 날 사진 4장에서 고리는 바닥에서 0.6~4.4mm, 나사 같은 가짜 원은 모두 8mm가 넘었다."""
    m = cv2.fillPoly(np.zeros(bgr.shape[:2], np.uint8), [np.int32(np.round(line))], 1)
    _, mm = register_hole._size(line, K, T, top)
    x0, y0, w, h = cv2.boundingRect(cv2.dilate(m, register_hole._disk(4 / mm)))
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    crop = cv2.resize(gray[y0:y0 + h, x0:x0 + w], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    found = cv2.HoughCircles(crop, cv2.HOUGH_GRADIENT, 1, minDist=12 / mm, param1=80, param2=16, minRadius=int(8 / mm), maxRadius=int(24 / mm))
    height, out = register_hole.height_map(dep, K, T) - floor, []
    v, u = np.mgrid[:m.shape[0], :m.shape[1]]
    for cx, cy, r in (() if found is None else found[0] / 2):
        cx, cy = cx + x0, cy + y0
        far = np.hypot(u - cx, v - cy)
        deep, rim = height[far < 0.55 * r], (far > 1.15 * r) & (far < 1.45 * r)
        deep = deep[~np.isnan(deep)]
        wall = np.percentile(gray[(far > 0.7 * r) & (far < 1.05 * r)], 20)
        if len(deep) < 20 or np.percentile(deep, 20) > RING_LOW * (top - floor) or (m[far < 1.3 * r] > 0).mean() < 0.6:
            continue                                         # 막힌 곳(나사, 무늬)이거나 공구 밖
        if np.median(gray[far < 0.55 * r]) - wall < 10 or np.median(gray[rim]) - wall < 20:
            continue                                         # 둘레에 어두운 벽이 없다
        x, y = to_plane(np.array([[cx, cy]]), K, T, top)[0]
        d, a = 2 * r * mm, np.linspace(0, 2 * np.pi, 40)
        out.append(register_hole.Hole(float(x), float(y), float(d), float(d), float(np.pi * d * d / 4), "circle",
                                      np.int32(np.c_[cx + r * np.cos(a), cy + r * np.sin(a)])))
    return out


class Grab(Balance):
    """중심 근처를 한 번에 잡는다. 윤곽 찾기와 이동은 Balance, Tilt, Pick의 것을 쓴다."""
    center = "volume"         # 잡을 곳을 정할 중심. volume(부피 중심)이나 area(면적 중심)
    spot = None               # grip_spot.Spot. 마지막으로 정한 잡을 곳
    center_at = area_at = None   # 잡을 곳을 정한 중심과 면적 중심의 로봇 좌표 (x, y, z). 화면에 그린다
    holes = ()                # 피할 구멍 [(가운데에서 긴 방향 mm, 크기 mm)]. run에서 처음 잡기 전에 가까이 찍어 채운다. 방향은 hole_deg 기준
    hole_deg = 0.0            # 구멍을 찾을 때 본 공구의 긴 방향(도). 다시 찾을 때 반대로 보면 부호를 바꾼다
    hole_list = ()            # 기록에 남길 구멍들
    hole_marks = ()           # 화면에 그릴 구멍들 [(로봇 좌표 x, y, z, 크기 mm, 가운데에서 긴 방향 mm)]
    find_holes = True         # 처음 잡기 전에 구멍을 찾을지(--no-holes면 False)
    capture_later = False     # 웹캠 화면은 Side.conclude가 바로 남긴다(Balance는 판단까지 적어 따로 남긴다)
    result = None             # 마지막으로 잡아 본 결과(meta.json의 grab)
    prefer_hole = True        # 구멍을 찾았으면 손목 카메라가 구멍 쪽을 향하게 잡는다(camera_toward_hole)
    view_z = VIEW_Z           # 웹캠으로 볼 때 이 높이(TCP mm)까지 든다(webcam_tilt.Side.view_height가 읽는다)
    colors = ()               # 최근에 찍은 [(깊이, 컬러)]. 잡을 곳의 색을 볼 때, 구멍을 가까이 찍은 것이 아니라 그 깊이와 함께 찍은 컬러를 쓴다
    kept_ends = None          # kept를 정할 때의 윤곽 양 끝. kept의 가운데에서 kept의 긴 방향으로 mm
    asked = False             # 찾아서 물어봤는데 아직 잡지 않았는지. 그대로 다시 찾으면 사람이 공구를 다시 놓았거나 r을 누른 것이다
    kept = None               # 앞에서 정한 (공구 가운데 xy, 잡을 곳 xy, 긴 방향). 공구가 그대로면 같은 곳을 잡는다

    def watch(self, go, left, limit, text):
        """잡은 공구를 들 때만 힘 검사를 끈다."""
        self.push_limit = None if text == LIFTING else PUSH_LIMIT
        try:
            return super().watch(go, left, limit, text)
        finally:
            self.push_limit = PUSH_LIMIT

    def fits(self, above, down):
        """손목을 돌리지 않으므로 Tilt처럼 공구가 돌 자리를 보지 않는다. 구멍을 찾았으면 손목 카메라가 구멍 쪽을 향하는 자세만 쓴다."""
        return self.camera_toward_hole(down)

    def camera_toward_hole(self, down):
        """잡는 자세 down에서 손목 카메라가 잡을 곳에서 보아 구멍 쪽 끝에 있는지. RG2는 반 바퀴 돌려 잡아도 같아(posture.candidates)
        두 자세 가운데 이쪽을 쓴다. 2026-12-30 사용자 요청: 들어 올릴 때 카메라가 있는 쪽이 구멍이 있는 방향과 같아야 한다.
        구멍이 없거나 이쪽으로 잡을 수 없어 되돌아왔으면(prefer_hole False) 늘 True."""
        if not self.holes or not self.prefer_hole or self.kept is None:
            return True
        mid, grip_xy, deg = self.kept                        # 지금 찾은 공구 자리(공구를 옮겼어도 맞게)
        a = np.radians(deg)
        hole_xy = mid + self.holes_at(deg)[0][0] * np.array([np.cos(a), np.sin(a)])
        cam = self.camera(np.asarray(down, float))[:3, 3][:2] - grip_xy
        return float(cam @ (hole_xy - grip_xy)) > 0

    def aim_one(self, dep, q):
        """손목 카메라가 구멍 쪽을 향하게 잡을 수 없으면 반대로 잡는다."""
        try:
            return super().aim_one(dep, q)
        except Stop as e:
            if not self.holes or not self.prefer_hole:
                raise
            log.info(f"손목 카메라를 구멍 쪽으로 두고는 잡을 수 없어({e}) 반대로 잡습니다.")
            self.prefer_hole = False
            try:
                return super().aim_one(dep, q)
            finally:
                self.prefer_hole = True

    def volume(self, whole, dep, q):
        """윤곽 안 픽셀들의 (바닥 평면 xy, 그 픽셀이 맡은 부피 mm3, 깊이가 있는 비율)"""
        K, T = self.K, self.camera(q)
        mask = cv2.fillPoly(np.zeros(dep.shape[:2], np.uint8), [np.int32(np.round(whole.outline))], 1)
        v, u = np.nonzero(mask)
        z = dep[v, u].astype(float)
        ok = z > 0
        if not ok.any():
            return np.zeros((0, 2)), np.zeros(0), 0.0
        z[~ok] = np.median(z[ok])                            # 넓이를 셀 때만 쓴다
        P = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], -1) @ T[:3, :3].T + T[:3, 3]
        h = np.clip(P[:, 2] - whole.floor, 0.0, TALLEST)
        h[~ok] = np.median(h[ok])
        xy = P[:, :2]
        if (~ok).any():
            xy[~ok] = to_plane(np.c_[u[~ok], v[~ok]], K, T, whole.floor + whole.top / 2)
        return xy, h * (z / K[0, 0]) * (z / K[1, 1]), float(ok.mean())

    def find(self, dep, q):
        """공구 전체를 찾고, 중심 근처의 잡을 곳을 다시 찾는다. 끝까지 오므리게 close_to를 SHUT으로 바꾼다."""
        def look(at=None, lowest=LOWEST):                    # grip_spot이 고른 자리를 그대로 쓴다. 둘레 3mm에서 더 넓게 닿는 곳으로 옮기게 두면 고무 경계 쪽으로 끌려갔다
            return find(dep, self.K, self.camera(q), self.table, q, self.roi, self.outlines, at=at, exact=at is not None, lowest=lowest)
        whole = look()
        z = whole.floor + whole.top
        flat = to_plane(whole.outline, self.K, self.camera(q), z)
        mid, deg = whole.middle, whole.grasp.handle_deg
        same = self.kept is not None and self.same_place(mid, deg, flat)
        if same:                                             # 윤곽의 끝이 잘리면 가운데가 옮겨진다. 구멍과 잡을 곳은 처음의 가운데에서 센다
            mid = tuple(self.kept[0])
        area = grip_spot.area_center(flat, mid, deg)
        center, name = area, "면적 중심"
        if self.center == "volume":
            xy, w, seen = self.volume(whole, dep, q)
            if seen < COVER:
                log.info(f"윤곽 안에서 깊이가 있는 곳이 {seen:.0%}뿐이라 면적 중심을 씁니다.")
            else:
                center, name = grip_spot.volume_center(xy, w, flat, mid, deg), "부피 중심"
                log.info(f"부피 중심 가운데에서 {center[0]:+.0f}mm, 면적 중심 {area[0]:+.0f}mm (깊이가 있는 곳 {seen:.0%})")
        holes = self.holes_at(deg)
        if holes and holes[0][0] > 0:                        # 화살표(긴 방향 +)가 구멍 반대쪽을 가리키게 돌린다(2026-12-30 사용자 요청)
            deg = (deg + 180.0) % 360.0
            holes = self.holes_at(deg)
            area = (-area[0], -area[1], area[2])
            center = (-center[0], -center[1], center[2])
        self.spot = s = grip_spot.choose(flat, mid, deg, holes, center, name, self.color_of(dep, q, z, mid, deg))
        a = np.radians(deg)
        u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
        self.hole_marks = tuple((np.r_[np.asarray(mid) + at * u, z], size, at) for at, size in holes)   # 공구를 옮겨도 지금 자리에 그린다
        self.center_at, self.area_at = (np.r_[np.asarray(mid) + c[0] * u + c[1] * n, z] for c in (center, area))
        log.info(s.why)
        if s.bends:
            log.info(f"옆면 굽음(가운데에서 mm:굽음 mm, 구멍은 -쪽): {s.bends}")
        at = s.at
        if same and not grip_spot.blocked(
                old := float(np.subtract(self.kept[1], mid) @ u), holes):   # 머리 쪽을 반대로 봐도 같은 자리가 된다. 구멍에 걸리면 다시 정한다
            if at is None or abs(old - at) > 0.5:
                log.info(f"공구가 그대로라 앞에서 정한 자리(가운데에서 {old:+.0f}mm)를 그대로 잡습니다.")
            at = old
        if at is None:
            raise Stop(s.why)
        if holes:
            log.info(f"잡을 곳은 구멍에서 {at - holes[0][0]:.0f}mm 떨어진 곳입니다. 여러 번 잡은 것을 견줄 때는 이 값을 봅니다(가운데는 윤곽에 따라 흔들립니다).")
        own = at + float(np.subtract(mid, whole.middle) @ u)      # find는 이번 윤곽의 가운데에서 센다
        try:
            try:
                f = look((own, deg))
            except Blocked:                                  # 옆에 다른 물건이 있으면 다시 재도 같다
                raise
            except Stop as e:
                f = look((own, deg), LOW)
                log.info(f"{e} -> 바닥에서 {LOW:.0f}mm까지 낮춰 다시 재니 높이 {f.top:.1f}mm입니다.")
        except Stop as e:
            raise Stop(f"정한 자리 {at:+.0f}mm를 잡을 수 없습니다: {e}") from e
        if not same:
            s = (flat - mid) @ u
            self.kept_ends = float(s.min()), float(s.max())
        elif (deg - self.kept[2] + 90) % 360 > 180:          # 처음과 반대로 보면 양 끝도 뒤집힌다
            self.kept_ends = -self.kept_ends[1], -self.kept_ends[0]
        self.kept = np.asarray(mid, float), np.asarray(mid, float) + at * u, deg
        return f._replace(middle=tuple(float(v) for v in mid), grasp=f.grasp._replace(close_to=SHUT, handle_deg=deg))

    def holes_at(self, deg):
        """구멍들을 긴 방향 deg로 본 자리로. 같은 공구를 머리 쪽을 반대로 보았으면 부호를 바꾼다."""
        sign = 1.0 if abs((deg - self.hole_deg + 180) % 360 - 180) < 90 else -1.0
        return tuple((sign * at, size) for at, size in self.holes)

    def grip_now(self):
        """마지막으로 정한 (잡을 곳의 가운데에서 긴 방향 mm, 그 긴 방향)"""
        mid, grip_xy, deg = self.kept
        return register_hole.along(grip_xy, mid, deg), deg

    def color_of(self, dep, q, z, mid, deg):
        """grip_spot.choose에 줄, 자리마다의 공구 색을 재는 함수. 이 깊이와 함께 찍은 컬러가 없으면 None(색을 보지 않는다)"""
        bgr = next((b for d, b in self.colors if d is dep), None)
        if bgr is None:
            return None
        return lambda x, wide, y: grip_spot.tint(bgr, self.K, self.camera(q), z, mid, deg, x, wide, y)

    def same_place(self, mid, deg, flat=None):
        """앞에서 잡을 곳을 정한 공구가 그 자리, 그 방향 그대로인지. 중심은 찍을 때마다 몇 mm씩 흔들려 잡을 곳이 폭이 바뀌는 턱의
        이쪽저쪽으로 오가면, Enter 뒤 다시 찾을 때 공구가 움직인 것으로 잘못 보았다(2026-12-30 실기: -5mm와 +10mm를 오감)."""
        middle, _, axis = self.kept
        turned = abs((deg - axis + 90) % 180 - 90)               # 머리를 반대로 본 것은 같은 방향이다
        if turned > SAME_DEG:
            return False
        moved = np.subtract(mid, middle)
        if np.hypot(*moved) <= SAME:
            return True
        if flat is None or self.kept_ends is None:
            return False
        a = np.radians(axis)                                     # 윤곽의 한쪽 끝만 잘린 것인지. 공구가 밀렸으면 양 끝이 함께 옮겨진다
        s = (np.asarray(flat, float) - middle) @ [np.cos(a), np.sin(a)]
        ends = sorted(abs(new - old) for new, old in zip((s.min(), s.max()), self.kept_ends))
        return bool(abs(moved @ [-np.sin(a), np.cos(a)]) <= SAME and ends[0] <= SAME and ends[1] <= CUT)

    def paint(self, img):
        img = self.paint_holes(super().paint(img))
        if self.found is None or self.center_at is None:
            return img
        T = self.camera(self.robot.posj())
        for p, color in ((self.area_at, (150, 150, 150)), (self.center_at, (200, 40, 200))):
            if p is not None and (p is self.center_at or np.hypot(*(p[:2] - self.center_at[:2])) > 1) and (p - T[:3, 3]) @ T[:3, 2] > 50:
                at = tuple(int(t) for t in np.clip(self.project(T, p[None]), -5000, 5000)[0])
                cv2.circle(img, at, 9, (0, 0, 0), -1)
                cv2.circle(img, at, 7, color, -1)
        return img

    def paint_holes(self, img):
        """찾은 구멍을 주황 원과 '구멍 -97mm'(가운데에서 긴 방향)로 그린다. 크기는 찾은 구멍의 긴 쪽이다."""
        if not self.hole_marks:
            return img
        T = self.camera(self.robot.posj())
        marks = []
        for p, size, at in self.hole_marks:
            if (p - T[:3, 3]) @ T[:3, 2] <= 50:                  # 카메라 뒤나 너무 가까우면 그리지 않는다
                continue
            a = np.r_[T[:3, 0]]                               # 카메라의 가로 방향으로 반지름만큼 옮긴 점으로 픽셀 반지름을 잰다
            c, e = np.clip(self.project(T, np.array([p, p + a * size / 2])), -5000, 5000)
            r = max(6, int(np.hypot(*(e - c))))
            u, v = (int(t) for t in c)
            cv2.circle(img, (u, v), r + 3, (0, 0, 0), 5)
            cv2.circle(img, (u, v), r + 3, (0, 140, 255), 3)
            marks.append((f"구멍 {at:+.0f}mm", u + r + 8, v - 14, (0, 140, 255), 28))   # 글꼴은 22, 28만 있다(tool_shoot.Pen)
        pen = getattr(self, "pen", None)                      # 가상 시험의 가짜에는 글꼴이 없다
        if pen is None:
            for text, x, y, color, _ in marks:
                cv2.putText(img, text.replace("구멍", "hole"), (int(x), int(y) + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            return img
        return pen.write(img, marks) if marks else img

    def look(self, text):
        shot = super().look(text)
        self.bgr = shot[0]                                   # 구멍을 찾을 때 처음 사진의 컬러도 쓴다
        self.colors = [*self.colors[-3:], (shot[1], shot[0])]
        return shot

    def aim(self, dep, q):
        """run에서 처음 찾을 때는 잡을 곳을 정하기 전에 구멍부터 가까이 찍어 찾는다. 그래서 잡을 곳은 구멍을 피해 한 번만 정하고,
        Enter를 묻는 화면에 구멍과 함께 보인다(2026-12-30 사용자 요청: 구멍 전에 잡을 곳을 한 번 더 정하던 것을 없앤다)."""
        self.kept = self.kept_ends = None                    # 앞에서 정한 자리는 Enter 전후로만 이어 쓴다. 내려놓을 때 밀린 공구에 옛 좌표를 쓰면 잡을 때마다 자리가 옮겨진다
        if self.asked and self.find_holes:                   # 공구를 돌려 놓았으면 앞의 구멍은 반대쪽 끝일 수 있다. 구멍부터 다시 찾는다
            self.hole_shot, self.holes, self.hole_list, self.hole_marks = None, (), (), ()
        self.asked = True
        if self.find_holes and self.hole_shot is None and not self.checking:
            self.look_holes(dep, q)
        return super().aim(dep, q)

    def look_holes(self, dep, q):
        """공구 전체 윤곽만 찾고, 손목 카메라를 공구 양 끝 위로 내려 가까이 찍어 구멍을 찾은 뒤 처음 자리로 돌아온다(Balance.close_shots).
        구멍 자리는 그 윤곽의 가운데와 긴 방향으로 잰다. 팔은 공중에서만 움직인다."""
        lines, bgr = self.outlines, getattr(self, "bgr", None)
        f = self.found = find(dep, self.K, self.camera(q), self.table, q, self.roi, self.outlines)
        self.hole_shot = dict(bgr=getattr(self, "bgr", None), dep=dep, T=self.camera(q), found=f)
        self.show("구멍을 찾으러 공구 양 끝을 가까이 봅니다")
        try:
            self.hole_shot["close"] = self.close_shots()
            got, drawn = self.hole_shot["holes"] = self.close_holes()
        finally:
            self.found = None                                # 잡을 곳은 aim이 다시 정한다
            self.outlines, self.bgr = lines, bgr             # 가까이 찍으며 바뀐 것을 처음 사진의 것으로 되돌린다. 잡을 곳은 처음 깊이로 정하는데
                                                             # 윤곽이 다른 자리의 것이면 버려져, 뭉개진 깊이 윤곽을 썼다(2026-12-30 15:23 실기)
        if drawn:
            folder = os.path.join(settings.DATA_DIR, time.strftime("grab_holes_%m%d_%H%M%S"))
            os.makedirs(folder, exist_ok=True)
            for name, img in drawn:
                cv2.imwrite(os.path.join(folder, name), img)
            log.info(f"구멍을 그린 사진: {folder}")
        mid, self.hole_deg = f.middle, f.grasp.handle_deg
        got = self.biggest_hole(got, mid)
        if not got:                                          # 색으로 못 찾으면 동그란 고리를 찾는다
            top = f.floor + f.top
            rings = [h for c in self.hole_shot["close"]
                     for h in ring_holes(c["bgr"], c["dep"], self.close_outline(f, self.hole_shot["T"], c["T"], 0.0), self.K, c["T"], f.floor, top)]
            rings = [h for h in rings if abs(register_hole.along((h.x, h.y), mid, self.hole_deg)) >= HOLE_FAR]
            got = sorted(rings, key=lambda h: h.width)[:1]   # 고리의 바깥 테두리를 함께 찾기도 한다. 작은 쪽이 구멍이다
            if got:
                log.info("색으로는 못 찾아 동그란 고리의 어두운 안쪽 벽과 깊이로 찾았습니다.")
        self.holes = tuple((register_hole.along((h.x, h.y), mid, self.hole_deg), float(max(h.width, h.length))) for h in got)
        self.hole_list = [dict(at_mm=round(h_at, 1), width_mm=round(float(h.width), 1), length_mm=round(float(h.length), 1), by=h.by)
                          for h, (h_at, _) in zip(got, self.holes)]
        if not got:
            log.warning("구멍을 찾지 못했습니다. 끝에 구멍이 있는 공구면 Enter 대신 r을 눌러 다시 찾으세요. 구멍을 모르면 고무 손잡이를 고를 수 있습니다.")
        top = f.floor + f.top
        self.hole_marks = tuple((np.array([h.x, h.y, top]), size, h_at) for (h_at, size), h in zip(self.holes, got))
        for (h_at, size), h in zip(self.holes, got):
            log.info(f"구멍: 가운데에서 {h_at:+.0f}mm, 폭 {h.width:.1f} x {h.length:.1f}mm. 잡을 곳은 이 구멍을 피해 정합니다.")

    def biggest_hole(self, got, mid):
        """찾은 것 가운데 가장 넓은 하나만, 그것이 공구 가운데에서 HOLE_FAR 넘게 떨어져 있을 때만 구멍으로 본다. 아니면 구멍 없음.
        2026-12-30 실기: 몽키 고리(13x14mm, -91mm) 말고 목의 나사 둘레(9x10mm +29mm, 4x6mm +33mm)도 구멍으로 잡혔다(사용자 요청)."""
        if not got:
            return []
        big = max(got, key=lambda h: h.area)
        at = register_hole.along((big.x, big.y), mid, self.hole_deg)
        for h in got:
            if h is not big:
                log.info(f"구멍으로 보지 않음: 폭 {h.width:.1f} x {h.length:.1f}mm, 가운데에서 "
                         f"{register_hole.along((h.x, h.y), mid, self.hole_deg):+.0f}mm (가장 넓은 것만 봄)")
        if abs(at) < HOLE_FAR:
            log.info(f"가장 넓은 것(폭 {big.width:.1f} x {big.length:.1f}mm)이 가운데에서 {at:+.0f}mm로 {HOLE_FAR:.0f}mm보다 가까워 구멍이 없다고 봅니다.")
            return []
        return [big]

    def level(self):
        """웹캠으로 두 번 잰 기울기로 잘 잡았는지. (GOOD_TILT 안인지 또는 None(못 잼), 설명, 평균 기울기)"""
        a, b = self.webcam_angles()
        mean = webcam_mean((a, b))
        if mean is None:
            said = "못 잼" if a is None or b is None else f"두 번 잰 것이 {a:+.1f}도, {b:+.1f}도로 너무 다름"
            return None, f"웹캠 수평 확인: {said}", mean
        if abs(mean) <= GOOD_TILT:
            return True, f"웹캠 수평 확인: 잘 잡음({mean:+.1f}도, {GOOD_TILT:.0f}도 안)", mean
        return False, (f"웹캠 수평 확인: 많이 기울어짐({mean:+.1f}도, {GOOD_TILT:.0f}도 넘음, "
                       f"{'화살표 쪽이 올라감' if mean > 0 else '화살표 반대쪽이 올라감'}). 기록만 합니다"), mean

    def note_result(self, ok, why):
        """웹캠으로 잰 뒤 무게와 수평 판단을 알리고 meta.json의 grab에 더 적는다. (수평인지, 설명)"""
        flat, said, mean = self.level()
        v, s = self.verdict, self.spot
        grams = None if v is None else float(v.weight) / 9.80665e-3
        weight = f"무게 {grams:.0f}g(든 것 - 빈손 토크)" if grams is not None else "무게 못 잼"
        log.info(f"{said}. {weight}")
        grip_at, deg = self.grip_now()
        holes = [dict(h, at_mm=round(at, 1)) for h, (at, _) in zip(self.hole_list, self.holes_at(deg))]
        self.result = dict(grip_mm=round(grip_at, 1), axis_deg=round(deg, 1), center=s.why if s else "",
                           weight_g=None if grams is None else round(grams, 1), level=flat,
                           tilt_deg=None if mean is None else round(mean, 2), level_limit_deg=GOOD_TILT, holes=holes,
                           hole_to_grip_mm=[round(grip_at - h["at_mm"], 1) for h in holes])
        if self.saved is not None and (self.saved / "meta.json").exists():
            file = self.saved / "meta.json"
            meta = json.loads(file.read_text(encoding="utf-8"))
            meta["grab"] = self.result
            file.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return bool(flat), f"{said}, {weight}"

    def once(self):
        """정한 곳을 끝까지 오므려 잡는다. 웹캠을 쓰면(webcam_tilt.Side가 앞에 끼면) 웹캠 앞으로 옮겨 수평인지 보고 무게를 잰다.
        아니면 LIFT만 들어 HOLD초 버틴 뒤 RELEASE 위에서 내려놓는다. (성공했는지, 까닭)"""
        self.asked = False                                   # 잡고 내려놓은 뒤에는 구멍을 다시 찾지 않는다
        if self.side_eye:
            self.saved = self.verdict = None
            ok, why = Tilt.once(self)                        # 잡기, 들기, 웹캠 앞에서 재기(both), 내려놓기, 빈손으로 재기, 기록(conclude)
            if self.saved is None:                           # 도중에 놓쳤다
                self.asked = True                            # 떨어지며 돌았거나 사람이 다시 놓는다. 구멍부터 다시 찾는다
                return False, why
            return self.note_result(ok, why)
        g = self.found.grasp
        self.travel(self.path, "이동: 공구 위로")
        width, _ = self.fingers(g.open_to)
        if abs(width - g.open_to) > 5:
            raise Stop(f"손가락이 {g.open_to:.0f}mm로 벌어지지 않았습니다(지금 {width:.0f}mm).")
        self.line(self.z, "이동: 내려가기")
        width, gripped = self.fingers(g.close_to)
        if not self.caught(width, gripped):
            self.asked = True
            self.fingers(g.open_to)
            self.line(self.z + ABOVE, "이동: 올라가기")
            return False, f"잡지 못함, 오므린 폭 {width:.1f}mm"
        self.held, why = width, f"오므린 폭 {width:.1f}mm"
        try:
            self.line(self.z + LIFT, LIFTING)
            end = time.monotonic() + HOLD
            while time.monotonic() < end:
                self.show("들고 있는지 확인하는 중")
                self.check_held()
            why += f", 든 뒤 {self.rg.width():.1f}mm"
            self.line(self.z + RELEASE, "이동: 내려놓기")
        except Dropped as e:
            self.asked = True
            self.rise_empty()
            return False, f"{why}, {e}"
        self.held = None
        self.fingers(g.open_to)
        self.line(self.z + ABOVE, "이동: 올라가기")
        return True, why

    def ask(self, text, note, draw=None):
        """잡을지 물을 때, 구멍을 못 찾았으면 화면에도 알린다."""
        if note == "잡을 곳을 보세요" and self.find_holes and not self.holes and self.path is not None:
            text, note = "  [구멍 못 찾음: 구멍이 있는 공구면 r] " + text.strip() + " ", "구멍 못 찾음. 구멍이 있으면 r"
        return super().ask(text, note, draw)

    def run(self, times=1):
        Pick.run(self, times)                                # Balance.run(옮겨 잡으며 무게중심 찾기)은 쓰지 않는다

    def check(self):
        self.checking = True
        self.connect_gripper()
        self.begin()
        self.bgr, dep, q = self.shots[0]
        self.aim(dep, q)
        os.makedirs(settings.DATA_DIR, exist_ok=True)
        path = os.path.join(settings.DATA_DIR, time.strftime("grab_check_%m%d_%H%M%S.png"))
        cv2.imwrite(path, self.paint(self.bgr.copy()))
        cv2.imwrite(path.replace(".png", "_raw.png"), self.bgr)      # 덧그리지 않은 것과 깊이. 중심 계산을 다시 시험할 때 쓴다
        cv2.imwrite(path.replace(".png", "_depth.png"), dep)
        log.info(f"그린 사진: {path}")
        self.ask("  보라 점이 잡을 곳을 정한 중심, 회색 점이 면적 중심, 파란 막대가 잡을 곳, 흰 점이 공구의 가운데, "
                 "빨간 화살표가 긴 방향(x)입니다. 다 봤으면 Enter: ", "잡을 곳")


def parse(argv=None):
    p = argparse.ArgumentParser(prog="tool_grab", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("check", "run"))
    p.add_argument("times", nargs="?", type=int, default=1, help="run에서 잡아 볼 횟수")
    p.add_argument("--tool", default="", help="기록에 적을 이름. 영문, 숫자, -만")
    p.add_argument("--center", choices=("volume", "area"), default="volume", help="잡을 곳을 정할 중심. 기본은 부피 중심")
    grip_options(p, deep=CLEAR, low=-1.0)
    p.add_argument("--no-yolo", action="store_true", help="윤곽도 깊이로만 찾는다")
    p.add_argument("--no-holes", action="store_true", help="잡기 전에 구멍을 가까이 찍어 찾지 않는다")
    p.add_argument("--no-webcam", action="store_true", help="웹캠 앞에서 수평을 보지 않고 그 자리에서 들어 본다")
    p.add_argument("--note", default="")
    p.add_argument("--web", action="store_true")
    a = p.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9-]*", a.tool):
        p.error("--tool에는 영문, 숫자, -만 쓸 수 있습니다")
    if not 1 <= a.times <= 10:
        p.error("횟수는 1~10입니다")
    a.ask, a.weight_g, a.heavy = False, None, None           # Balance가 읽는 값. 여기서는 쓰지 않는다
    return a


class FacesHole:
    """webcam_tilt.Side보다 앞에 끼워, Side.fits(웹캠 앞 보는 자리)보다 먼저 손목 카메라가 구멍 쪽을 향하는 자세인지 본다."""

    def fits(self, above, down):
        return self.camera_toward_hole(down) and super().fits(above, down)


class SideGrab(FacesHole, Side, Grab):
    """잡고 홈 자세 높이로 들어 웹캠으로 기울기를 본다"""


def main():
    a = parse()
    for k in (signal.SIGHUP, signal.SIGTERM):                # SSH가 끊겨도 정지 명령을 보내고 끝나게
        signal.signal(k, signal.default_int_handler)
    webcam = a.what == "run" and not a.no_webcam
    if webcam:                                               # 웹캠과 YOLO는 run에서만 켠다(Side.connect_gripper)
        torque_log.OUT.mkdir(parents=True, exist_ok=True)    # MSI의 gt_try처럼 저장소 밖에서 돌려도 기록할 곳을 만든다
    g = (SideGrab if webcam else Grab)(settings.load())
    g.options, g.roi, g.force, g.clear, g.yolo, g.center = a, WHOLE, a.force, a.clear, not a.no_yolo, a.center
    g.find_holes = not a.no_holes
    try:
        if a.web or os.getenv("SSH_CONNECTION"):
            g.web = Web(g.ros.node)
        g.check() if a.what == "check" else g.run(a.times)
    except grip.GripError as e:
        raise Stop(str(e))
    finally:
        g.close()


def cli():
    start(main)


if __name__ == "__main__":
    sys.exit(cli())
