"""드라이버와 쇠줄은 후크가 아니라 꽂이에 둔다. '정리해'가 칸에 꽂고, '드라이버 가져와'가 뽑아서 건넨다.

집고 꽂고 뽑는 일은 gt_control의 holder_put과 holder_take가 한다. 여기서는 말로 시킬 때 묻지 않고, 멈추고, 알리는 것만 더한다."""
import json
from pathlib import Path

import cv2
import numpy as np

from gt_control.holder import holder_plan
from gt_control.holder.holder_put import PLACE, Put
from gt_control.holder.holder_take import Take, above, lumps
from gt_task.laps import Timed
from gt_task.no_enter import NoEnter

LIFTED = 60.0                 # 책상보다 이만큼(mm) 위에 보이면 책상에 누운 것이 아니라 꽂이에 선 것이다. 누운 공구의 두께는 20쯤이다


class VoicePut(Timed, NoEnter, Put):
    """책상의 드라이버나 쇠줄을 꽂는다."""
    lowered = False           # 칸에 넣기 시작했다. 놓은 뒤에도 뒤로 빠져 홈포즈에 올 때까지는 손이 꽂이 옆에 있다

    def ask(self, text, note):
        if self.quiet and note == "칸 위":                    # 말로 시켰으면 칸 위에서 멈추지 않는다. 걸리면 holder_put.PUSH에서 멈춘다
            self.check_stop()
            return ""
        return super().ask(text, note)

    def closing(self, width):
        return self.found is not None and width <= self.found.grasp.close_to

    def fingers(self, width):
        self.engaged = self.engaged or self.closing(width)
        got, gripped = super().fingers(width)
        if not self.closing(width) and not self.lowered and not gripped and got >= width - 5:
            self.engaged = False                             # 못 잡아서 다시 벌렸다
        return got, gripped

    def put_in(self):
        self.lowered = True
        super().put_in()
        self.engaged = self.lowered = False

    def close(self):
        self.eyes = None                                     # 모델은 Tidying이 켜고 끈다
        super().close()


class VoicePull(NoEnter, Take):
    """꽂이에서 뽑아 건넨다."""
    stuck, giving, gave = None, False, False

    def closing(self, width):
        return self.stuck is not None and width < self.stuck.width

    def aim_take(self, shots):
        self.tell("확인 중", "꽂이에서 뽑을 길을 계산하고 있어요.")
        super().aim_take(shots)

    def follow(self, path, note, *speed):
        self.engaged = True                                  # 다가가기 시작하면 손이 꽂이 옆에 있다
        super().follow(path, note, *speed)

    def back_off(self):
        super().back_off()
        self.engaged = False

    def give(self):
        self.giving = True
        self.tell("확인 대기", "손을 떼고 잠시 기다린 뒤, 공구를 잡고 옆으로 살짝 당겨 주세요.")
        super().give()

    def open_to(self, width):
        super().open_to(width)
        if self.giving:
            self.engaged, self.gave = False, True            # 여기서부터는 빈손이다


def slots(scene):
    """칸들. 꽂이가 없는 작업장이면 None"""
    return holder_plan.load(scene)[0] if (Path(scene) / "holders.json").is_file() else None


def photos(folder):
    """책상 사진들의 [(깊이, K, 카메라 자세)]와 책상 높이. 마지막은 걸이판이라 뺀다"""
    data, out = json.loads((Path(folder) / "views.json").read_text()), []
    for view in data["views"][:-1]:
        depth = cv2.imread(str(Path(folder) / f"{view['name']}_depth.png"), -1)
        out.append(None if depth is None else (depth.astype(float), np.array(data["K"], float), np.array(view["camera"], float)))
    return out, float(data["table"])


def lies(outline, shot, table):
    """윤곽(픽셀) 안의 물건이 책상에 누워 있는지. 꽂이에 선 공구도 책상 사진에 찍힌다. 깊이를 모르면 누운 것으로 본다"""
    if shot is None:
        return True
    depth, K, T = shot
    mask = cv2.fillPoly(np.zeros(depth.shape[:2], np.uint8), [np.int32(np.rint(outline))], 1) > 0
    v, u = np.nonzero(mask & (depth > 0))
    if len(v) < 50:
        return True
    z = depth[v, u]
    high = ((u - K[0, 2]) / K[0, 0] * T[2, 0] + (v - K[1, 2]) / K[1, 1] * T[2, 1] + T[2, 2]) * z + T[2, 3]
    return bool(np.median(high) < table + LIFTED)


def filled(shots, cells):
    """입구 위로 무언가 나온 칸 번호들. 입구에 가장 가까운 점들이 있는 칸으로 친다"""
    P, out = above([s for s in shots if s is not None], cells) if any(s is not None for s in shots) else np.zeros((0, 3)), set()
    for part in lumps(P) if len(P) else ():
        low = np.median(part[part[:, 2] < part[:, 2].min() + 10], 0)
        out.add(min(cells, key=lambda i: abs(cells[i].center[0] - low[0])))
    return out


def order(names, full):
    """(꽂을 차례, {못 꽂는 공구: 까닭}). 1번 칸이 차 있으면 2번 칸에 손이 들어갈 자리가 없다"""
    todo, failed = [], {}
    for name in (n for n in PLACE if n in names):
        if PLACE[name] in full:
            failed[name] = f"꽂이 {PLACE[name]}번 칸에 이미 다른 것이 꽂혀 있어요"
        elif name == "screwdriver" and PLACE["file"] in full:
            failed[name] = "옆 칸의 쇠줄을 먼저 빼 주세요. 손이 들어갈 자리가 없어요"
        else:
            todo.append(name)
    return todo, failed
