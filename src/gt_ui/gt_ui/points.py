"""관리자가 저장한 로봇 위치. 기록 폴더의 ui_points.json에 남는다."""
import json
import os
import threading
import time

from gt_ui.moves import Refused

HOME = "처음 자세"


class Points:
    def __init__(self, file):
        self.file, self.lock, self.items = file, threading.Lock(), {}
        if os.path.exists(file):
            with open(file, encoding="utf-8") as f:
                self.items = json.load(f)

    def all(self):
        with self.lock:
            return [self.home(), *self.items.values()]

    @staticmethod
    def home():
        return {"name": HOME, "posj": [0.0, 0.0, 90.0, 0.0, 90.0, 0.0], "posx": None, "tcp": "", "saved": "", "fixed": True}

    def get(self, name):
        if name == HOME:
            return self.home()
        with self.lock:
            if name not in self.items:
                raise Refused(f"저장한 위치가 없습니다: {name}")
            return self.items[name]

    def save(self, name, posj, posx, tcp, replace=False):
        name = str(name or "").strip()
        if not 1 <= len(name) <= 20:
            raise Refused("이름은 1~20자로 쓰세요.")
        with self.lock:
            if name == HOME or (name in self.items and not replace):
                raise Refused(f"이미 있는 이름입니다: {name}")
            self.write({**self.items, name: {
                "name": name, "posj": [round(float(v), 3) for v in posj], "posx": [round(float(v), 3) for v in posx],
                "tcp": tcp, "saved": time.strftime("%Y-%m-%d %H:%M")}})

    def delete(self, name):
        with self.lock:
            if name not in self.items:
                raise Refused(f"지울 수 없는 위치입니다: {name}")
            self.write({k: v for k, v in self.items.items() if k != name})

    def write(self, items):
        """쓰다가 꺼져도 앞의 파일이 남게 새 파일을 다 쓴 뒤 바꾼다."""
        with open(self.file + ".new", "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False, indent=1)
        os.replace(self.file + ".new", self.file)
        self.items = items
