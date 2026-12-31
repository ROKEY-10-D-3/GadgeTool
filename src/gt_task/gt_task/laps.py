"""한 번의 '정리해'에서 어디에 몇 초가 걸렸는지 잰다. 안쪽에서 따로 잰 시간은 바깥에서 뺀다."""
import json
import time
from contextlib import contextmanager

from rclpy.logging import get_logger

log = get_logger("laps")

KINDS = ("연결", "촬영", "인식", "길 계산", "이동", "집기", "걸기", "그 밖")


class Laps:
    def __init__(self, clock=time.monotonic):
        self.clock, self.rows, self.inner = clock, {}, []
        self.who = "준비"         # 지금 재는 줄. 공구 이름이나 준비, 확인

    @contextmanager
    def __call__(self, kind):
        begin = self.clock()
        self.inner.append(0.0)
        try:
            yield
        finally:
            spent = self.clock() - begin
            row = self.rows.setdefault(self.who, dict.fromkeys(KINDS, 0.0))
            row[kind] += spent - self.inner.pop()
            if self.inner:
                self.inner[-1] += spent

    @contextmanager
    def of(self, who):
        """who의 줄에 적는다. 따로 재지 않은 시간은 '그 밖'이 된다."""
        before, self.who = self.who, who
        try:
            with self("그 밖"):
                yield
        finally:
            self.who = before

    def text(self):
        lines = [f"{who} {sum(row.values()):.0f}초: " + ", ".join(f"{k} {v:.1f}" for k, v in row.items() if v >= 0.05) for who, row in self.rows.items()]
        return "\n".join([f"걸린 시간 {sum(sum(r.values()) for r in self.rows.values()):.0f}초", *("  " + line for line in lines)])

    def save(self, folder):
        try:
            with open(f"{folder}/times.json", "w") as f:
                json.dump({w: {k: round(v, 2) for k, v in row.items()} for w, row in self.rows.items()}, f, ensure_ascii=False, indent=1)
        except OSError as why:                                   # 못 적어도 작업의 결과는 그대로 둔다
            log.warning(f"걸린 시간을 쓰지 못했습니다: {why}")


class Timed:
    """로봇 동작 앞에 끼워 시간을 잰다. 동작은 바꾸지 않는다."""
    laps = Laps()                 # Tidying이 그때그때의 것으로 바꾼다

    def look(self, note):
        with self.laps("촬영"):
            return super().look(note)

    def travel(self, *args):
        with self.laps("이동"):
            return super().travel(*args)

    def go_home(self, *args):
        with self.laps("이동"):
            return super().go_home(*args)

    def joint_to(self, *args):
        with self.laps("이동"):
            return super().joint_to(*args)

    def yolo(self):
        with self.laps("인식"):
            return super().yolo()

    def aim(self, *args):
        with self.laps("길 계산"):
            return super().aim(*args)

    def pick_up(self):
        with self.laps("집기"):
            return super().pick_up()

    def hang_up(self):
        with self.laps("걸기"):
            return super().hang_up()
