"""공구 작업 안내. 발행이 늦어져도 작업과 정지 스레드는 기다리지 않는다."""
import threading
import time

from rclpy.logging import get_logger
from std_msgs.msg import String

log = get_logger("tool_task")
IDLE = "공구를 가져오거나 걸어 달라고 말해 주세요."
SECONDS = {"완료": 5, "취소": 5, "거절": 10, "중단": 10}
ENTER = "로봇 노트북의 터미널에서 Enter를 눌러야 진행해요."


def question(text, note):
    before, _, keys = text.strip().partition("Enter")
    before = before.strip().removesuffix("실제로도 그러면").removesuffix("맞으면").strip()
    step = keys.partition("=")[2].split(",")[0].strip()
    step = step.replace("홈포즈", "처음 자세")
    if before == "팔 둘레를 비우고" or step == "둘레를 비우고 처음 자세로":
        before = "처음 자세로 돌아갈 때 팔 둘레가 비어 있는지 확인해 주세요."
    elif before == "치운 뒤":
        before = "이동할 길을 막는 물건을 치워 주세요."
    elif before == "공구를 다시 놓고":
        before = "다시 찾을 수 있게 공구를 놓아 주세요."
    elif step == "책상에 놓기 전에 확인하고 벌리기":
        before = "손가락을 벌리기 전에 책상에 공구를 놓아도 되는지 확인해 주세요."
    elif not before:
        before = f"다음 동작 · {step or note}. 주변을 확인해 주세요."
    elif step in ("걸기", "뒤로 빠지기"):
        before = f"{step} 전 확인 · {before}"
    return f"{before}\n{ENTER}"


class TaskState:
    def __init__(self, node):
        self.runs = None                                         # gt_task.runs.RunLog. 있으면 단계마다 시간을 적는다
        self.lock = threading.Lock()
        self.changed = threading.Event()
        self.closed = False
        self.kind, self.text = "대기", IDLE
        self.until = self.extra = 0
        self.stopping = False
        try:
            self.pub = node.create_publisher(String, "task_state", 10)
            self.thread = threading.Thread(target=self.run, daemon=True)
            self.thread.start()
        except Exception as error:
            self.thread = None
            log.warning(f"작업 상태를 보낼 수 없습니다: {error}")

    def tell(self, kind, text):
        with self.lock:
            if self.kind == "잠김":
                return
            if self.runs:
                self.runs.step(kind, text)
            self.kind, self.text = kind, text
            self.until = time.monotonic() + SECONDS[kind] if kind in SECONDS else 0
            if self.until or kind == "잠김":
                self.stopping, self.extra = False, 0
            self.changed.set()

    def notice(self, stopping=False):
        with self.lock:
            if self.kind not in ("확인 중", "이동 중", "확인 대기"):
                return
            if stopping:
                self.stopping = True
            else:
                self.extra = time.monotonic() + 10
            self.changed.set()

    def current(self):
        with self.lock:
            now = time.monotonic()
            if self.until and now >= self.until:
                return "대기", IDLE
            if self.stopping:
                return "확인 중", "멈춤 요청을 받았어요."
            extra = "\n작업 중이라 새 요청을 받지 않았어요." if now < self.extra else ""
            return self.kind, self.text + extra

    def run(self):
        while True:
            self.changed.clear()
            if self.closed:
                return
            kind, text = self.current()
            next_time = time.monotonic() + 1
            try:
                self.pub.publish(String(data=f"[tool_task] {kind} · {text}"))
            except Exception as error:
                log.warning(f"작업 상태를 보내지 못했습니다: {error}", throttle_duration_sec=5.0)
            self.changed.wait(max(0, next_time - time.monotonic()))

    def close(self):
        self.closed = True
        self.changed.set()
        if self.thread:
            self.thread.join(1)
