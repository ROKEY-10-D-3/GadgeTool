"""공구를 쥐고 멈춘 뒤, 사람이 당기는지 힘만 보고 판단한다. 로봇은 움직이지 않는다. 초, N, 로봇 받침대 기준.

사람이 어디 있는지 모르므로 수평이면 어느 방향이든 당긴 것으로 본다. 미는 것과는 구분하지 못한다.
위아래 힘은 손을 걸치기만 해도 생기므로 보지 않는다.
"""
import numpy as np

EPS = 1e-6      # 0.1초를 세 번 더하면 0.3초보다 조금 작아지는 경우를 포함한다

SETTLE, WAIT, RELEASE, STOP = "기준 재기", "기다림", "놓기", "멈춤"


class Pull:
    """멈출 때마다 새로 만들고, 힘을 읽을 때마다 update를 부른다. '놓기'와 '멈춤'은 한 번 나오면 바뀌지 않는다.
    '멈춤'이면 놓지 말고 계속 쥔다. 다시 기다리려면 새로 만든다.
    """

    # 문턱은 모두 실기 전 추정값이다. 가만히 있을 때 수평 힘은 최대 0.73N 흔들렸다(12-28 실기 기록 11번).
    def __init__(self, started, *, pull=4.0, hold=0.3, settle=0.5, measure=1.0, steady=1.5,
                 rest=3.0, gap=0.3, timeout=15.0):
        limits = (pull, hold, settle, measure, steady, rest, gap, timeout)
        if not np.isfinite(started) or not all(np.isfinite(v) and v > 0 for v in limits):
            raise ValueError("시작 시각과 문턱을 확인하세요.")
        self.pull, self.hold = pull, hold
        self.measure, self.steady, self.rest = measure, steady, rest
        self.gap, self.timeout = gap, timeout
        self.begin = started + settle         # 멈춘 직후의 흔들림은 버린다
        self.end = self.begin + measure + timeout
        self.last = self.fresh = started      # 마지막으로 읽은 시각, 값이 마지막으로 바뀐 시각
        self.previous = self.base = self.since = self.done = None
        self.samples = []
        self.strength = 0.0                   # 기준보다 늘어난 수평 힘. 화면과 기록용

    def finish(self, verdict, reason):
        self.since, self.done = None, (verdict, reason)
        return self.done

    def update(self, stamp, force):
        """읽은 시각과 (Fx, Fy, Fz, ...)를 받아 (판단, 이유)를 돌려준다."""
        if self.done:
            return self.done
        f = np.asarray(force, float)
        if f.ndim != 1 or len(f) < 3 or not np.isfinite(f[:3]).all() or not np.isfinite(stamp) or stamp < self.last:
            return self.finish(STOP, "힘 값이나 시각 이상")
        f, self.last = f[:3].copy(), stamp

        # 같은 값이 다시 오면 센서가 새로 잰 것이 아니므로 세지 않는다.
        new = self.previous is None or not np.array_equal(f, self.previous)
        late = stamp - self.fresh > self.gap + EPS
        if late:
            self.since = None
            if self.base is None:
                self.samples = []
        if new:
            self.previous, self.fresh = f, stamp

        if self.base is None:
            return self.rest_force(stamp, f, new)
        if stamp >= self.end:
            return self.finish(STOP, "당기지 않음")
        if not new:
            return WAIT, "힘 값이 멈춤" if late else "새 힘 값을 기다림"

        self.strength = float(np.hypot(*(f - self.base)[:2]))
        if self.strength < self.pull:
            self.since = None
            return WAIT, "당기기를 기다림"
        if self.since is None:
            self.since = stamp
        if stamp - self.since >= self.hold - EPS:
            return self.finish(RELEASE, f"{self.strength:.1f}N으로 당김")
        return WAIT, "당기는 시간 확인 중"

    def rest_force(self, stamp, f, new):
        """가만히 있을 때의 힘. 흔들리면 처음부터 다시 잰다."""
        if stamp >= self.end:
            return self.finish(STOP, "기준을 재지 못함")
        if stamp < self.begin or not new:
            return SETTLE, "흔들림이 멎기를 기다림" if stamp < self.begin else "새 힘 값을 기다림"
        self.samples.append((stamp, f))
        values = np.array([v for _, v in self.samples])
        if np.ptp(values, axis=0).max() > self.steady:
            self.samples = [(stamp, f)]
            return SETTLE, "힘이 흔들려 다시 잼"
        if stamp - self.samples[0][0] < self.measure - EPS:
            return SETTLE, "가만히 있을 때의 힘을 재는 중"
        base = values.mean(axis=0)
        # 이미 당기는 중에 기준을 잡으면, 손을 뗄 때 힘이 바뀌어 공구를 떨어뜨린다.
        if np.hypot(*base[:2]) > self.rest:
            self.samples = []
            return SETTLE, "공구에서 손을 떼야 함"
        self.base, self.end = base, stamp + self.timeout
        return WAIT, "당기기를 기다림"
