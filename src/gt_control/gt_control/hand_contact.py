"""전달 자리에서 멈춘 뒤의 수령 판단. 로봇 받침대 기준, 초, mm, N, Nm."""
from math import inf, nextafter
from typing import NamedTuple

import numpy as np

GAP = 40.0       # 손바닥에서 공구 밑면까지
MARGIN = 10.0    # 집게와 손 사이에 남길 옆 여유


def _until(stamp, interval):
    # 0.7 + 0.2가 0.9보다 한 칸 작게 반올림되는 경우를 포함한다.
    return nextafter(stamp + interval, inf)


class Hand(NamedTuple):
    visible: bool
    open: bool
    wrapped: bool
    center: tuple
    stamp: float


class Contact:
    """정지할 때마다 새로 만든다. weight는 모형 공구의 무게(N), stopped는 정지 시각이다.
    palm은 경로를 계산한 손 중심(생략하면 첫 영상), clear는 Plan.clear, lift는 plan의 gap이다.
    '말하기'가 나오면 이유를 읽고, 그동안에도 update를 계속 부른다. 말이 끝나면 spoken을 부른다.
    """

    # 문턱의 기본값은 모두 실기 전 추정값이다.
    def __init__(self, weight, stopped, *, samples=3, ratio=0.7, hold=0.3, side=1.0,
                 torque=0.4, shock=5.0, drift=25.0, height=15.0, age=0.2, gap=0.2,
                 timeout=5.0, speech=3.0, palm=None, clear=10.5, margin=MARGIN, lift=GAP):
        limits = (weight, ratio, hold, side, torque, shock, drift, height, age, gap,
                  timeout, speech, clear, margin, lift)
        if not isinstance(samples, int) or samples < 2 or not np.isfinite(stopped) or not all(np.isfinite(v) and v > 0 for v in limits):
            raise ValueError("정지 시각과 문턱, 기준 표본 수를 확인하세요.")
        self.palm = None if palm is None else np.array(palm, float)
        if self.palm is not None and (self.palm.shape != (3,) or not np.isfinite(self.palm).all()):
            raise ValueError("경로를 계산한 손 중심을 확인하세요.")
        self.lift, self.spare = lift, clear - margin
        self.samples, self.support, self.hold = samples, weight * ratio, hold
        self.side, self.torque, self.shock = side, torque, shock
        self.drift, self.height = drift, height
        self.age, self.gap, self.speech = age, gap, speech
        self.last = self.fresh = stopped
        self.end = stopped + timeout
        self.rest = []
        self.frame = self.previous = self.base = self.since = None
        self.wrapped = False
        self.saying = self.said = None
        self.interrupted = False
        self.reason = ""

    def stop(self, reason):
        self.reason = reason
        return "멈춤", reason

    def spoken(self, stamp):
        """말하는 데 쓴 시간만큼 수령 기한을 늦춘다."""
        if self.reason or self.saying is None or stamp < self.saying:
            return
        if not np.isfinite(stamp) or stamp >= self.saying + self.speech:
            return self.stop("말하기 시간 초과")
        self.end += stamp - self.saying
        self.saying = None
        if not self.interrupted:
            self.said = stamp

    def _reset(self):
        # 받침이 끊겨도 하던 말이 끝나야 다음 말을 시작한다.
        if self.saying is not None:
            self.interrupted = True
        self.since = self.said = None

    def _hand(self, hand, now):
        if self.frame is not None and hand.stamp < self.frame:
            if now > _until(self.frame, self.age):
                return self.stop("영상 시각 이상")
            return
        if not hand.visible:
            return self.stop("손이 보이지 않음")
        if not hand.stamp <= now <= _until(hand.stamp, self.age):
            return self.stop("영상 시각 이상")
        center = np.asarray(hand.center, float)
        if center.shape != (3,) or not np.isfinite(center).all():
            return self.stop("손 중심을 모름")
        if self.palm is None:
            self.palm = center.copy()
        dx, dy, dz = center - self.palm
        if self.spare + dy < 0:
            return self.stop("집게와 손 사이 옆 여유 부족")
        if dz < -self.height:
            return self.stop("손이 아래로 벗어남")
        if len(self.rest) < self.samples and (not hand.open or hand.wrapped):
            return self.stop("기준을 재기 전에 손을 접음")
        if self.frame is not None and hand.stamp > _until(self.frame, self.age):
            self._reset()
        # 편 손을 본 뒤에는 그보다 새 영상에서만 감싸 쥠을 인정한다.
        near = np.hypot(dx, dy) <= self.drift and abs(dz - self.lift) <= self.height
        self.wrapped = (hand.stamp != self.frame or self.wrapped) and hand.wrapped and not hand.open and near
        self.frame = hand.stamp

    def update(self, stamp, force, hand, *, now=None):
        """힘 시각, (Fx, Fy, Fz, Mx, My, Mz), Hand를 받아 (판단, 이유). 늦게 읽으면 현재 시각도 준다."""
        if self.reason:
            return "멈춤", self.reason
        latest = max(stamp, self.last)
        if now is None:
            now = latest
        if not np.isfinite([now, stamp]).all() or not latest <= now <= _until(latest, self.gap):
            return self.stop("힘 표본 시각 이상")
        if self.saying is not None:
            if now >= self.saying + self.speech:
                return self.stop("말하기 시간 초과")
        elif now >= self.end:
            return self.stop("수령 시간 초과")
        stopped = self._hand(hand, now)
        if stopped:
            return stopped
        if not self.wrapped or stamp > _until(self.fresh, self.gap):
            self._reset()

        if stamp <= self.last:
            return "기다림", "새 힘 표본을 기다림"
        f = np.array(force, float)
        if f.shape != (6,) or not np.isfinite(f).all():
            return self.stop("힘 표본 이상")
        last, self.last = self.last, stamp
        if np.array_equal(f, self.previous):
            # 시각만 바뀐 구간은 받친 시간에서 뺀다.
            if self.since is not None:
                self.since += max(0, stamp - max(last, self.since))
            return "기다림", "새 힘 표본을 기다림"
        self.fresh, self.previous = stamp, f
        if self.base is None:
            self.base = f
        change = f - self.base
        if np.linalg.norm(change[:3]) > self.shock:
            return self.stop("충격")
        if np.linalg.norm(change[:2]) > self.side:
            return self.stop("옆 힘 초과")
        if np.linalg.norm(change[3:]) > self.torque:
            return self.stop("회전력 초과")
        if len(self.rest) < self.samples:
            if abs(change[2]) >= self.support:
                return self.stop("기준을 재는 동안 힘이 달라짐")
            self.rest.append(f)
            if len(self.rest) == self.samples:
                self.base = np.mean(self.rest, axis=0)
            return "기다림", "정지 기준 측정"
        if change[2] <= self.support or not self.wrapped:
            self._reset()
            return "기다림", "손잡이 높이까지 올려 감싸 쥐고 받쳐야 함"
        if hand.stamp < self.frame:
            return "기다림", "새 영상을 기다림"
        # 힘과 영상이 함께 확인된 구간만 센다.
        if self.since is None:
            self.since = max(stamp, hand.stamp)
        if self.saying is not None:
            return "기다림", "말하는 중"
        if self.said is not None:
            if min(stamp, hand.stamp) > self.said:
                return "놓기", "손잡이를 감싸 쥐고 계속 받침"
            return "기다림", "말이 끝난 뒤 새 힘 표본과 영상을 기다림"
        if min(stamp, hand.stamp) >= self.since + self.hold:
            self.saying = now
            self.interrupted = False
            return "말하기", "놓겠습니다"
        return "기다림", "받치는 시간 확인 중"
