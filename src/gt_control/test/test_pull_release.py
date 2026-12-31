import csv
from pathlib import Path

import numpy as np
import pytest

from gt_control.pick.tool_give import RELEASE, SETTLE, STOP, WAIT, Pull

REST = np.array([-0.8, -0.8, -2.6])      # 망치를 들고 가만히 있을 때의 실기 값
FILES = Path(__file__).parents[3] / "docs/devlog/files"
RECORDS = [p for name in ("empty-hand", "hammer-center", "hammer-left40", "empty-after")
           for p in sorted(FILES.glob(f"2026-12-28-*-{name}/data.csv"))]


class Feed:
    """로봇처럼 0.1초마다 조금씩 다른 힘을 준다."""

    def __init__(self, **kw):
        self.pull, self.t, self.n = Pull(0.0, **kw), 0.0, 0

    def give(self, seconds, *change):
        said = []
        for _ in range(round(seconds / 0.1)):
            self.t += 0.1
            self.n += 1
            wobble = 0.1 * (-1) ** self.n
            said.append(self.pull.update(self.t, REST + (change or (0, 0, 0)) + wobble))
        return said

    def ready(self):
        assert self.give(2.0)[-1] == (WAIT, "당기기를 기다림")
        return self


@pytest.fixture
def feed():
    return Feed().ready()


def verdicts(said):
    return {v for v, _ in said}


@pytest.mark.parametrize("angle", range(0, 360, 30))
def test_수평으로_당기면_어느_방향이든_놓음(feed, angle):
    a = np.radians(angle)
    said = feed.give(0.5, 6 * np.cos(a), 6 * np.sin(a), 0)
    assert [v for v, _ in said] == [WAIT] * 3 + [RELEASE] * 2      # 0.3초가 지나야 놓는다


@pytest.mark.parametrize("change", [(0, 0, -15), (0, 0, 15), (2.5, 0, 0), (2, 2, -10)])
def test_위아래_힘이나_약한_힘에는_놓지_않음(feed, change):
    assert verdicts(feed.give(3, *change)) == {WAIT}


def test_툭_치면_놓지_않음(feed):
    for _ in range(5):
        assert verdicts(feed.give(0.2, 15, 0, 0) + feed.give(0.3)) == {WAIT}


def test_당기다_말면_처음부터_다시_셈(feed):
    feed.give(0.3, 6, 0, 0)
    feed.give(0.1)
    assert verdicts(feed.give(0.3, 6, 0, 0)) == {WAIT}
    assert feed.give(0.1, 6, 0, 0)[0][0] == RELEASE


def test_기준을_재기_전에는_당겨도_놓지_않음():
    feed = Feed()
    assert verdicts(feed.give(3, 6, 0, 0)) == {SETTLE}
    assert "손을 떼야" in " ".join(why for _, why in Feed().give(3, 6, 0, 0))
    assert verdicts(feed.give(0.5)) == {SETTLE}                     # 손을 떼는 순간에도 놓지 않는다
    feed.ready()
    assert feed.give(0.5, 6, 0, 0)[-1][0] == RELEASE


def test_기준을_재는_중에_건드리면_다시_잼():
    feed = Feed()
    feed.give(1.2)
    assert feed.give(0.1, 5, 0, 0)[0] == (SETTLE, "힘이 흔들려 다시 잼")
    assert verdicts(feed.give(0.9)) == {SETTLE}
    feed.ready()


def test_힘_값이_멈추면_놓지_않음(feed):
    stuck = REST + (6, 0, 0)
    for i in range(1, 20):
        assert feed.pull.update(feed.t + i * 0.05, stuck)[0] == WAIT
    feed.t += 1.0
    assert verdicts(feed.give(0.3, 6, 0, 0)) == {WAIT}              # 멈췄던 시간은 세지 않는다
    assert feed.give(0.1, 6, 0, 0)[0][0] == RELEASE


def test_오래_당기지_않으면_쥔_채_멈춤(feed):
    assert feed.give(15)[-1] == (STOP, "당기지 않음")
    assert verdicts(feed.give(1, 6, 0, 0)) == {STOP}                # 새로 만들기 전에는 당겨도 놓지 않는다


def test_계속_흔들려도_끝없이_기다리지_않음():
    feed = Feed()
    for _ in range(100):
        feed.give(0.1, 5, 0, 0)
        feed.give(0.1)
    assert feed.pull.done == (STOP, "기준을 재지 못함")


@pytest.mark.parametrize("stamp, force", [
    (9, (np.nan, 0, 0)), (9, (0, 0)), (np.nan, (0, 0, 0)), (1, (0, 0, 0))])
def test_값이나_시각이_이상하면_멈춤(feed, stamp, force):
    assert feed.pull.update(stamp, force)[0] == STOP


@pytest.mark.parametrize("kw", [{"pull": 0}, {"hold": -1}, {"timeout": np.inf}])
def test_잘못된_문턱은_거절(kw):
    with pytest.raises(ValueError):
        Pull(0.0, **kw)


def test_실기_기록이_있음():
    assert len(RECORDS) == 11


@pytest.mark.parametrize("path", RECORDS, ids=lambda p: p.parent.name)
def test_실기_기록에_당기는_힘을_더하면_그때만_놓음(path):
    """가만히 있던 실제 힘에는 놓지 않고, 10초부터 6N을 더하면 놓는다. 당기는 힘은 만들어 넣은 값이다."""
    rows = [(float(r["time"]), np.array([float(r[f"force{i}"]) for i in (1, 2, 3)])) for r in csv.DictReader(path.open())]
    still, pulled = Pull(0.0, timeout=30), Pull(0.0, timeout=30)
    assert RELEASE not in {still.update(t, f)[0] for t, f in rows}
    assert still.base is not None
    when = next(t for t, f in rows if pulled.update(t, f + ((0, 6, 0) if t >= 10 else 0))[0] == RELEASE)
    assert 10.25 <= when <= 10.6
