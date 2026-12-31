"""새 홈(GT_HOME=turned)과 이어 가기, 손목 빨리 돌리기. 계산만 한다. 홈은 켤 때 정해지므로 다른 프로세스에서 켜 본다."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gt_control.common import scene_scan
from gt_control.common.robot import Stop
from gt_control.common.settings import load
from gt_control.common.space import between
from gt_control.common.tool_shoot import HOME
from gt_control.rack import board_give as bg, hang

SCENE = str(Path(__file__).parents[3] / "docs" / "scene")
ASK = """
import json, numpy as np
from gt_control.common.auto_calib import forward
from gt_control.common.tool_shoot import HOME, HOME_WRIST
from gt_control.common.posture import problem
from gt_control.pick.tool_pick import look_pose
from gt_control.rack import board_give as bg, board_take, overview
from gt_control.ruler.ruler_catch import READY
from gt_control.common.settings import load
board_take.FRONT = np.inf
cfg = load()
def turned(g):
    way = [q for m in g.check() for q in m.path]
    return float(np.abs(np.diff(np.array(way), axis=0)).sum()), [m.path[-1].tolist() for m in g.moves[-1:]]
def give(name, hooks):
    g = bg.Give(cfg); g.setup(name, hooks, %r); g.last = None
    return turned(g)
print(json.dumps(dict(home=list(HOME), wrist=HOME_WRIST, low=give("wrench", [8]),
    same=[forward(q)[-1].tolist() for q in (look_pose(), overview.RACK, READY)],
    bad=[problem(np.array(q, float), cfg["table_z"] - 31) for q in (HOME, look_pose(), overview.RACK, READY)])))
"""


def ask(home):
    out = subprocess.run([sys.executable, "-c", ASK % SCENE], env={**os.environ, "GT_HOME": home}, capture_output=True, text=True, timeout=120)
    return json.loads(out.stdout.splitlines()[-1]) if out.returncode == 0 else out.stderr


def test_새_홈은_사진은_그대로고_아랫줄에서_덜_돈다():
    old, new = ask(""), ask("turned")
    assert old["home"] == [0, 0, 90, 0, 90, 0] and new["home"] == [0, 0, 90, 180, -90, 0] and new["wrist"] == -1
    assert np.allclose(old["same"], new["same"], atol=0.05)             # 볼 자리, 걸이판, 자 기다리기에서 손과 카메라가 같은 데에 있다
    assert not any(old["bad"]) and not any(new["bad"])
    assert new["low"][0] < 0.6 * old["low"][0]


def test_홈_이름을_잘못_적으면_켜지지_않음():
    assert "GT_HOME" in ask("trned")


def test_손목만_돌면_빠르고_팔이_크게_돌면_그대로():
    a = np.array(HOME, float)
    spin, sweep = a + [0, 0, 0, 0, 0, 90], a + [60, 0, 0, 0, 0, 0]
    assert scene_scan.pace(a, spin, scene_scan.QUICK) == scene_scan.SPIN
    assert scene_scan.pace(a, sweep, scene_scan.QUICK) < 30
    assert scene_scan.pace(a, spin, 1.0) == scene_scan.SPEED                 # 느리게 켰으면 빨라지지 않는다
    for b in (spin, sweep, a + [30, 10, -10, 40, 20, 90]):
        v, way = scene_scan.pace(a, b, scene_scan.QUICK), between(a, b)
        if v > scene_scan.SPEED * scene_scan.QUICK:
            step = np.abs(way[1] - way[0]).max()
            assert np.linalg.norm(np.diff(scene_scan.reach_of(way), axis=0), axis=2).max() / step * v < scene_scan.SWEEP * 1.05


@pytest.fixture
def give(monkeypatch):
    monkeypatch.setattr(bg.board_take, "FRONT", np.inf)
    g = bg.Give(load())
    g.quick = scene_scan.QUICK
    g.setup("wrench", [8], SCENE)
    g.check()
    return g


def test_빼낸_뒤_서지_않고_홈으로_이어_간다(give):
    points, seconds = give.glide
    back, way = give.moves[-2].path, give.moves[-1].path
    assert np.allclose(points[0], back[0]) and np.allclose(points[-1], way[-1]) and 4 < len(points) <= 100
    path = bg.curve(points)
    hand = np.array([hang.forward(q)[-1][:3, 3] for q in path])
    line = np.array([hang.forward(q)[-1][:3, 3] for q in back])
    for p in hand[np.linalg.norm(hand - hand[0], axis=1) < bg.HOLD_BACK - 10]:   # 후크 앞에서는 똑바로 물러난다
        assert np.linalg.norm(line - p, axis=1).min() < 8
    tips = scene_scan.reach_of(path)
    speed = np.linalg.norm(np.diff(tips, axis=0), axis=2).max(1) / (seconds / (len(path) - 1))
    assert speed.max() < scene_scan.SWEEP * 1.01 and speed[-3:].max() < 80
    give.clear_path(path, [give.expected], give.others, True, wrist=bg.same_wrist(path))


def test_이으면_좁아지는_길은_한_번_섰다가_간다(give, monkeypatch):
    def tight(*_, **__):
        raise Stop("좁음")
    monkeypatch.setattr(give, "clear_path", tight)
    assert give.join(give.moves[-2].path, give.moves[-1].path) is None
    give.quick = 1.0
    assert give.join(give.moves[-2].path, give.moves[-1].path) is None


def test_이어_갈_때도_움직이는_동안_공구를_본다(give):
    sent, seen = [], []
    points, seconds = give.glide
    q = points[0].copy()
    give.robot = type("R", (), dict(posj=lambda s: q, start_spline=lambda s, path, t: sent.append((path, t))))()
    give.check_held = lambda: seen.append(1)
    give.watch = lambda start, left, limit, note: (start(), left())
    give.sail(give.glide, "이동")
    assert np.allclose(sent[0][0], points[1:]) and sent[0][1] == seconds and seen
    q += 1
    with pytest.raises(Stop, match="출발할 자리"):
        give.sail(give.glide, "이동")


def test_판을_재고_더_깊이_잡았으면_잇지_않는다(give, monkeypatch):
    q = give.moves[2].path[-1]
    give.robot = type("R", (), dict(posj=lambda s: q, push=lambda s: np.zeros(3), busy=lambda s: False))()

    def creep(v, speed, base=None):
        if base is not None:
            raise bg.Touched("닿음")
    monkeypatch.setattr(give, "creep", creep)
    monkeypatch.setattr(bg.time, "sleep", lambda s: None)
    assert give.glide is not None
    give.feel_board()
    assert give.felt is not None and give.glide is None
