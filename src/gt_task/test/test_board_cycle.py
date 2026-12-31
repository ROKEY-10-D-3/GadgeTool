import json
import sys
from pathlib import Path
from unittest.mock import Mock, call

import numpy as np
import pytest

from gt_control.common import scene_scan
from gt_control.rack import board_return
from gt_control.rack.overview import Overview
from gt_task import board_cycle as b, places

ROOT = Path(__file__).resolve().parents[3]
CFG = dict(table_z=42.639, table_width=1., calibration=str(ROOT / "src/gt_bringup/config/T_gripper2camera.npy"))
FOUND = {"hammer": [5, 6], "wrench": [8]}


@pytest.fixture
def stages(monkeypatch):
    m = Mock()
    monkeypatch.setattr(b.settings, "load", lambda: CFG)
    monkeypatch.setattr(b, "no_window", lambda: False)
    monkeypatch.setattr(b.overview, "Overview", m.scan)
    monkeypatch.setattr(places, "Places", m.db)
    monkeypatch.setattr(b, "locate", m.locate)
    pull = b.Pull(CFG)
    pull.run, pull.close = m.pull_run, m.pull_close
    m.pull.return_value = pull
    monkeypatch.setattr(b, "Pull", m.pull)
    back = object.__new__(b.PutBack)
    back.setup, back.run, back.rg, back.web = m.setup, m.return_run, m.rg, None
    m.back.return_value = back
    monkeypatch.setattr(b.Return, "close", m.closed)
    monkeypatch.setattr(b, "PutBack", m.back)
    m.scan.return_value.run.return_value = "photo"
    m.locate.return_value = FOUND
    m.db.return_value.state.return_value = dict(hooks=[], homes={}, lying=[])
    m.pull.return_value.held = m.back.return_value.held = None
    return m


@pytest.mark.parametrize("seen, why", [
    ({}, "찾지 못"), (ValueError("두 곳"), "두 곳"), ({"hammer": [5]}, "두 개"),
    ({"hammer": [1, 6]}, "이웃한 후크"), (ValueError("4번 가림"), "가림"),
    ({**FOUND, "saw": [2]}, "치수"), (FOUND, "DB 정한 자리 후크 id .*r2c3-4.*사진 번호"),
    (FOUND, "DB 후크 id r2c13-14.*사진 5번")])
def test_판정_실패하면_이동_없음(stages, seen, why, monkeypatch):
    scan = stages.scan.return_value
    scan.run = lambda area: Overview.run(scan, area)
    scan.check.return_value = [("걸이판", "갈 길"), ("홈포즈", "올 길")]
    scan.ask.return_value = ""
    scan.look.return_value = Mock(), None, None
    scan.robot = stages.robot
    monkeypatch.setattr(b.overview.os, "makedirs", Mock())
    monkeypatch.setattr(b.overview, "check_hooks", Mock())


    # 촬영이 끝난 시점부터 센다. 인출은 실제 setup과 run을 거치되 연결과 이동은 가짜다.
    pull = stages.pull.return_value
    del pull.run
    pull.begin = Mock(side_effect=AssertionError("연결"))
    pull.robot = stages.robot
    pull.travel = pull.follow = pull.joint_to = pull.line = stages.move
    if isinstance(seen, ValueError):
        stages.locate.side_effect = seen
    else:
        stages.locate.return_value = seen
    if why.startswith("DB 정한 자리"):
        stages.db.return_value.state.return_value["homes"] = {"hammer": ["r2c3-4", "r2c5-6"]}
    elif why.startswith("DB"):
        stages.db.return_value.state.return_value["hooks"] = [dict(id="r2c13-14", no=1, tools=[], state=places.EMPTY)]
    with pytest.raises(b.Stop, match=why):
        b.cycle("hammer")
    scan.ask.assert_called_once()
    assert "같은 자리에" in scan.ask.call_args.args[0]
    assert scan.travel.call_args_list == [call("갈 길", "이동: 걸이판"), call("올 길", "이동: 홈포즈")]
    stages.move.assert_not_called()
    stages.robot.start_joint.assert_not_called()
    stages.robot.start_line.assert_not_called()
    stages.robot.start_spline.assert_not_called()
    pull.begin.assert_not_called()
    stages.back.assert_not_called()


@pytest.mark.parametrize("fail", ["촬영", "인출", "반납", None])
def test_처음_후크로_반납과_중단(stages, fail):
    m = stages
    m.db.return_value.state.side_effect = places.PlaceError("연결 실패")
    if fail:
        {"촬영": m.scan, "인출": m.pull, "반납": m.back}[fail].return_value.run.return_value = False
        with pytest.raises(b.Stop, match="마지막 위치"):
            b.cycle("hammer")
    else:
        b.cycle("hammer")
    m.scan.return_value.close.assert_called_once()
    if fail == "촬영":
        m.locate.assert_not_called()
        m.pull.assert_not_called()
    else:
        assert m.mock_calls.index(call.scan().close()) < m.mock_calls.index(call.pull(CFG))
        m.pull.return_value.close.assert_called_once()
        assert m.pull.return_value.pull is True
    if fail in ("촬영", "인출"):
        m.back.assert_not_called()
    else:
        assert m.mock_calls.index(call.pull_close()) < m.mock_calls.index(call.back(CFG))
        m.back.return_value.setup.assert_called_once_with("hammer", [5, 6], b.hang_run.scene_dir(), [("wrench", [8])])
        m.back.return_value.rg.client.close.assert_called_once()
        m.closed.assert_called_once()


@pytest.mark.parametrize("step", [False, True])
def test_촬영_뒤_단계_확인과_정지(stages, monkeypatch, step):
    m = stages
    monkeypatch.setattr(b, "log", Mock())
    b.cycle("hammer", step=step)
    for p in (m.pull.return_value, m.back.return_value):
        assert p.begun and p.go == (not step)
    assert "걸렸는지는 확인하지 못했습니다" in b.log.warning.call_args.args[0]

    m.back.return_value.check_stop = Mock(side_effect=b.Stop("정지"))
    with pytest.raises(b.Stop, match="정지"):
        b.cycle("hammer", step=step)
    m.return_run.assert_called_once()


def test_놓을_때_폭을_못_읽음(stages):
    p = stages.pull.return_value

    def release():
        p.held, p.release = 16, 28
        p.fingers = Mock(side_effect=b.Stop("폭 읽기 실패"))
        p.open_hand()

    p.run.side_effect = release
    with pytest.raises(b.Stop, match="손 또는 책상.*폭 읽기 실패"):
        b.cycle("hammer")
    stages.back.assert_not_called()


def test_몽키가_걸린_판에서_인출_후_지도_변경(stages, monkeypatch):
    m = stages
    m.locate.return_value = {"hammer": [3, 4], "wrench": [5], "monkey_wrench": [8]}

    def changed():
        monkeypatch.setattr(b, "version", lambda scene: ())
        return True

    m.pull_run.side_effect = changed
    with pytest.raises(b.Stop, match="책상.*지도"):
        b.cycle("hammer")
    assert len(m.pull.return_value.others) == 2
    m.back.assert_not_called()


@pytest.mark.parametrize("where", ["인출", "반납"])
def test_놓치면_위치_미확인(stages, where):
    m = stages
    p = (m.pull if where == "인출" else m.back).return_value
    p.rg = m.rg
    p.rg.status.return_value, p.rg.width.return_value = 0, 16

    def dropped():
        p.held = 16
        p.check_held()

    p.run.side_effect = dropped
    with pytest.raises(b.Stop, match="위치 미확인.*놓쳤"):
        b.cycle("hammer")
    if where == "인출":
        m.back.assert_not_called()


def test_사진만으로_왕복_계산(monkeypatch):
    monkeypatch.setattr(b.settings, "load", lambda: CFG)
    monkeypatch.setitem(sys.modules, "gt_task.places", None)
    monkeypatch.setattr(b, "log", Mock())
    for obj, key in [(b, "PutBack"), (b, "ToolEyes"), (b.Pull, "begin"), (b.overview, "Overview")]:
        monkeypatch.setattr(obj, key, Mock(side_effect=AssertionError(key)))
    board = b.Board(b.hang_run.scene_dir())
    rack = board.rack
    T = np.eye(4)
    T[:3, :3] = np.stack([-rack.r, rack.u, -rack.n], 1)
    T[:3, 3] = rack.hooks[3][1] - 200 * rack.u + 800 * rack.n
    K = [[800, 0, 640], [0, 800, 360], [0, 0, 1]]
    data = dict(K=K, views=[dict(name="01", camera=T.tolist())])
    rows = []
    for tool, numbers in FOUND.items():
        center = np.mean([rack.hooks[i - 1][1] for i in numbers], 0)
        x, y = np.rint(((center - T[:3, 3]) @ T[:3, :3])[:2] + [640, 360]).astype(int).tolist()
        w = 34 if tool == "hammer" else 8
        rows.append(dict(name=tool, conf=.9, outline=[[x-w, y+10], [x+w, y+10], [x+w, y-120], [x-w, y-120]]))
    monkeypatch.setattr(Path, "read_text", Mock(side_effect=[json.dumps(data), json.dumps({"01": rows})]))
    saved = Mock()
    monkeypatch.setattr(Path, "write_text", saved)
    monkeypatch.setattr(b.cv2, "imread", Mock(side_effect=[np.full((720, 1280, 3), 200, np.uint8),
                                                          np.full((720, 1280), 800, np.uint16)]))
    b.cycle("hammer", photo=Path("photo"), tools=Path("tools.json"))
    assert any("들기 150.0mm, 높임 10.0mm" in c.args[0] for c in b.log.info.call_args_list)
    assert json.loads(saved.call_args.args[0])["tools"] == FOUND


def test_바로_세운_윤곽을_원본으로(monkeypatch):
    eyes = Mock()
    monkeypatch.setattr(b, "ToolEyes", lambda: eyes)
    image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    p = np.array([[0, 0], [1, 1], [2, 0]])
    eyes.see.side_effect = [[("hammer", .8, p)], [("wrench", .9, p)]]
    first, second = b.detect(image)
    assert np.array_equal(eyes.see.call_args.args[0], image[::-1, ::-1])
    assert np.array_equal(first["outline"], p)
    assert np.array_equal(second["outline"], [4, 3] - p)
    eyes.close.assert_called_once()


def test_깊이_대기_중_정지(monkeypatch):
    scan = object.__new__(Overview)
    scan.plan_text, scan.ahead, scan.robot = "왕복", [1], Mock()
    key = Mock()
    key.readline.return_value = "q\n"
    monkeypatch.setattr(sys, "stdin", key)
    monkeypatch.setattr(b.overview.select, "select", lambda *args: ([key] if scan.last_depth else [], [], []))
    monkeypatch.setattr(scene_scan, "wait_depth", lambda *args: 1)
    with pytest.raises(b.Stop, match="정지"):
        scan.watch(scan.robot.start_joint, Mock(), 1, "이동")
    scan.robot.start_joint.assert_not_called()


def test_재촬영에서_YOLO가_끊기면_확인(monkeypatch):
    p = object.__new__(b.Return)
    p.hole, p.eyes, p.found = True, Mock(), Mock()
    p.look, p.ask = Mock(return_value=(None, None, None)), Mock(return_value="q")

    def aim(dep, q):
        if dep is None:
            p.eyes = None

    p.aim = aim
    monkeypatch.setattr(board_return, "same_tool", lambda *args: True)
    assert not p.search("첫 사진", None)
    p.ask.assert_called_once()


def test_후크에서_벌린_뒤_폭을_못_읽음(stages):
    p = stages.back.return_value
    q = np.zeros(6)
    p.robot, p.held, p.wide = stages.robot, 16, 28
    p.robot.posj.return_value = q
    p.part, p.ready_for, p.joint_to, p.follow = Mock(return_value=[q]), Mock(return_value=True), Mock(), Mock()
    p.fingers = Mock(side_effect=b.Stop("폭 읽기 실패"))
    p.run.side_effect = p.hang_up
    with pytest.raises(b.Stop, match="손 또는 걸이.*폭 읽기 실패"):
        b.cycle("hammer")


def test_7mm_렌치_왕복_계산과_반납_준비(stages, monkeypatch):
    stages.locate.return_value = {"wrench": [5]}
    pull = stages.pull.return_value
    pull.preview, pull.spot, pull.release = Mock(), b.SPOT, 28
    b.cycle("wrench", photo=Path("photo"))
    p = stages.back.return_value
    del p.setup
    p.cfg = CFG
    monkeypatch.setattr(b, "ToolEyes", Mock())
    b.cycle("wrench")
    assert (p.tool["thick"], p.clear, p.min_rise) == (7, -1.0, 4)
    p.run.assert_called_once()


def test_원격_화면을_쓰다_중단해도_연결을_닫음():
    rig = Mock()
    with pytest.raises(KeyboardInterrupt):
        with b.connected(rig, remote=True):
            assert rig.web.pub is rig.ros.node.create_publisher.return_value
            raise KeyboardInterrupt
    rig.close.assert_called_once_with()


def test_느린_속도로_끼운다(monkeypatch):
    seen = []
    monkeypatch.setattr(board_return.Return, "follow", lambda self, path, note, speed=board_return.LINE: seen.append(speed))
    p = object.__new__(b.PutBack)
    p.held = 26.0
    p.follow([], "이동: 막대를 따라 끼우기", board_return.SLOW)
    p.follow([], "이동: 뒤로 빠지기")
    assert seen == [board_return.SLOW, board_return.LINE]


def test_확인_뒤_치수_파일이_바뀌면_멈춤(tmp_path):
    for name in ("scene.json", "hooks.json", "tools.json"):
        (tmp_path / name).write_bytes((ROOT / "docs/scene" / name).read_bytes())
    board = b.Board(tmp_path)
    (tmp_path / "tools.json").write_text("{}")
    with pytest.raises(b.Stop):
        board.verify()
