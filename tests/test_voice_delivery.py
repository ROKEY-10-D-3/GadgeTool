"""문장 → 작업 콜백 → 모의 촬영·인출 → 위치 기록. 저장소 루트에서 pytest로 실행."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gt_task import tool_task as tt
from gt_voice.command import parse

# 제어 패키지의 가짜 팔과 깊이 카메라를 그대로 사용한다.
CONTROL_TEST = Path(__file__).resolve().parents[1] / "src/gt_control/test"
sys.path.insert(0, str(CONTROL_TEST))
try:
    from test_board_look import Camera, CFG, SCENE, bl, result, scene_scan
finally:
    sys.path.pop(0)


class VoiceCamera(tt.VoiceTake, Camera):
    def close(self):
        pass  # 실제 ROS와 그리퍼 연결이 없다


@pytest.mark.parametrize("case", ["전달", "측정 실패", "측정 중 취소", "기록 변경"])
def test_망치_전달(case, monkeypatch, tmp_path):
    ids = ["r2c13-14", "r2c15-16"]
    db, node = Mock(), Mock()
    db.state.return_value = dict(hooks=[
        dict(id=i, no=n, state=tt.FULL, tools=[dict(tool="hammer")])
        for n, i in enumerate(ids, 5)])
    db.take_plan.return_value = [dict(tool="hammer", **{"from": ids})]
    node.get_node_names.return_value = []
    node.get_parameter.return_value.value = True
    arm = VoiceCamera()
    arm.cfg, arm.K, arm.result = CFG, bl.K, result()
    monkeypatch.setattr(tt, "Places", lambda: db)
    monkeypatch.setattr(tt, "SCENE", SCENE)
    monkeypatch.setattr(tt, "VoiceTake", lambda cfg: arm)
    monkeypatch.setattr(tt.settings, "load", lambda: CFG)
    monkeypatch.setattr(tt.settings, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(tt.grip, "robot_lock", nullcontext)
    monkeypatch.setattr(scene_scan, "wait_depth", lambda rig, clock: clock())
    task = tt.ToolTask(node)

    def measure(*args):
        measured = arm.measure(*args)
        if case == "측정 실패":
            return result(ok=False, why="가림")
        if case == "측정 중 취소":
            task.put(tt.VoiceCommand(action="cancel"))
        if case == "기록 변경":
            db.state.return_value["hooks"][0]["state"] = tt.EMPTY
        return measured

    monkeypatch.setitem(sys.modules, "gt_control.rack.hung_look", SimpleNamespace(measure=measure))
    try:
        cmd = parse("망치 줘", {"망치": {"hammer"}})
        task.put(tt.VoiceCommand(action=cmd.action, tool=cmd.tool))
        task.job.result(90)
        kind, text = task.state.current()
        assert kind == {"전달": "완료", "측정 중 취소": "취소"}.get(case, "중단"), text
        assert len(arm.shots) == 2 and np.allclose(arm.q, bl.HOME)
        if case == "전달":
            assert arm.grab and arm.widths and not arm.got
            db.lies.assert_called_once_with("hammer", "책상", "tool_task", left=tt.EMPTY)
        else:
            assert not arm.widths
            db.lies.assert_not_called()
    finally:
        task.close()
