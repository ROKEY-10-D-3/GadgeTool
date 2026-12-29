import json
from pathlib import Path

import numpy as np
import pytest
from gt_ui import hooks

SCENE = Path(__file__).resolve().parents[2] / "gt_control/test/scene"


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "scene.json").symlink_to(SCENE / "scene.json")
    return tmp_path


def write(folder, **change):
    data = json.loads((SCENE / "hooks.json").read_text())
    data["hooks"] = [{"type": "bent", "row": 2, "cols": [15, 16], **change}]
    (folder / "hooks.json").write_text(json.dumps(data))


def test_shape(folder):
    """막대는 두 구멍 가운데에서 판과 직각으로 나오고, 휜 끝만 위로 간다."""
    write(folder)
    bent = hooks.read(folder)[0][0]
    write(folder, type="straight")
    straight = hooks.read(folder)[0][0]
    assert np.linalg.norm(bent.bend - bent.base) == pytest.approx(hooks.PLATE + hooks.BEND)
    assert np.linalg.norm(bent.tip - bent.base) == pytest.approx(np.hypot(hooks.PLATE + hooks.REACH, hooks.RISE))
    assert bent.tip[2] > straight.tip[2] + 7
    assert bent.tip[1] > bent.base[1] + 40                    # 로봇 쪽으로 나온다
    assert np.linalg.norm(np.cross(straight.tip - straight.base, bent.bend - bent.base)) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("change", [{"cols": [15, 17]}, {"cols": [15]}, {"cols": [19, 20]}, {"cols": [-1, 0]}, {"type": "x"}, {"row": 20}])
def test_wrong_file(folder, change):
    write(folder, **change)
    with pytest.raises(ValueError):
        hooks.read(folder)


def test_repository_file():
    found, tools = hooks.read(SCENE)
    assert found and len(hooks.balls(found)) % 20 == 0
    assert "망치 자리" in [x["text"] for x in hooks.labels(found, tools)]
