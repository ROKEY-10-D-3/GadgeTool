import json
import shutil

import numpy as np
import pytest
from gt_ui import hooks


@pytest.fixture
def folder(tmp_path):
    for name in ("hooks.json", "scene.json"):
        shutil.copy(hooks.FOLDER / name, tmp_path)
    return tmp_path


def write(folder, **change):
    data = json.loads((folder / "hooks.json").read_text())
    data["hooks"] = [{"type": "bent", "row": 3, "cols": [16, 17], **change}]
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


@pytest.mark.parametrize("change", [{"cols": [16, 18]}, {"cols": [16]}, {"cols": [20, 21]}, {"type": "x"}, {"row": 21}])
def test_wrong_file(folder, change):
    write(folder, **change)
    with pytest.raises(ValueError):
        hooks.read(folder)


def test_repository_file():
    found, tools = hooks.read()
    assert found and len(hooks.balls(found)) % 20 == 0
    assert "망치 자리" in [x["text"] for x in hooks.labels(found, tools)]
