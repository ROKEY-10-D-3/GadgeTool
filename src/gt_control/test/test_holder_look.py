"""가상 작업장에서 꽂이를 여러 방향으로 찍어 본다."""
import numpy as np

from gt_control.common import scene_scan as ss, space as sp
from gt_control.holder import holder_look as hl
from gt_control.rack import hang
from gt_control.rack.hang_run import scene_dir
from test_holder_find import RACK, holder
from test_scene_scan import BENCH, Fake, box

WALL = box((400, -710, 400), (3000, 20, 2400))               # 실제로도 꽂이 뒤로 배경이 찍혀야 그 앞이 빈 곳으로 확인된다


class FakeLook(Fake, hl.Look):
    near = np.inf

    def start_joint(self, goal, vel):
        rack = hang.load(scene_dir())[0]
        for q in sp.between(self.q, goal, 4.0):
            self.near = min(self.near, hl.rack_room(q, rack, hang.rods(rack)))
        super().start_joint(goal, vel)


def test_걸이판에서_떨어져_여러_방향으로_찍음(tmp_path, monkeypatch):
    monkeypatch.setattr(ss.settings, "DATA_DIR", str(tmp_path))
    f = FakeLook([BENCH, RACK, WALL, *holder(260, -257)], answers=[""])
    f.run()
    assert len(f.shots) >= 7 and np.abs(f.q - ss.HOME).max() < .1
    assert f.near > hl.RACK_ROOM - 3 and f.closest > 40
    look = np.array([f.camera(q)[:3, 2] for _, _, q in f.shots])
    assert np.degrees(np.arccos((look @ look.T).min())) > 40            # 서로 40도 넘게 다른 방향에서도 봤다
    print(len(f.shots), f.near, f.closest)
