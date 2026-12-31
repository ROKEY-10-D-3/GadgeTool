import numpy as np
import pytest

from gt_control.common.grasp import CLEAR, tcp_height
from gt_control.common.robot import finger_reach


@pytest.mark.parametrize('width', [0, 20, 60, 90])
def test_놓쳐서_다_오므려도_책상에_닿지_않음(width):
    table_z, table_width = 42.639, 1.0
    z = tcp_height(table_z, table_width, width)
    lowest = z - finger_reach(width + 10)
    assert np.isclose(lowest - (table_z - finger_reach(table_width + 10)), CLEAR)
    assert tcp_height(table_z, table_width, 80) < z or width >= 80
