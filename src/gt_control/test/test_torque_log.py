"""로봇 없이 요약, 경고, 저장만 확인한다."""
import csv
import json

import numpy as np
import pytest

from gt_control.common import torque_log
from gt_control.common.torque_log import COLUMNS, LogError, parse, problems, save, summarize


def rows(count=60, torque=5.0):
    """관절 토크 J1이 torque를 중심으로 ±0.1씩 번갈아 바뀌는 기록"""
    r = np.zeros((count, len(COLUMNS)))
    r[:, 0] = np.arange(count) / 20
    if torque:
        r[:, 7] = torque + 0.1 * (-1.0) ** np.arange(count)
    return r


def make_meta(summary):
    return {'name': 'empty-hand', 'time': '2026-12-28 10:00:00', 'commit': 'abc', 'tool': '',
            'weight_g': None, 'grasp_mm': None, 'note': '', 'robot_tcp': '', 'robot_tool': '',
            'problems': problems(summary), 'summary': summary}


def test_mean_and_noise():
    s = summarize(rows())
    assert s['groups']['jts']['mean'][0] == pytest.approx(5.0)
    assert s['groups']['jts']['std'][0] == pytest.approx(0.1, rel=0.02)
    assert problems(s) == []


def test_repeated_reads_count_once():
    r = np.repeat(rows(30), 3, axis=0)
    assert summarize(r)['groups']['jts']['updates'] == 30


def test_drift_is_last_minus_first():
    r = rows()
    r[:, 8] = np.linspace(0, 3, len(r))
    assert summarize(r)['groups']['jts']['drift'][1] == pytest.approx(2.0, abs=0.05)


def test_warns_when_joint_moved():
    r = rows()
    r[30:, 3] += 0.2
    assert '움직임' in problems(summarize(r))[0]


def test_warns_when_not_connected():
    assert '모두 0' in problems(summarize(rows(torque=0)))[0]
    stuck = rows()
    stuck[:, 7] = 5.0
    assert '바뀌지 않음' in problems(summarize(stuck))[0]


def test_bad_rows_are_rejected():
    with pytest.raises(LogError):
        summarize(rows(3))
    broken = rows()
    broken[4, 8] = np.nan
    with pytest.raises(LogError):
        summarize(broken)


def test_saves_three_files_and_never_overwrites(tmp_path):
    r = rows()
    meta = make_meta(summarize(r))
    folder = save(tmp_path, meta, r)
    assert folder.name == '2026-12-28-100000-empty-hand'
    with open(folder / 'data.csv', encoding='utf-8') as f:
        saved = list(csv.reader(f))
    assert saved[0] == COLUMNS and len(saved) == len(r) + 1
    assert json.loads((folder / 'meta.json').read_text(encoding='utf-8')) == meta
    assert '빈손' in (folder / 'result.md').read_text(encoding='utf-8')
    with pytest.raises(FileExistsError):
        save(tmp_path, meta, r)


@pytest.mark.parametrize('argv', [['../x'], ['망치'], ['a', '--seconds', '0']])
def test_bad_arguments_are_rejected(argv):
    with pytest.raises(SystemExit):
        parse(argv)


def test_only_reading_services_are_used():
    """로봇을 움직이거나 설정을 바꾸는 서비스 이름이 코드에 없어야 한다."""
    with open(torque_log.__file__, encoding='utf-8') as f:
        code = f.read()
    for word in ('motion/', 'set_', 'move_', 'force/', 'gripper'):
        assert word not in code
