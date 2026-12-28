import argparse
from types import SimpleNamespace

import pytest

from gt_control import grip


class FakeClient:
    """그리퍼 대신 답하고, 받은 명령을 적어 둔다."""

    def __init__(self, width=300, status=0, after=0):
        self.values = {grip.WIDTH: width, grip.STATUS: status}
        self.after = after
        self.written = []

    def read_holding_registers(self, address, count, slave):
        return SimpleNamespace(isError=lambda: False, registers=[self.values[address]])

    def write_registers(self, address, values, slave):
        self.written.append((address, values, slave))
        self.values[grip.WIDTH] = values[1]
        self.values[grip.STATUS] = self.after
        return SimpleNamespace(isError=lambda: False)

    def close(self):
        pass


@pytest.fixture
def start(monkeypatch):
    def _start(client, answer='y'):
        monkeypatch.setattr(grip, 'connect', lambda: client)
        monkeypatch.setattr(grip.shutil, 'which', lambda name: None)
        monkeypatch.setattr(grip.time, 'sleep', lambda s: None)
        monkeypatch.setattr('builtins.input', lambda text: answer)
        monkeypatch.delenv(grip.APPROVED, raising=False)
        return client
    return _start


@pytest.mark.parametrize('argv, values', [
    (['open'], [200, 1100, 16]),
    (['close'], [200, 0, 16]),
    (['50'], [200, 500, 16]),
    (['12.5', '-f', '10'], [100, 125, 16]),
])
def test_command(start, argv, values):
    client = start(FakeClient())
    assert grip.main(argv) == 0
    assert client.written == [(0, values, 65)]


def test_width_only_reads(start, capsys):
    client = start(FakeClient(width=423))
    assert grip.main([]) == 0
    assert client.written == []
    assert '42.3mm' in capsys.readouterr().out


@pytest.mark.parametrize('answer', ['', 'n', 'Y e s'])
def test_not_approved(start, answer):
    client = start(FakeClient(), answer)
    assert grip.main(['open']) == 1
    assert client.written == []


@pytest.mark.parametrize('status', [0b1, 0b100, 0b1000, 0b10000, 0b100000, 0b1000000])
def test_not_ready(start, status):
    client = start(FakeClient(status=status))
    assert grip.main(['close']) == 1
    assert client.written == []


def test_warns_before_drop(start, capsys):
    start(FakeClient(status=grip.GRIPPED))
    grip.main(['open'])
    assert '떨어집니다' in capsys.readouterr().out


def test_reports_grip(start, capsys):
    start(FakeClient(after=grip.GRIPPED))
    grip.main(['close'])
    assert '무언가를 잡음' in capsys.readouterr().out


@pytest.mark.parametrize('text', ['-1', '111', '1100', 'nan', 'inf', 'opne'])
def test_bad_width(text):
    with pytest.raises(argparse.ArgumentTypeError):
        grip.parse_target(text)


@pytest.mark.parametrize('text', ['0', '2', '41', '200', 'nan', 'x'])
def test_bad_force(text):
    with pytest.raises(argparse.ArgumentTypeError):
        grip.parse_force(text)


def test_robot_run(start, monkeypatch):
    client = start(FakeClient())
    monkeypatch.setattr(grip.shutil, 'which', lambda name: '/usr/local/bin/robot-run')
    calls = []

    def fake_exec(name, command, env):
        calls.append((command, env[grip.APPROVED]))
        raise SystemExit

    monkeypatch.setattr(grip.os, 'execvpe', fake_exec)
    with pytest.raises(SystemExit):
        grip.main(['50', '-f', '10'])
    command, approved = calls[0]
    assert command[0] == 'robot-run' and command[-3:] == ['50', '-f', '10'] and approved == '1'
    assert client.written == []
