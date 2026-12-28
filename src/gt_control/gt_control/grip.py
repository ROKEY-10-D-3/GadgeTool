"""터미널에서 RG2 그리퍼를 여닫는다. 사용법은 docs/gripper.md에 있다.

  grip            지금 폭 보기 (움직이지 않음)
  grip open       끝까지 열기 (= gripopen)
  grip close      닫기 (= gripclose)
  grip 50         50mm로 맞추기
  grip 50 -f 10   10N으로 맞추기
"""
import argparse
import os
import shutil
import sys
import time

import yaml

MAX_WIDTH = 110            # mm
MIN_FORCE, MAX_FORCE = 3, 40   # N
FORCE = 20                 # N
UNIT = 65                  # 그리퍼의 Modbus 번호
STATUS, WIDTH = 268, 275   # 상태, 손끝을 반영한 폭(0.1mm)
MOVE = 16                  # 손끝을 반영한 폭으로 움직이라는 명령
BUSY, GRIPPED, SAFETY = 0b1, 0b10, 0b1111100
APPROVED = 'GT_GRIP_APPROVED'   # 비상정지 확인을 마치고 다시 실행됐다는 표시


class GripError(Exception):
    pass


def parse_target(text):
    """open, close, 숫자(mm)를 폭(mm)으로 바꾼다."""
    if text in ('open', 'close'):
        return MAX_WIDTH if text == 'open' else 0
    try:
        width = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'open, close, 0~{MAX_WIDTH} 중 하나를 쓰세요: {text}')
    if not 0 <= width <= MAX_WIDTH:
        raise argparse.ArgumentTypeError(f'폭은 0~{MAX_WIDTH}mm입니다: {text}')
    return width


def parse_force(text):
    try:
        force = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f'힘은 숫자(N)로 쓰세요: {text}')
    if not MIN_FORCE <= force <= MAX_FORCE:
        raise argparse.ArgumentTypeError(f'힘은 {MIN_FORCE}~{MAX_FORCE}N입니다: {text}')
    return force


class Rg2:
    def __init__(self, client):
        self.client = client

    def _read(self, address):
        try:
            result = self.client.read_holding_registers(address=address, count=1, slave=UNIT)
        except Exception as e:
            raise GripError(f'그리퍼 값을 읽지 못했습니다: {e}')
        if result.isError():
            raise GripError(f'그리퍼 값을 읽지 못했습니다: {result}')
        return result.registers[0]

    def width(self):
        raw = self._read(WIDTH)
        return (raw - 65536 if raw > 32767 else raw) / 10

    def status(self):
        return self._read(STATUS)

    def check_ready(self):
        status = self.status()
        if status & SAFETY:
            raise GripError('그리퍼 안전 스위치가 눌렸거나 안전 회로가 켜져 있어 움직일 수 없습니다.')
        if status & BUSY:
            raise GripError('그리퍼가 이미 움직이는 중입니다. 멈춘 뒤 다시 하세요.')
        return status

    def move(self, width, force):
        values = [round(force * 10), round(width * 10), MOVE]
        try:
            result = self.client.write_registers(address=0, values=values, slave=UNIT)
        except Exception as e:
            raise GripError(f'명령에 대한 답이 없습니다. 움직였을 수 있으니 그리퍼를 확인하세요: {e}')
        if result.isError():
            raise GripError(f'그리퍼 명령이 실패했습니다: {result}')

    def wait(self, timeout=5.0):
        """움직임이 끝날 때까지 기다리고 마지막 상태를 돌려준다."""
        time.sleep(0.3)        # 명령 직후에는 아직 '움직이는 중'이 아닐 수 있다
        end = time.monotonic() + timeout
        while True:
            status = self.status()
            if status & SAFETY:
                raise GripError('움직이는 중에 그리퍼 안전 장치가 켜졌습니다.')
            if not status & BUSY:
                return status
            if time.monotonic() > end:
                raise GripError(f'{timeout:.0f}초 안에 움직임이 끝나지 않았습니다. 그리퍼를 확인하세요.')
            time.sleep(0.05)


def gripper_ip():
    with open(os.path.expanduser(os.environ['GT_RULER_CONFIG'])) as f:
        return yaml.safe_load(f)['gripper_ip']


def connect():
    try:
        from pymodbus.client import ModbusTcpClient
    except ImportError:
        raise GripError('pymodbus가 없습니다. docs/setup.md를 보고 3.6.9를 설치하세요.')
    ip = gripper_ip()
    client = ModbusTcpClient(ip, port=502, timeout=1)
    if not client.connect():
        raise GripError(f'그리퍼({ip})에 연결할 수 없습니다. 전원과 랜선을 확인하세요.')
    return client


def approve(argv):
    """비상정지 버튼을 잡은 사람이 있는지 묻는다. robot-run이 있으면 거기에 맡겨 로봇도 함께 잠근다."""
    if os.environ.get(APPROVED) == '1':
        return True
    if shutil.which('robot-run'):
        env = dict(os.environ, **{APPROVED: '1'})
        command = ['robot-run', sys.executable, '-m', 'gt_control.grip', *argv]
        sys.stdout.flush()
        os.execvpe(command[0], command, env)
    try:
        return input('로봇 옆에서 비상정지 버튼을 잡은 사람이 있나요? (y) ').strip() == 'y'
    except EOFError:
        return False


def run(args, argv):
    client = connect()
    try:
        rg = Rg2(client)
        now = rg.width()
        if args.target is None:
            print(f'지금 폭: {now:.1f}mm')
            return 0
        status = rg.check_ready()
        if os.environ.get(APPROVED) != '1':
            print(f'{now:.1f}mm -> {args.target:g}mm, {args.force:g}N')
            if status & GRIPPED and args.target > now:
                print('주의: 지금 무언가를 잡고 있습니다. 벌리면 떨어집니다.')
        if not approve(argv):
            print('실행하지 않았습니다.')
            return 1
        rg.check_ready()       # 답을 기다리는 동안 상태가 바뀌었을 수 있다
        rg.move(args.target, args.force)
        status = rg.wait()
        print(f'끝. 지금 폭: {rg.width():.1f}mm' + (' (무언가를 잡음)' if status & GRIPPED else ''))
        return 0
    finally:
        client.close()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(
        prog='grip', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('target', nargs='?', type=parse_target, help=f'open, close, 0~{MAX_WIDTH}(mm)')
    parser.add_argument('-f', '--force', type=parse_force, default=FORCE,
                        help=f'힘 {MIN_FORCE}~{MAX_FORCE}(N), 기본 {FORCE}')
    args = parser.parse_args(argv)
    try:
        return run(args, argv)
    except GripError as e:
        print(e, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
