"""멈춰 있는 로봇의 관절 토크와 손끝 힘을 기록한다. 값을 읽기만 하고 로봇을 움직이지 않는다.

  ros2 run gt_control torque_log empty-hand
  ros2 run gt_control torque_log hammer-120 --tool hammer --weight-g 500 --grasp-mm 120

저장소 맨 위 폴더에서 실행한다. 결과는 docs/devlog/files/날짜-시각-이름/ 에 남는다.
  data.csv   시각, 관절 각도(도), 관절 토크(Nm), 외부 토크(Nm), 손끝 힘(N)과 모멘트(Nm)
  meta.json  실험 조건, 커밋, 요약
  result.md  요약 표
"""
import argparse
import csv
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from rclpy.logging import get_logger

log = get_logger('torque_log')

PREFIX = '/dsr01/dsr_controller2/'
OUT = Path('docs/devlog/files')
RATE = 20.0  # 1초에 읽는 횟수. 12-24 기록에서 값은 1초에 약 10번 바뀌었다
MOVED = 0.05  # 관절이 이보다 많이 돌면(도) 멈춰 있지 않았다고 본다
STANDBY = 1  # 두산 로봇 상태: 대기
GROUPS = {'q': '관절 각도', 'jts': '관절 토크', 'ext': '외부 토크', 'force': '손끝 힘·모멘트'}
COLUMNS = ['time'] + [f'{g}{i}' for g in GROUPS for i in range(1, 7)]


class LogError(Exception):
    """기록할 수 없거나 믿을 수 없는 기록."""


def summarize(rows):
    """(시각, 24개 값) 줄들 -> 묶음별 평균, 흔들림, 처음과 끝의 차이."""
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != len(COLUMNS) or len(rows) < 6:
        raise LogError('기록이 너무 짧음')
    if not np.isfinite(rows).all():
        raise LogError('숫자가 아닌 값이 섞여 있음')
    values = rows[:, 1:].reshape(len(rows), len(GROUPS), 6)
    third = len(rows) // 3
    out = {}
    for k, name in enumerate(GROUPS):
        v = values[:, k]
        # 센서가 새 값을 주지 않은 동안 여러 번 읽은 것은 한 번으로 센다
        new = v[np.r_[True, (np.diff(v, axis=0) != 0).any(axis=1)]]
        out[name] = {
            'mean': v.mean(axis=0).round(4).tolist(),
            'std': new.std(axis=0, ddof=1).round(4).tolist() if len(new) > 1 else [0.0] * 6,
            'drift': (v[-third:].mean(axis=0) - v[:third].mean(axis=0)).round(4).tolist(),
            'updates': len(new),
        }
    turned = np.ptp(values[:, 0], axis=0).max()
    return {'seconds': round(rows[-1, 0] - rows[0, 0], 2), 'samples': len(rows),
            'moved': bool(turned > MOVED), 'groups': out}


def problems(summary):
    """그대로 쓰면 안 되는 이유들. 없으면 빈 목록."""
    found = []
    if summary['moved']:
        found.append('기록하는 동안 관절이 움직임')
    torque = summary['groups']['jts']
    if not np.any(torque['mean']):
        found.append('관절 토크가 모두 0. 실제 로봇에 연결되지 않은 것으로 보임')
    elif torque['updates'] < 5:
        found.append('관절 토크 값이 거의 바뀌지 않음. 드라이버 연결을 확인')
    return found


def report(meta):
    """result.md 내용"""
    s = meta['summary']
    lines = [f"# 토크 기록: {meta['name']}", '',
             f"- 시각: {meta['time']}, {s['seconds']}초, {s['samples']}번 읽음",
             '- 확인 방법: **실기 (정지 상태에서 읽기만 함)**',
             f"- 커밋: {meta['commit']}",
             f"- 공구: {meta['tool'] or '없음(빈손)'}, 무게 {_or(meta['weight_g'], 'g')}, "
             f"파지점 {_or(meta['grasp_mm'], 'mm')}",
             f"- 로봇에 설정된 TCP: {meta['robot_tcp'] or '없음'}, 공구: {meta['robot_tool'] or '없음'}",
             f"- 메모: {meta['note'] or '-'}"]
    lines += [f'- **주의: {p}**' for p in meta['problems']]
    for key, title in GROUPS.items():
        g = s['groups'][key]
        names = ['Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz'] if key == 'force' else [f'J{i}' for i in range(1, 7)]
        unit = {'q': '도', 'force': 'N, Nm'}.get(key, 'Nm')
        lines += ['', f"## {title} ({unit}), 값이 {g['updates']}번 바뀜", '',
                  '| | ' + ' | '.join(names) + ' |', '|---' * 7 + '|']
        for row, label in (('mean', '평균'), ('std', '흔들림(표준편차)'), ('drift', '처음과 끝의 차이')):
            lines.append(f'| {label} | ' + ' | '.join(f'{v:.3f}' for v in g[row]) + ' |')
    return '\n'.join(lines) + '\n'


def save(root, meta, rows):
    """새 폴더에 세 파일을 남기고 그 폴더를 돌려준다. 있던 기록은 덮어쓰지 않는다."""
    folder = Path(root) / f"{meta['time'].replace(':', '').replace(' ', '-')}-{meta['name']}"
    folder.mkdir()
    with open(folder / 'data.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows([f'{v:.5g}' if i else f'{v:.3f}' for i, v in enumerate(r)] for r in rows)
    (folder / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2) + '\n',
                                      encoding='utf-8')
    (folder / 'result.md').write_text(report(meta), encoding='utf-8')
    return folder


class Reader:
    """읽기 서비스에만 연결한다."""

    def __init__(self):
        import rclpy
        from dsr_msgs2 import srv
        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node('torque_log')
        self.clients = {}
        for name, typ in (('aux_control/get_current_posj', srv.GetCurrentPosj),
                          ('aux_control/get_joint_torque', srv.GetJointTorque),
                          ('aux_control/get_external_torque', srv.GetExternalTorque),
                          ('aux_control/get_tool_force', srv.GetToolForce),
                          ('system/get_robot_state', srv.GetRobotState),
                          ('tcp/get_current_tcp', srv.GetCurrentTcp),
                          ('tool/get_current_tool', srv.GetCurrentTool)):
            self.clients[name] = self.node.create_client(typ, PREFIX + name), typ
        for name, (client, _) in self.clients.items():
            if not client.wait_for_service(timeout_sec=5.0):
                raise LogError(f'{PREFIX + name} 서비스가 없음. roboton이 켜져 있는지 확인')

    def ask(self, *names):
        """여러 값을 한꺼번에 묻고 모두 기다린다."""
        futures = [self.clients[n][0].call_async(self.clients[n][1].Request()) for n in names]
        end = time.monotonic() + 3.0
        for name, future in zip(names, futures):
            self.rclpy.spin_until_future_complete(self.node, future,
                                                  timeout_sec=max(0.0, end - time.monotonic()))
            if not future.done() or future.result() is None or not future.result().success:
                raise LogError(f'로봇이 답하지 않음: {name}')
        return [f.result() for f in futures]

    def state(self):
        return int(self.ask('system/get_robot_state')[0].robot_state)

    def sample(self):
        q, jts, ext, force = self.ask('aux_control/get_current_posj', 'aux_control/get_joint_torque',
                                      'aux_control/get_external_torque', 'aux_control/get_tool_force')
        return [*q.pos, *jts.jts, *ext.ext_torque, *force.tool_force]  # 힘의 기준은 받침대(ref=0)

    def close(self):
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def record(reader, seconds):
    rows, start = [], time.monotonic()
    while (now := time.monotonic() - start) < seconds:
        rows.append([now, *reader.sample()])
        time.sleep(max(0.0, len(rows) / RATE - (time.monotonic() - start)))
    return rows


def commit():
    try:
        run = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, check=True).stdout.strip()
        return run('rev-parse', '--short', 'HEAD') + (' (커밋 안 한 코드 변경 있음)'
                                                      if run('status', '--porcelain', '--', 'src') else '')
    except (OSError, subprocess.CalledProcessError):
        return '알 수 없음'


def parse(argv=None):
    p = argparse.ArgumentParser(description='멈춰 있는 로봇의 토크를 기록한다. 로봇을 움직이지 않는다.')
    p.add_argument('name', help='실험 이름. 영문, 숫자, -만. 예: empty-hand')
    p.add_argument('--seconds', type=float, default=20.0)
    p.add_argument('--tool', default='', help='들고 있는 공구. 빈손이면 생략')
    p.add_argument('--weight-g', type=float, help='저울로 잰 무게(g)')
    p.add_argument('--grasp-mm', type=float, help='공구 끝에서 잰 파지점(mm)')
    p.add_argument('--note', default='')
    args = p.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9-]+', args.name):
        p.error('이름에는 영문, 숫자, -만 쓸 수 있습니다')
    if not 1 <= args.seconds <= 600:
        p.error('시간은 1초에서 600초 사이여야 합니다')
    return args


def run(args):
    if not OUT.is_dir():
        raise LogError(f'{OUT} 폴더가 없음. 저장소 맨 위 폴더에서 실행')
    reader = Reader()
    try:
        if (state := reader.state()) != STANDBY:
            raise LogError(f'로봇이 대기 상태가 아님(상태 {state}). 멈춘 뒤 다시 실행')
        tcp, tool = (r.info for r in reader.ask('tcp/get_current_tcp', 'tool/get_current_tool'))
        log.info(f'{args.seconds:.0f}초 동안 기록합니다. 로봇과 케이블을 건드리지 마세요.')
        when = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        rows = record(reader, args.seconds)
    finally:
        reader.close()
    summary = summarize(rows)
    meta = {'name': args.name, 'time': when, 'commit': commit(), 'tool': args.tool,
            'weight_g': args.weight_g, 'grasp_mm': args.grasp_mm, 'note': args.note,
            'robot_tcp': tcp, 'robot_tool': tool, 'problems': problems(summary), 'summary': summary}
    folder = save(OUT, meta, rows)
    for p in meta['problems']:
        log.warning(p)
    torque = summary['groups']['jts']
    log.info('관절 토크 평균(Nm): ' + ', '.join(f'{v:.2f}' for v in torque['mean']))
    log.info('관절 토크 흔들림(Nm): ' + ', '.join(f'{v:.3f}' for v in torque['std']))
    log.info(f'저장: {folder}')
    return folder


def _or(value, unit):
    return '안 잼' if value is None else f'{value:g} {unit}'


def cli():
    args = parse()
    try:
        run(args)
    except LogError as e:
        log.error(str(e))
        raise SystemExit(1)
    except KeyboardInterrupt:
        log.warning('중단함. 저장하지 않았습니다.')
        raise SystemExit(130)


if __name__ == '__main__':
    cli()
