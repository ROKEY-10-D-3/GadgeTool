"""손으로 끼운 망치 기록을 분석해 results.csv와 그래프를 만든다. 로봇에 연결하지 않는다.

저장소 맨 위에서, env.bash를 불러온 뒤 실행:
  python3 docs/devlog/files/2026-12-28-hammer-by-hand/analyze.py
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gt_control.auto_calib import forward
from gt_control.center_of_mass import gravity_torque, joint_lines

HERE = Path(__file__).resolve().parent
G, SCALE_G = 9.80665, 290  # 저울로 잰 망치 무게(g)
BEFORE = ['113333', '113402', '113441']
AFTER = ['120625']
HAMMER = {'115438': 'center', '115503': 'center', '120030': 'far', '120138': 'far',
          '120420': 'near', '120442': 'near'}  # 115031은 잘못 기록해 뺌
LABEL = {'empty': '빈손', 'center': '테이프 가운데', 'far': '무거운 쪽에서 20 mm 멀리',
         'near': '무거운 쪽으로 5 mm 가까이'}
COLOR = {'empty': '#666666', 'center': '#257de0', 'far': '#f47230', 'near': '#00b894'}
INK, SOFT, GRID = '#191919', '#666666', '#e6e6e6'


def load(stamp):
    folder, = HERE.parent.glob(f'2026-12-28-{stamp}-*')
    with open(folder / 'data.csv', encoding='utf-8') as f:
        rows = np.array(list(csv.reader(f))[1:], dtype=float)
    note = json.loads((folder / 'meta.json').read_text(encoding='utf-8'))['note']
    return {'stamp': stamp, 'q': rows[:, 1:7].mean(0), 'jts': rows[:, 7:13].mean(0), 'note': note}


def solve(change, axes, points, tip):
    """관절 토크 차이 -> 무게(N), 앞쪽 모멘트, 왼쪽 모멘트(Nm). 긴 방향을 몰라도 된다."""
    w = gravity_torque(axes, points, 1.0, tip)
    a = np.column_stack([w] + [gravity_torque(axes, points, 1.0, tip + d) - w for d in np.eye(3)[:2]])
    x = np.linalg.lstsq(a, change, rcond=None)[0]
    return x * np.sign(x[0])


def style(ax):
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0)
    ax.set_axisbelow(True)


def main():
    plt.rcParams.update({'font.family': ['Noto Sans CJK JP', 'sans-serif'],
                         'axes.unicode_minus': False, 'text.color': INK, 'axes.labelcolor': SOFT,
                         'font.size': 11, 'figure.dpi': 150})
    before, after = [load(s) for s in BEFORE], [load(s) for s in AFTER]
    tools = [dict(load(s), kind=k) for s, k in HAMMER.items()]
    base = {'before': np.mean([r['jts'] for r in before], 0), 'after': np.mean([r['jts'] for r in after], 0)}
    frames = forward(before[0]['q'])
    axes, points = joint_lines(frames)
    tip = points[-1] + frames[-1][:3, 2] * 0.2084
    for r in tools:
        for b, zero in base.items():
            w, fore, left = solve(r['jts'] - zero, axes, points, tip)
            r[b] = {'g': w / G * 1000, 'fore': fore / w * 1000, 'left': left / w * 1000}

    with open(HERE / 'results.csv', 'w', newline='', encoding='utf-8') as f:
        out = csv.writer(f)
        out.writerow(['record', 'position', 'baseline', 'weight_g', 'fore_mm', 'left_mm', 'distance_mm'])
        for r in tools:
            for b in base:
                v = r[b]
                out.writerow([r['stamp'], r['kind'], b, f"{v['g']:.0f}", f"{v['fore']:.1f}", f"{v['left']:.1f}",
                              f"{np.hypot(v['fore'], v['left']):.1f}"])

    # 공구가 앞뒤로 옮겨졌다면 J2, J3, J5가 같은 만큼 변해야 한다
    middle = {k: np.mean([r['jts'] for r in tools if r['kind'] == k], 0) for k in ('center', 'far', 'near')}
    with open(HERE / 'joint_check.csv', 'w', newline='', encoding='utf-8') as f:
        out = csv.writer(f)
        out.writerow(['change_from_center', 'J2_Nm', 'J3_Nm', 'J5_Nm'])
        for k in ('far', 'near'):
            out.writerow([k] + [f'{v:+.3f}' for v in (middle[k] - middle['center'])[[1, 2, 4]]])

    # 1. 관절 토크가 어떻게 변했나
    order = [dict(r, kind='empty') for r in before] + tools + [dict(r, kind='empty') for r in after]
    fig, panels = plt.subplots(2, 1, figsize=(9, 6.4), sharex=True, sharey=True)
    for ax, joint, side in zip(panels, (3, 4), ('J4 (좌우 치우침을 느낌)', 'J5 (앞뒤 치우침을 느낌)')):
        y = [r['jts'][joint] - base['before'][joint] for r in order]
        style(ax)
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.axhline(0, color=SOFT, lw=1)
        ax.plot(range(len(y)), y, color='#c8c8c8', lw=1.5, zorder=2)
        for i, r in enumerate(order):
            ax.plot(i, y[i], 'o', ms=10, color=COLOR[r['kind']], mec='white', mew=2, zorder=3)
        ax.annotate(f'빈손인데 {y[-1]:+.3f}', (len(y) - 1, y[-1]), xytext=(-12, 0), textcoords='offset points',
                    ha='right', va='center')
        ax.set_title(side, loc='left', fontsize=11, color=INK)
        ax.set_ylabel('처음 빈손과의 차이 (Nm)')
    panels[1].set_xticks(range(len(order)), [f"{r['stamp'][:2]}:{r['stamp'][2:4]}" for r in order])
    panels[1].set_xlabel('기록한 시각')
    fig.legend([plt.Line2D([], [], marker='o', ls='', ms=9, color=COLOR[k]) for k in LABEL], LABEL.values(),
               loc='upper left', bbox_to_anchor=(0.07, 0.935), ncol=4, frameon=False, fontsize=10)
    fig.suptitle('공구를 뺀 뒤에도 빈손 값이 처음으로 돌아오지 않았다', x=0.08, ha='left', fontsize=14, weight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(HERE / 'torque_change.png')

    # 2. 계산한 무게
    fig, ax = plt.subplots(figsize=(9, 4.2))
    style(ax)
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.axvline(SCALE_G, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(SCALE_G, -0.75, f'저울 {SCALE_G} g', ha='center', va='bottom')
    for i, r in enumerate(tools):
        low, high = sorted((r['before']['g'], r['after']['g']))
        ax.plot([low, high], [i, i], color=COLOR[r['kind']], lw=5, solid_capstyle='round')
        ax.text(low - 3, i, f'{low:.0f}~{high:.0f} g', ha='right', va='center', color=SOFT)
    ax.set_yticks(range(len(tools)), [LABEL[r['kind']] for r in tools], color=INK)
    ax.set_ylim(len(tools) - 0.5, -0.9)
    ax.set_xlim(200, 340)
    ax.set_xlabel('토크로 계산한 무게 (g). 막대는 처음 빈손과 마지막 빈손 중 어느 것을 빼는지에 따른 차이')
    fig.suptitle('무게는 저울 값과 비슷하게 나왔다', x=0.02, ha='left', fontsize=14, weight='bold')
    fig.tight_layout()
    fig.savefig(HERE / 'weight.png')

    # 3. 계산한 무게중심 위치
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    style(ax)
    ax.grid(color=GRID, lw=0.8)
    ax.axhline(0, color=SOFT, lw=1)
    ax.axvline(0, color=SOFT, lw=1)
    ax.plot(0, 0, '+', ms=16, mew=2, color=INK)
    ax.annotate('손끝', (0, 0), xytext=(8, 7), textcoords='offset points', color=INK)
    for r in tools:
        a, b = ((r[k]['left'], r[k]['fore']) for k in ('before', 'after'))
        c = COLOR[r['kind']]
        ax.plot(*zip(a, b), color=c, lw=1.2, alpha=0.6)
        ax.plot(*a, 'o', ms=10, color=c, mec='white', mew=1.5, zorder=3)
        ax.plot(*b, 'o', ms=9, mfc='white', mec=c, mew=2, zorder=3)
    marks = [plt.Line2D([], [], marker='o', ls='', ms=9, color=COLOR[k]) for k in ('center', 'far', 'near')]
    marks += [plt.Line2D([], [], marker='o', ls='', ms=9, color=SOFT),
              plt.Line2D([], [], marker='o', ls='', ms=9, mfc='white', mec=SOFT, mew=2)]
    ax.legend(marks, [LABEL[k] for k in ('center', 'far', 'near')] + ['처음 빈손을 뺐을 때', '마지막 빈손을 뺐을 때'],
              loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=10)
    ax.set_aspect('equal')
    ax.set_xlim(30, -30)  # 로봇 뒤에서 본 방향이라 왼쪽이 왼쪽에 오게 뒤집는다
    ax.set_ylim(-35, 30)
    ax.xaxis.set_major_formatter(lambda v, _: f'{abs(v):.0f}')
    ax.yaxis.set_major_formatter(lambda v, _: f'{abs(v):.0f}')
    ax.set_xlabel('← 왼쪽    손끝에서 무게중심까지 (mm)    오른쪽 →')
    ax.set_ylabel('← 뒤    (mm)    앞 →')
    fig.suptitle('어느 빈손 값을 빼느냐에 따라 위치가 약 20 mm 바뀐다', x=0.03, ha='left', fontsize=14, weight='bold')
    fig.tight_layout()
    fig.savefig(HERE / 'center_position.png')


if __name__ == '__main__':
    main()
