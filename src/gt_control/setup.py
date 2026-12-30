from setuptools import find_packages, setup

package_name = 'gt_control'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/scene', ['../../docs/scene/scene.json', '../../docs/scene/hooks.json', '../../docs/scene/tools.json']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ROKEY D-3',
    maintainer_email='jsy0605@users.noreply.github.com',
    description='로봇과 그리퍼 제어',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'auto_calib = gt_control.auto_calib:cli',
            'hang = gt_control.hang:cli',
            'hang_run = gt_control.hang_run:cli',
            'posture = gt_control.posture:cli',
            'ruler_hover = gt_control.ruler_hover:cli',
            'ruler_touch = gt_control.ruler_touch:cli',
            'ruler_hold = gt_control.ruler_hold:cli',
            'ruler_shake = gt_control.ruler_shake:cli',
            'ruler_views = gt_control.ruler_views:cli',
            'scene_scan = gt_control.scene_scan:cli',
            'overview = gt_control.overview:cli',
            'tool_pick = gt_control.tool_pick:cli',
            'tool_give = gt_control.tool_give:cli',
            'tool_tilt = gt_control.tool_tilt:cli',
            'tool_balance = gt_control.tool_balance:cli',
            'tool_shoot = gt_control.tool_shoot:cli',
            'torque_log = gt_control.torque_log:cli',
            'shake_report = gt_control.shake_report:cli',
            'board_plan = gt_control.board_plan:cli',
            'board_view = gt_control.board_view:main',
            'board_sim = gt_control.board_sim:cli',
            'board_run = gt_control.board_run:cli',
            'board_return = gt_control.board_return:cli',
            'board_take = gt_control.board_take:cli',
            'board_look = gt_control.board_look:cli',
        ],
    },
)
