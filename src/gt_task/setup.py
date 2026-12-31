from setuptools import find_packages, setup

package_name = 'gt_task'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ROKEY D-3',
    maintainer_email='jsy0605@users.noreply.github.com',
    description='작업 순서 결정과 명령 변경 대응',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'ruler_task = gt_task.ruler_task:cli',
            'tool_task = gt_task.tool_task:cli',
            'give_task = gt_task.give_task:cli',
            'give_voice = gt_task.give_voice:cli',
            'board_cycle = gt_task.board_cycle:cli',
        ],
    },
)
