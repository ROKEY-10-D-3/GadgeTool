from glob import glob

from setuptools import find_packages, setup

package_name = 'gt_bringup'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml') + glob('config/*.npy')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ROKEY D-3',
    maintainer_email='jsy0605@users.noreply.github.com',
    description='전체 실행 launch와 공용 설정',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [
            'fake_vision = gt_bringup.fakes:vision',
            'fake_control = gt_bringup.fakes:control',
            'camera_share = gt_bringup.camera_share:main',
            'cloud_share = gt_bringup.cloud_share:main',
            'lan_bridge = gt_bringup.lan_bridge:main',
        ],
    },
)
