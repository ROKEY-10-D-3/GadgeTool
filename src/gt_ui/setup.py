from glob import glob

from setuptools import find_packages, setup

package_name = 'gt_ui'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/static', glob('static/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ROKEY D-3',
    maintainer_email='jsy0605@users.noreply.github.com',
    description='사용자 화면과 관리자(티치펜던트) 화면',
    license='TODO: License declaration',
    entry_points={'console_scripts': ['ui = gt_ui.server:main']},
)
