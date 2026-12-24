from setuptools import find_packages, setup

package_name = 'gt_control'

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
    description='로봇과 그리퍼 제어',
    license='TODO: License declaration',
    entry_points={
        'console_scripts': [],
    },
)
