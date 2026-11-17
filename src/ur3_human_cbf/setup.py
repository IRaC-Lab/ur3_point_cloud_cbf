from glob import glob
from setuptools import find_packages, setup

package_name = 'ur3_human_cbf'

setup(
    name=package_name,
    version='0.6.0',

    packages=find_packages(exclude=['test']),

    data_files=[
        ('share/ament_index/resource_index/packages', [ 'resource/' + package_name ],),

        ('share/' + package_name, [ 'package.xml' ],),

        ('share/' + package_name + '/launch', glob('launch/*.launch.py'),),

        ('share/' + package_name + '/config', glob('config/*.yaml'),),
        ('share/' + package_name + '/models', glob('models/*'),),
    ],

    install_requires=['setuptools'],

    zip_safe=True,

    maintainer='user',

    maintainer_email='user@example.com',

    description=('Dual-camera human point clouds and robot-sphere distance estimation'),

    license='Apache-2.0',

    entry_points={
        'console_scripts': [
            'human_robot_distance = ur3_human_cbf.human_robot_distance:main',
            'align_depth_to_color = ur3_human_cbf.align_depth_to_color:main',
            'point_cloud = ur3_human_cbf.point_cloud:main',
            'point_cloud_fps = ur3_human_cbf.point_cloud_fps:main',
        ],
    },
)
