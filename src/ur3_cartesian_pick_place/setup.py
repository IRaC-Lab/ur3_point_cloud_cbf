from setuptools import setup
from glob import glob
import os

package_name = 'ur3_cartesian_pick_place'

setup(
    name=package_name,
    version='0.0.1',

    packages=[package_name],

    data_files=[
        ('share/ament_index/resource_index/packages', [ 'resource/' + package_name ]),

        ('share/' + package_name, [ 'package.xml' ]),

        (os.path.join( 'share', package_name, 'launch' ), glob( 'launch/*.launch.py' )),

        (os.path.join( 'share', package_name, 'config' ), glob( 'config/*.yaml' )),
    ],

    install_requires=['setuptools', 'numpy', 'PyYAML'],

    zip_safe=True,

    maintainer='user',

    maintainer_email='user@example.com',

    description=('UR3 Cartesian velocity Pick and Place ' 'with Robotiq 2F-85'),

    license='Apache-2.0',

    entry_points={
        'console_scripts': [
            'pick_place_original_cbf_controller = ur3_cartesian_pick_place.pick_place_original_cbf_controller:main',
            'final18_latency_recorder = ur3_cartesian_pick_place.final18_latency_recorder:main',
            'final18_bringup_gate = ur3_cartesian_pick_place.final18_bringup_gate:main',
            'robot_response_latency = ur3_cartesian_pick_place.robot_response_latency:main',
        ],
    },
)
