import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'object_grabber_pkg'
setup(
    name=package_name, version='0.0.0',
    packages=find_packages(),
    package_dir={'': '.'},
    data_files=[('share/ament_index/resource_index/packages', ['resource/' + package_name]),
                (os.path.join('share', package_name), ['package.xml']),
				(os.path.join('share', package_name, 'launch'), glob('launch/*')),
				(os.path.join('share', package_name, 'config'), glob('config/*')), ],
	install_requires=[
        'setuptools',
		'numpy',
		'opencv-python',
		'ultralytics',
		'tf2_ros',
		'tf2_geometry_msgs',
		'tf2_sensor_msgs',
		'ikpy', 'rclpy',
		'ament_index_python', ],
	zip_safe=True,
	maintainer='hello-robot',
	maintainer_email='hello-robot@todo.todo',
	description='TODO: Package description',
	license='Apache-2.0', tests_require=['pytest'],
	entry_points={
        'console_scripts': [
            'object_detector_node = object_grabber_pkg.object_detector_node:main',
            'object_grabber_node = object_grabber_pkg.object_grabber_node:main',
            'object_planner_node = object_grabber_pkg.object_planner_node:main',
        ],
    }
)
