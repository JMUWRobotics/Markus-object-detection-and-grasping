import os

import rclpy
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, SetEnvironmentVariable, \
	GroupAction
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_context import LaunchContext
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
	logger = rclpy.logging.get_logger('object_grabbing_launch')

	stretch_core_path = get_package_share_directory('stretch_core')
	object_grabber_path = get_package_share_directory('object_grabber_pkg')

	map_path_param = DeclareLaunchArgument(
		'map',
		default_value=os.path.expanduser('~/stretch_user/maps/map.yaml'),
		description='Full path to the map.yaml file to use for localization',
    )

	keepout_map_path_param = DeclareLaunchArgument(
		'keepout_map',
		default_value=os.path.expanduser('~/stretch_user/maps/keepout_map.yaml'),
		description='Full path to the map.yaml file to use for navigation',
    )

	params_file_param = DeclareLaunchArgument(
		'params_file',
		default_value=os.path.join(object_grabber_path, 'config', 'nav2_params.yaml'),
		description='Full path to the ROS2 parameters file to use for all launched nodes',
    )

	declare_log_level_param = DeclareLaunchArgument(
		'log_level', default_value='INFO', description='log level',
    )

	# Error out if the map file does not exist
	def file_check(context: LaunchContext, param):
		map_path = LaunchConfiguration(param).perform(context)
		if not os.path.exists(map_path):
			msg = param + ' file not found in given path: {}'.format(map_path)
			logger.error(msg)
			raise FileNotFoundError(msg)
		if not map_path.endswith('.yaml'):
			msg = param + ' file is not a yaml file: {}'.format(map_path)
			logger.error(msg)
			raise FileNotFoundError(msg)
		logger.info(param + ' file found: {}'.format(map_path))

	map_path_check_action = OpaqueFunction(function=lambda context: file_check(context, 'map'))
	keepout_map_path_check_action = OpaqueFunction(function=lambda context: file_check(context, 'keepout_map'))
	param_file_check_action = OpaqueFunction(function=lambda context: file_check(context, 'params_file'))

	stretch_driver_launch = IncludeLaunchDescription(
		PythonLaunchDescriptionSource([stretch_core_path, '/launch/stretch_driver.launch.py']),
		launch_arguments={'mode': 'navigation',
						  'broadcast_odom_tf': 'True'
						  }.items(),
    )

	rplidar_launch = IncludeLaunchDescription(
		PythonLaunchDescriptionSource([stretch_core_path, '/launch/rplidar.launch.py']),
    )

	d435_launch = IncludeLaunchDescription(
		PythonLaunchDescriptionSource([stretch_core_path, '/launch/d435i_basic.launch.py']),
	)

	configured_params = ParameterFile(
		RewrittenYaml(
			source_file=LaunchConfiguration('params_file'),
			root_key='',
			param_rewrites={
				'use_sim_time': 'false',
				'autostart': 'true',
			},
			convert_types=True,
        ),
		allow_substs=True,

	)

	nav_remappings = [('/cmd_vel', '/stretch/cmd_vel')]

	use_respawn = False

	localization_nodes = GroupAction(
		actions=[
			Node(
				package='nav2_map_server',
				executable='map_server',
				name='map_server',
				output='screen',
				respawn=use_respawn,
				respawn_delay=2.0,
				parameters=[configured_params, {'yaml_filename': LaunchConfiguration('map')}],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
			),

			Node(
				package='nav2_amcl',
				executable='amcl',
				name='amcl',
				output='screen',
				respawn=use_respawn,
				respawn_delay=2.0,
				parameters=[configured_params],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
			),

			Node(
				package='nav2_lifecycle_manager',
				executable='lifecycle_manager',
				name='lifecycle_manager_localization',
				output='screen',
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
				parameters=[{'autostart': True},
							{'node_names': [
								'map_server',
								'amcl'
							]}],
			),
		],
	)

	navigation_nodes = GroupAction(
		actions=[
			Node(
				package='nav2_map_server',
				executable='map_server',
				name='keepout_map_server',
				output='screen',
				parameters=[configured_params, {'yaml_filename': LaunchConfiguration('keepout_map')}],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
				emulate_tty=True,
			),

			Node(
				package='nav2_map_server',
				executable='costmap_filter_info_server',
				name='costmap_filter_info_server',
				output='screen',
				emulate_tty=True,  # https://github.com/ros2/launch/issues/188
				parameters=[configured_params]
			),

			Node(
				package='nav2_bt_navigator',
				executable='bt_navigator',
				name='bt_navigator',
				output='screen',
				parameters=[configured_params,
					{'default_bt_xml_filename': os.path.join(object_grabber_path, 'config', 'nav_to_pose_bt.xml')},
					{'default_nav_to_pose_bt_xml': os.path.join(object_grabber_path, 'config', 'nav_to_pose_bt.xml')},
					{'default_nav_through_poses_bt_xml': os.path.join(object_grabber_path, 'config', 'nav_to_pose_bt.xml')}],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
            ),

			Node(
				package='nav2_planner',
				executable='planner_server',
				name='planner_server',
				output='screen',
				parameters=[configured_params],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
            ),

			Node(
				package='nav2_controller',
				executable='controller_server',
				output='screen',
				parameters=[configured_params],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
				remappings=nav_remappings
            ),

			Node(
				package='nav2_behaviors',
				executable='behavior_server',
				name='behavior_server',
				output='screen',
				parameters=[configured_params],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
            ),

			Node(
				package='nav2_lifecycle_manager',
				executable='lifecycle_manager',
				name='lifecycle_manager_navigation',
				output='screen',
				parameters=[{'use_sim_time': False},
							{'autostart': True},
							{'node_names': ['keepout_map_server',
											'costmap_filter_info_server',
								            'controller_server',
											'planner_server',
											'behavior_server',
											'bt_navigator',
											# 'waypoint_follower'
											]}
							],
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
			)
		],
    )

	object_grabber_nodes = GroupAction(
		actions=[
			Node(
				package='object_grabber_pkg',
				executable='object_detector_node',
				name='object_detector_node',
				output='screen',
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
			),
			Node(
				package='object_grabber_pkg',
				executable='object_grabber_node',
				name='object_grabber_node',
				output='screen',
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
			),
			Node(
				package='object_grabber_pkg',
				executable='object_planner_node',
				name='object_planner_node',
				output='screen',
				arguments=['--ros-args', '--log-level', LaunchConfiguration('log_level')],
			),
		]
	)


	return LaunchDescription([
		SetEnvironmentVariable('RCUTILS_LOGGING_BUFFERED_STREAM', '1'),

		map_path_param,
		keepout_map_path_param,
		params_file_param,
		declare_log_level_param,

		map_path_check_action,
		keepout_map_path_check_action,
		param_file_check_action,

		stretch_driver_launch,
		d435_launch,
		rplidar_launch,

		localization_nodes,
		navigation_nodes,
		object_grabber_nodes,
	],
    )
