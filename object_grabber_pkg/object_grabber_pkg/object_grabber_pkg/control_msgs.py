from itertools import chain
import time

import numpy as np

from hello_helpers.joint_qpos_conversion import JointStateMapping, get_Idx
from std_msgs.msg import Float64MultiArray

import copy

# Definition of the tool of the robot
Idx = get_Idx('eoa_wrist_dw3_tool_sg3')

# Function to get the command for the current joint states
def current_pose_cmd(joint_status: dict) -> list[float]:
	pose = np.zeros(Idx.num_joints)
	pose[Idx.ARM] = sum(joint_status[joint] for joint in JointStateMapping.ROS_ARM_JOINTS)
	pose[Idx.LIFT] = joint_status[JointStateMapping.ROS_LIFT_JOINT]
	pose[Idx.WRIST_ROLL] = joint_status[JointStateMapping.ROS_WRIST_ROLL]
	pose[Idx.WRIST_PITCH] = joint_status[JointStateMapping.ROS_WRIST_PITCH]
	pose[Idx.WRIST_YAW] = joint_status[JointStateMapping.ROS_WRIST_YAW]
	pose[Idx.HEAD_PAN] = joint_status[JointStateMapping.ROS_HEAD_PAN]
	pose[Idx.HEAD_TILT] = joint_status[JointStateMapping.ROS_HEAD_TILT]
	pose[Idx.GRIPPER] = joint_status[JointStateMapping.ROS_GRIPPER_FINGER]
	return pose

# Function to get the initial position of the robot based on the joint status and kinematic chain for inverse kinematics
def get_init_position(joint_status: dict, chain) -> list[float]:
	def bound_range(name, value):
		names = [l.name for l in chain.links]
		index = names.index(name)
		bounds = chain.links[index].bounds
		return min(max(value, bounds[0]), bounds[1])

	return [0.0,
			0.0,
			0.0,
			bound_range(JointStateMapping.ROS_LIFT_JOINT, joint_status[JointStateMapping.ROS_LIFT_JOINT]),
			0.0,
			bound_range(JointStateMapping.ROS_ARM_JOINTS[3], joint_status[JointStateMapping.ROS_ARM_JOINTS[3]]),
			bound_range(JointStateMapping.ROS_ARM_JOINTS[2], joint_status[JointStateMapping.ROS_ARM_JOINTS[2]]),
			bound_range(JointStateMapping.ROS_ARM_JOINTS[1], joint_status[JointStateMapping.ROS_ARM_JOINTS[1]]),
			bound_range(JointStateMapping.ROS_ARM_JOINTS[0], joint_status[JointStateMapping.ROS_ARM_JOINTS[0]]),
			bound_range(JointStateMapping.ROS_WRIST_YAW, joint_status[JointStateMapping.ROS_WRIST_YAW]),
			0.0,
			bound_range(JointStateMapping.ROS_WRIST_PITCH, joint_status[JointStateMapping.ROS_WRIST_PITCH]),
			bound_range(JointStateMapping.ROS_WRIST_ROLL, joint_status[JointStateMapping.ROS_WRIST_ROLL]),
			0.0,
			0.0]

# Function to generate the command to open the gripper
def open_gripper(joint_status: dict) -> list[Float64MultiArray]:
	res = []
	msg = Float64MultiArray()
	data = current_pose_cmd(joint_status=joint_status)
	data[Idx.GRIPPER] = 1.0
	msg.data = list(data)
	res.append(copy.deepcopy(msg))
	return res

# Function to generate the commands to close the gripper and lift the arm slightly
def close_gripper(joint_status: dict) -> list[Float64MultiArray]:
	res = []
	msg = Float64MultiArray()
	data = current_pose_cmd(joint_status=joint_status)
	data[Idx.GRIPPER] = 0.2
	msg.data = list(data)
	res.append(copy.deepcopy(msg))
	data[Idx.LIFT] = data[Idx.LIFT] + 0.05
	msg.data = list(data)
	res.append(copy.deepcopy(msg))
	data[Idx.ARM] = 0
	msg.data = list(data)
	res.append(copy.deepcopy(msg))
	return res

# Function to generate the command to move the robot to a specific joint position
def move_robot_to_qpos(target_qpos: list[float], joint_status: dict) -> list[Float64MultiArray]:
	res = []
	msg = Float64MultiArray()
	data = current_pose_cmd(joint_status=joint_status)
	if target_qpos[Idx.LIFT] - data[3] > 0.05:
		data[Idx.LIFT] = target_qpos[3]
		msg.data = list(data)
		res.append(copy.deepcopy(msg))
	data[Idx.WRIST_ROLL] = target_qpos[12]
	data[Idx.WRIST_PITCH] = target_qpos[11]
	data[Idx.WRIST_YAW] = target_qpos[9]
	msg.data = list(data)
	res.append(copy.deepcopy(msg))
	data[Idx.BASE_TRANSLATE] = target_qpos[1]
	msg.data = list(data)
	res.append(copy.deepcopy(msg))
	data[Idx.BASE_TRANSLATE] = 0
	data[Idx.ARM] = sum(target_qpos[5:9])
	msg.data = list(data)
	res.append(copy.deepcopy(msg))
	print(msg)
	return res

# Function to generate commands to scan the environment
def generate_scan_positions(head_tilt: float, steps: int, joint_status: dict, joint_limits: dict) -> list[Float64MultiArray]:
	res = []
	msg = Float64MultiArray()
	data = stow_position(joint_status=joint_status)[0].data
	data[Idx.HEAD_TILT] = head_tilt
	data[Idx.ARM] = 0
	msg.data = list(data)
	res.append(copy.deepcopy(msg))

	far_left_pan, far_right_pan = joint_limits['joint_head_pan']

	pan_angles = np.linspace(far_left_pan, far_right_pan, steps)
	for angle in pan_angles:
		data[Idx.HEAD_PAN] = angle
		msg.data = list(data)
		res.append(copy.deepcopy(msg))

	return res

# Function to generate the command the robot into a stowed position
def stow_position(joint_status: dict) -> list[Float64MultiArray]:
	msg = Float64MultiArray()
	data = current_pose_cmd(joint_status=joint_status)
	data[Idx.ARM] = 0.0
	data[Idx.HEAD_PAN] = 0.0
	data[Idx.HEAD_TILT] = 0.0
	data[Idx.WRIST_YAW] = 3.3
	data[Idx.WRIST_PITCH] = -1.0
	data[Idx.WRIST_ROLL] = 0.0
	data[Idx.GRIPPER] = 0.2
	msg.data = list(data)
	return [msg]

def rotate_by(angle: float, joint_status) -> Float64MultiArray:
	msg = Float64MultiArray()
	data = current_pose_cmd(joint_status=joint_status)
	data[Idx.BASE_ROTATE] = angle
	msg.data = list(data)
	return msg

