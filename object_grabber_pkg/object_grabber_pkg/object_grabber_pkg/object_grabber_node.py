import rclpy
import asyncio
from rclpy.node import Node
from rclpy.action import ActionServer
from nav_msgs.msg import Odometry
from std_srvs.srv import Trigger
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String, Float64MultiArray
import numpy as np
from tf2_ros import TransformListener, Buffer
from rclpy.time import Time

import ikpy.urdf.utils
import ikpy.utils.geometry
import ikpy.chain
import ikpy

import xml.etree.ElementTree as ET

from object_grabber_pkg import control_msgs as mv
from tf2_geometry_msgs import do_transform_point

from object_grabber_interfaces.action import GoalPoint

from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy


import time
from rclpy.callback_groups import ReentrantCallbackGroup

class ObjectGrabber(Node):
    def __init__(self):
        super().__init__('object_grabber_node')

        # Callback groups for parallel execution
        self.cb_group_default = ReentrantCallbackGroup()
        self.cb_group_action = ReentrantCallbackGroup()

        # Create action server for grab_object requests
        self._action_server = ActionServer(
            self,
            GoalPoint,
            'object_grabber/grab_object',
            self.execute_action,
            callback_group=self.cb_group_action,
        )

        self.declare_parameter('added_distance', 0.00)  # [m] Additional distance in the direction of the object in x-y plane

        # Create service clients for robot control
        self.activate_streaming_position_service = self.create_client(
            Trigger, '/activate_streaming_position', callback_group=self.cb_group_default)
        self.deactivate_streaming_position_service = self.create_client(
            Trigger, '/deactivate_streaming_position', callback_group=self.cb_group_default)
        self.switch_to_position_mode_service = self.create_client(
            Trigger, '/switch_to_position_mode', callback_group=self.cb_group_default)
        self.switch_to_navigation_mode_service = self.create_client(
            Trigger, '/switch_to_navigation_mode', callback_group=self.cb_group_default)
        
        # Subscribe to robot description (URDF) and joint states
        self.sub_urdf = self.create_subscription(String, '/robot_description', self.urdf_callback, qos_profile=QoSProfile(
            depth=1,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE
        ), callback_group=self.cb_group_default)
        self.sub_joint_state = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 5, callback_group=self.cb_group_default) 

        # Publisher for robot joint pose commands
        self.pub_cmd_pose = self.create_publisher(Float64MultiArray, '/joint_pose_cmd', 1, callback_group=self.cb_group_default)

        # Set up TF buffer and listener for coordinate transforms
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.joint_state = None
        self.joint_status = None
        self.modified_urdf = None
        self.not_modified_urdf = True
        self.modified_urdf_path = '/tmp/modified_robot.urdf'
        self.chain_elements = ['base_link', 'joint_base_translation', 'link_base_translation', 'joint_mast','link_mast',
                               'joint_lift','link_lift', 'joint_arm_l4', 'link_arm_l4', 'joint_arm_l3', 'link_arm_l3',
                               'joint_arm_l2', 'link_arm_l2', 'joint_arm_l1', 'link_arm_l1', 'joint_arm_l0',
                               'link_arm_l0', 'joint_wrist_yaw', 'link_wrist_yaw', 'joint_wrist_yaw_bottom',
                               'link_wrist_yaw_bottom', 'joint_wrist_pitch', 'link_wrist_pitch', 'joint_wrist_roll',
                               'link_wrist_roll', 'joint_gripper_s3_body', 'link_gripper_s3_body', 'joint_grasp_center',
                               'link_grasp_center']
        self.world_frame = 'map'
        self.t_s = 4
        self.get_logger().info("Object Grabber Node has been started")
        
    # Action server callback: Executes the grab object action
    def execute_action(self, goal_handle) -> GoalPoint.Result:
        self.get_logger().info('Executing goal...')
        object_position = goal_handle.request.target_point
        success = self.grab_object(object_position, goal_handle)
        result = GoalPoint.Result()
        result.success = success
        goal_handle.succeed()
        return result

    # Main logic for grabbing an object at the given position
    def grab_object(self, object_position: PointStamped, goal_handle) -> bool:
        if self.not_modified_urdf is True:
            self.get_logger().info("Waiting for URDF modification...")
            return False
        if self.joint_state is None:
            self.get_logger().info("Waiting for joint positions...")
            return False
        
        self.get_logger().info(f"Transforming object position from {object_position.header.frame_id} to {self.world_frame}")
        try:
            transform = self.tf_buffer.lookup_transform(
                target_frame='base_link',
                source_frame=self.world_frame,
                time=rclpy.time.Time(),
            )
            object_position = do_transform_point(object_position, transform)
        except Exception as e:
            self.get_logger().error(f"Failed to transform object position: {e}")
            return False

        # Build kinematic chain from modified URDF
        chain = ikpy.chain.Chain.from_urdf_file(self.modified_urdf_path, base_elements=self.chain_elements)

        self.get_logger().debug("Chain created:" + str(chain.links))

        # Calculate target and pre-target positions for the end-effector
        added_distance = self.get_parameter('added_distance').value #[m]
        if not isinstance(added_distance, float):
            self.get_logger().warn("Added distance is no float")
            return False
        if added_distance > 0.1 or added_distance < -0.1:
            self.get_logger().warn("Added distance is too large")
            return False
        self.get_logger().info("Using added distance of " + str(added_distance) + " m")
        

        target_point = [object_position.point.x, object_position.point.y, object_position.point.z]
        target_vertical_distance = (target_point[0]**2 + target_point[1]**2)**0.5
        new_target_point = [target_point[0] + (target_point[0] / target_vertical_distance) * added_distance,
                            target_point[1] + (target_point[1] / target_vertical_distance) * added_distance,
                            target_point[2]]
        self.get_logger().info("Target Vertical Distance:" + str(target_vertical_distance))
        self.get_logger().info("Target point:" + str(target_point))
        self.get_logger().info("New target point:" + str(new_target_point))

        # Calculate target orientation for the end-effector
        theta = np.arctan2(target_point[1], target_point[0])
        target_orientation = ikpy.utils.geometry.rz_matrix(theta=theta)
        pretarget_orientation = ikpy.utils.geometry.rpy_matrix(0.0, 0.0, 0.0)
        self.get_logger().debug("Target orientation:" + str(target_orientation))

        # Get initial joint positions
        q_init = mv.get_init_position(joint_status=self.joint_status, chain=chain,)
        self.get_logger().debug("Initial position:" + str(q_init))

        # Solve inverse kinematics for pre-target and target positions
        q_mid = chain.inverse_kinematics(new_target_point, pretarget_orientation, orientation_mode='all',
                                         initial_position=q_init)
        q_soln = chain.inverse_kinematics(new_target_point, target_orientation, orientation_mode='all',
                                          initial_position=q_mid)
        self.get_logger().debug("Initial solution:" + str(q_soln))

        # Compute error of the IK solution
        err = np.linalg.norm(chain.forward_kinematics(q_soln)[:3, 3] - new_target_point)
        self.get_logger().info("Error of solution:" + str(err))


        if err < 0.001:
            self.get_logger().info("Initial solution is good enough, moving robot...")

            # Activate streaming position mode for commanding the robot over a topic
            activate_req = Trigger.Request()
            activate_future = self.activate_streaming_position_service.call_async(activate_req)
            while not activate_future.done() and rclpy.ok():
                time.sleep(0.01)

            # Switch to position mode for allowing position commands
            switch_req = Trigger.Request()
            switch_future = self.switch_to_position_mode_service.call_async(switch_req)
            while not switch_future.done() and rclpy.ok():
                time.sleep(0.01)

            # Publish movement commands to stow, open gripper, move to target, and close gripper
            if self.pub_mv_cmd(mv.stow_position(joint_status=self.joint_status), goal_handle):
                return False
            if self.pub_mv_cmd(mv.open_gripper(joint_status=self.joint_status), goal_handle):
                return False
            if self.pub_mv_cmd(mv.move_robot_to_qpos(target_qpos=q_soln, joint_status=self.joint_status), goal_handle):
                return False
            if self.pub_mv_cmd(mv.close_gripper(joint_status=self.joint_status), goal_handle):
                return False

            # Deactivate streaming position mode
            deactivate_req = Trigger.Request()
            deactivate_future = self.deactivate_streaming_position_service.call_async(deactivate_req)
            while not deactivate_future.done() and rclpy.ok():
                time.sleep(0.01)

            # Switch to navigation mode for allowing navigation
            switch_req = Trigger.Request()
            switch_future = self.switch_to_navigation_mode_service.call_async(switch_req)
            while not switch_future.done() and rclpy.ok():
                time.sleep(0.01)
        else:
            self.get_logger().info("Initial solution is not good enough, skipping...")
            return False

        return True

    # Publishes a list of movement commands to the robot
    def pub_mv_cmd(self, mv_cmds: list[Float64MultiArray], goal_handle):
        for mv_cmd in mv_cmds:
            if goal_handle.is_cancel_requested:
                self.get_logger().info("Goal cancelled during movement commands")
                goal_handle.canceled()
                return True
            self.pub_cmd_pose.publish(mv_cmd)
            time.sleep(self.t_s)  # Wait for the command to be processed
        return False

    # Joint state callback: stores latest joint states
    def joint_state_callback(self, msg):
        self.joint_state = msg
        status = {}
        for name, position in zip(msg.name, msg.position):
            status[name] = position
        self.joint_status = status

    # URDF callback: modifies the robot description to add a prismatic joint for base translation
    def urdf_callback(self, msg):
        self.get_logger().debug("Received URDF, modifying...")
        root = ET.fromstring(msg.data)
        # Add new joint: joint_base_translation
        joint_base_translation = ET.Element('joint', {
            'name': 'joint_base_translation',
            'type': 'prismatic'
        })
        ET.SubElement(joint_base_translation, 'parent', {'link': 'base_link'})
        ET.SubElement(joint_base_translation, 'child', {'link': 'link_base_translation'})
        ET.SubElement(joint_base_translation, 'origin', {'xyz': '0 0 0', 'rpy': '0 0 0'})
        ET.SubElement(joint_base_translation, 'axis', {'xyz': '1 0 0'})
        ET.SubElement(joint_base_translation, 'limit', {
            'effort': '100.0',
            'velocity': '1.0',
            'lower': '-1.0',
            'upper': '1.0'
        })
        root.append(joint_base_translation)

        # Add new link: link_base_translation
        link_base_translation = ET.Element('link', {'name': 'link_base_translation'})
        root.append(link_base_translation)

        # Update parent of joint_mast to link_base_translation
        for joint in root.findall('joint'):
            if joint.attrib.get('name') == 'joint_mast':
                parent_elem = joint.find('parent')
                if parent_elem is not None:
                    parent_elem.attrib['link'] = 'link_base_translation'

        # Save the modified URDF to a file
        self.modified_urdf = ET.tostring(root, encoding='unicode')
        with open(self.modified_urdf_path, 'w') as f:
            f.write(self.modified_urdf)

        self.get_logger().info("Saved modified URDF to /tmp/modified_robot.urdf")
        self.not_modified_urdf = False



# Main entry point: initialize and spin the node
def main(args=None):
    rclpy.init(args=args)
    node = ObjectGrabber()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
