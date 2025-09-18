import rclpy
import time
from rclpy.node import Node
import numpy as np
from geometry_msgs.msg import PointStamped, PoseStamped, Pose, Point, Quaternion, PoseWithCovarianceStamped
from object_grabber_interfaces.action import Trigger, GoalPoint, Scan 
from tf2_ros import TransformListener, Buffer, TransformStamped
import tf2_geometry_msgs
from tf2_geometry_msgs import do_transform_point
import tf2_ros
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from rclpy.action import ActionServer, ActionClient
from std_srvs.srv import Trigger as Trigger_service
from sensor_msgs.msg import JointState
from rclpy.task import Future
from rclpy.callback_groups import ReentrantCallbackGroup
from nav2_msgs.action import NavigateToPose
import math
import tf_transformations
from std_msgs.msg import Float64MultiArray
from object_grabber_pkg import control_msgs as mv


class ObjectPlanner(Node):
    def __init__(self):
        super().__init__('object_planner_node')

        self.cb_group_default = ReentrantCallbackGroup()
        self.cb_group_action = ReentrantCallbackGroup()

        # Create action server for grab_object requests
        self._action_server = ActionServer(
            self,
            Trigger,
            'object_grabber/execute',
            self.execute_action,
            callback_group=self.cb_group_action,
        )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)

        # Create service clients for robot control
        self.activate_streaming_position_service = self.create_client(
            Trigger_service, '/activate_streaming_position', callback_group=self.cb_group_default)
        self.deactivate_streaming_position_service = self.create_client(
            Trigger_service, '/deactivate_streaming_position', callback_group=self.cb_group_default)
        self.switch_to_position_mode_service = self.create_client(
            Trigger_service, '/switch_to_position_mode', callback_group=self.cb_group_default)
        self.switch_to_navigation_mode_service = self.create_client(
            Trigger_service, '/switch_to_navigation_mode', callback_group=self.cb_group_default)

        self.nav2Goal_action_client = ActionClient(self, NavigateToPose, 'navigate_to_pose', callback_group=self.cb_group_default)
        self.grabObject_action_client = ActionClient(self, GoalPoint, 'object_grabber/grab_object', callback_group=self.cb_group_default)
        self.scan_action_client = ActionClient(self, Scan, 'object_grabber/scan', callback_group=self.cb_group_default)

        self.create_timer(0.1, self.update_amcl_pose, callback_group=self.cb_group_default)
        self.sub_joint_state = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 5, callback_group=self.cb_group_default) 

        # Publisher for robot joint pose commands
        self.pub_cmd_pose = self.create_publisher(Float64MultiArray, '/joint_pose_cmd', 1, callback_group=self.cb_group_default)

        self.target_point_pub = self.create_publisher(PointStamped, '/object_planner/target_point', 1)
        self.get_logger().info("Object Planner Node has been started")

        self.amcl_pose = None
        self.joint_status = None
        self.i = 0

    def execute_action(self, goal_handle):
        object_points_pc = self.call_scan_action(goal_handle=goal_handle)
        if object_points_pc is None:
            goal_handle.abort()
            return Trigger.Result()
        object_points = self.pointcloud2_to_xyz_list(object_points_pc)
        object_points.sort(key=lambda point: self.distance_between(self.amcl_pose, point, twod=True))
        executed_once = False
        target_point = None
        for point in object_points:
            target_point = point
            if self.call_nav2Goal(point=point, goal_handle=goal_handle):
                executed_once = True
                break
        if not executed_once:
            self.get_logger().error('There was no Object in Range')
            goal_handle.abort()
            return Trigger.Result()
        self.rotate_arm_to_point(target_point)
        object_points_pc_2 = self.call_scan_action(goal_handle=goal_handle)
        if object_points_pc_2 is None:
            goal_handle.abort()
            return Trigger.Result()
        object_points_2 = self.pointcloud2_to_xyz_list(object_points_pc_2)
        object_points_2.sort(key=lambda point: self.distance_between(target_point, point, twod=False))
        new_target_point = object_points_2[0]
        self.get_logger().info(f"2D Error between Old and New Target Point:{self.distance_between(target_point, new_target_point, twod=True):.8f}")
        print(target_point)
        print(new_target_point)
        self.get_logger().info(f"3D Error between Old and New Target Point:{self.distance_between(target_point, new_target_point, twod=False):.8f}")
        
        self.rotate_arm_to_point(new_target_point)
        if self.call_grabObject(new_target_point, goal_handle=goal_handle):
            self.get_logger().info('Grabber finished')
            goal_handle.succeed()
        else:
            self.get_logger().error('Couldn not grab the object')
            goal_handle.abort()
        return Trigger.Result()

    def call_scan_action(self, goal_handle): 
        if not self.scan_action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('Scan-Action-Server nicht erreichbar.')
            return None
        scan_goal_msg = Scan.Goal()
        scan_future = self.scan_action_client.send_goal_async(scan_goal_msg)
        while rclpy.ok() and not scan_future.done():
            time.sleep(0.05)

        scan_goal_handle = scan_future.result()
        if not scan_goal_handle.accepted:
            self.get_logger().error('Scan-Goal abgelehnt.')
            return None
        
        self.get_logger().info('Scan-Goal akzeptiert. Warte auf Ergebnis...')

        result_future = scan_goal_handle.get_result_async()
        while rclpy.ok() and not result_future.done():
            if goal_handle.is_cancel_requested:
                self.get_logger().info("Goal cancelled during scan")
                scan_goal_handle.cancel_goal()
                goal_handle.canceled()
                return None
            time.sleep(0.05)
        self.get_logger().info('Scan-Ergebnis empfangen')
        scan_result = result_future.result().result
        if not scan_result.success:
            self.get_logger().error('There is an error with the result')
            return None
        return scan_result.cloud

    def call_nav2Goal(self, point: tuple[float, float, float], goal_handle):
        if not self.nav2Goal_action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('nav2Goal-Action-Server nicht erreichbar.')
            return None
        nav2Goal_goal_msg = self.create_nav2Goal(point=point)
        nav2Goal_future = self.nav2Goal_action_client.send_goal_async(nav2Goal_goal_msg)
       
        while rclpy.ok() and not nav2Goal_future.done():
            time.sleep(0.05)

        nav2Goal_goal_handle = nav2Goal_future.result()
        if not nav2Goal_goal_handle.accepted:
            self.get_logger().error('nav2Goal-Goal abgelehnt.')
            return None
        
        self.get_logger().info('nav2Goal-Goal akzeptiert. Warte auf Ergebnis...')
        start_time = time.time()
        result_future = nav2Goal_goal_handle.get_result_async()
        while rclpy.ok() and not result_future.done():
            if goal_handle.is_cancel_requested:
                self.get_logger().info("Goal cancelled during nav2Goal")
                nav2Goal_goal_handle.cancel_goal()
                goal_handle.canceled()
                return None
            time.sleep(0.05)
        self.get_logger().info('grabObject-Ergebnis empfangen')
        nav2Goal_result = result_future.result()
        self.get_logger().info(str(nav2Goal_result))
        if nav2Goal_result.status == 4:
            self.get_logger().info('Followed the path to the goal')
            return True
        else:
            self.get_logger().info('Failure during Following the path')
            return

    def call_grabObject(self, point: tuple[float, float, float], goal_handle):
        if not self.grabObject_action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('grabObject-Action-Server nicht erreichbar.')
            return None
        grabObject_goal_msg = self.create_GoalPoint(point=point)
        grabObject_future = self.grabObject_action_client.send_goal_async(grabObject_goal_msg)
        while rclpy.ok() and not grabObject_future.done():
            time.sleep(0.05)

        grabObject_goal_handle = grabObject_future.result()
        if not grabObject_goal_handle.accepted:
            self.get_logger().error('grabObject-Goal abgelehnt.')
            return None

        self.get_logger().info('grabObject-Goal akzeptiert. Warte auf Ergebnis...')

        result_future = grabObject_goal_handle.get_result_async()
        while rclpy.ok() and not result_future.done():
            if goal_handle.is_cancel_requested:
                self.get_logger().info("Goal cancelled during grabObject")
                grabObject_goal_handle.cancel_goal()
                goal_handle.canceled()
                return None
            time.sleep(0.05)
        self.get_logger().info('grabObject-Ergebnis empfangen')
        grabObject_result = result_future.result().result
        return grabObject_result.success

    def create_nav2Goal(self, point: tuple[float, float, float]):
        x, y, z = point

        goal_msg = NavigateToPose.Goal()
        # Zielpose definieren
        goal_pose = PoseStamped()
        goal_pose.header.frame_id = 'map'
        goal_pose.header.stamp = self.get_clock().now().to_msg()

        # Position setzen
        goal_pose.pose.position = Point()
        goal_pose.pose.position.x = x
        goal_pose.pose.position.y = y
        goal_pose.pose.position.z = z

        # Orientierung (Quaternion: kein Drehen, nur vorwärts)
        goal_pose.pose.orientation = Quaternion()
        goal_pose.pose.orientation.x = 0.0
        goal_pose.pose.orientation.y = 0.0
        goal_pose.pose.orientation.z = 0.0
        goal_pose.pose.orientation.w = 1.0

        # In das Goal einfügen
        goal_msg.pose = goal_pose

        # Optional: behavior_tree (falls benötigt)
        goal_msg.behavior_tree = ''

        return goal_msg

    def create_GoalPoint(self, point: tuple[float, float, float]):
        x, y, z = point

        goal_msg = GoalPoint.Goal()

        # Zielpunkt setzen
        target_point = PointStamped()
        target_point.header.frame_id = 'map'
        target_point.header.stamp = self.get_clock().now().to_msg()

        target_point.point = Point()
        target_point.point.x = x
        target_point.point.y = y
        target_point.point.z = z

        goal_msg.target_point = target_point
        return goal_msg

    def pointcloud2_to_xyz_list(self, pc2_msg):
        """
        Converts a PointCloud2 message into a list of (x, y, z) tuples.
        """
        points = []
        for point in point_cloud2.read_points(pc2_msg, field_names=("x", "y", "z"), skip_nans=True):
            x, y, z = float(point[0]), float(point[1]), float(point[2])
            points.append((x, y, z))
        return points
    
    def joint_state_callback(self, msg):
        self.joint_state = msg
        status = {}
        for name, position in zip(msg.name, msg.position):
            status[name] = position
        self.joint_status = status
    
    def update_amcl_pose(self):
        try:
            # Lookup transform from map to base_link
            transform: TransformStamped = self.tf_buffer.lookup_transform(
                'map',         # target_frame
                'base_link',   # source_frame
                rclpy.time.Time(),  # use latest available
                timeout=rclpy.duration.Duration(seconds=1.0)
            )

            # Extract translation
            trans = transform.transform.translation
            x = trans.x
            y = trans.y

            rot = transform.transform.rotation
            quat = [rot.x, rot.y, rot.z, rot.w]
            _, _, yaw = tf_transformations.euler_from_quaternion(quat)

            self.amcl_pose = (x, y, yaw)
            if self.i % 30 == 0:
                self.get_logger().info(f"[TF] Pose: x={x:.4f}, y={y:.4f}, yaw={yaw:.4f} rad")
            self.i += 1
        except Exception as e:
            self.get_logger().warn(f"TF transform not available: {e}")
            self.amcl_pose = None

    def rotate_arm_to_point(self, point):
        
        x_obj, y_obj, _ = point
        x_self, y_self, theta_self = self.amcl_pose

        theta_goal = math.atan2(y_obj - y_self, x_obj - x_self)

        delta_theta = theta_goal - theta_self + math.pi / 2
        self.get_logger().info('Rotate by' + str(delta_theta))
        if(delta_theta < -math.pi): delta_theta = delta_theta + 2 * math.pi
        if(delta_theta > math.pi): delta_theta = delta_theta - 2 * math.pi

        # Activate streaming position mode for commanding the robot over a topic
        activate_req = Trigger_service.Request()
        activate_future = self.activate_streaming_position_service.call_async(activate_req)
        while not activate_future.done() and rclpy.ok():
            time.sleep(0.01)

        # Switch to position mode for allowing position commands
        switch_req = Trigger_service.Request()
        switch_future = self.switch_to_position_mode_service.call_async(switch_req)
        while not switch_future.done() and rclpy.ok():
            time.sleep(0.01)
        
        self.get_logger().info('Start moving')
        self.pub_cmd_pose.publish(mv.rotate_by(delta_theta, self.joint_status))
        time.sleep(7)
        self.get_logger().info('end moving')

        # Deactivate streaming position mode
        deactivate_req = Trigger_service.Request()
        deactivate_future = self.deactivate_streaming_position_service.call_async(deactivate_req)
        while not deactivate_future.done() and rclpy.ok():
            time.sleep(0.01)

        # Switch to navigation mode for allowing navigation
        switch_req = Trigger_service.Request()
        switch_future = self.switch_to_navigation_mode_service.call_async(switch_req)
        while not switch_future.done() and rclpy.ok():
            time.sleep(0.01)

    def distance_between(self, a, b, twod):
        xa, ya, za = a
        xb, yb, zb = b
        if twod:
            return (xa - xb)**2 + (ya - yb)**2
        else:
            return (xa - xb)**2 + (ya - yb)**2 + (za - zb)**2


# Main entry point: initialize and spin the node
def main(args=None):
    rclpy.init(args=args)
    node = ObjectPlanner()
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(node)
    executor.spin()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()